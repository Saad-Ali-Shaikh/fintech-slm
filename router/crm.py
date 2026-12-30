"""CRM store, usage forecast, and product/plan recommendations."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any

import joblib
import numpy as np

from config import CRM_DB, CRM_MODEL_DIR
from data.generate_crm import generate as generate_crm
from data.train_crm_models import HORIZONS, TYPE_INDEX, train as train_crm_models, window_features

ACCOUNT_TYPES = ("retail", "healthcare", "enterprise")
REGIONS = ("west", "east", "north", "south")
HORIZON_ALIASES = {
    "next_week": "next_week",
    "week": "next_week",
    "next week": "next_week",
    "7": "next_week",
    "next_month": "next_month",
    "month": "next_month",
    "next month": "next_month",
    "30": "next_month",
    "next_3_months": "next_3_months",
    "3_months": "next_3_months",
    "3 months": "next_3_months",
    "next 3 months": "next_3_months",
    "90": "next_3_months",
}

_MODELS: dict[str, Any] = {}


def _connect() -> sqlite3.Connection:
    ensure_crm()
    conn = sqlite3.connect(CRM_DB)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_crm() -> None:
    if not CRM_DB.exists():
        generate_crm(CRM_DB)
    needed = ("forecast.joblib", "product_recommender.joblib", "plan_recommender.joblib")
    if any(not (CRM_MODEL_DIR / name).exists() for name in needed):
        train_crm_models(CRM_MODEL_DIR)
        _MODELS.clear()


def _load(name: str) -> Any:
    ensure_crm()
    if name not in _MODELS:
        _MODELS[name] = joblib.load(CRM_MODEL_DIR / name)
    return _MODELS[name]


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def resolve_account(account: str) -> dict[str, Any]:
    key = (account or "").strip()
    if not key:
        raise ValueError("account is required")
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM accounts WHERE account_id = ? OR lower(name) = lower(?)",
            (key, key),
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT * FROM accounts WHERE lower(name) LIKE ? ORDER BY name LIMIT 1",
                (f"%{key.lower()}%",),
            ).fetchone()
        if row is None:
            raise ValueError(f"Unknown account {account!r}")
        return dict(row)
    finally:
        conn.close()


def list_accounts(account_type: str | None = None) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        sql = """
            SELECT a.account_id, a.name, a.account_type, a.region, a.created_on, a.status,
                   ROUND(AVG(u.usage_gb), 2) AS avg_daily_gb,
                   COUNT(DISTINCT t.transaction_id) AS transaction_count,
                   s.plan_id
            FROM accounts a
            LEFT JOIN daily_usage u ON u.account_id = a.account_id
            LEFT JOIN transactions t ON t.account_id = a.account_id
            LEFT JOIN subscriptions s ON s.account_id = a.account_id AND s.status = 'active'
        """
        params: list[Any] = []
        if account_type:
            sql += " WHERE a.account_type = ?"
            params.append(account_type)
        sql += " GROUP BY a.account_id ORDER BY a.name"
        return [dict(row) for row in conn.execute(sql, params)]
    finally:
        conn.close()


def create_account(name: str, account_type: str, region: str) -> dict[str, Any]:
    clean_name = " ".join((name or "").split())
    kind = (account_type or "").strip().lower()
    place = (region or "").strip().lower()
    if not clean_name:
        raise ValueError("name is required")
    if kind not in ACCOUNT_TYPES:
        raise ValueError("account_type must be retail, healthcare, or enterprise")
    if place not in REGIONS:
        raise ValueError("region must be west, east, north, or south")
    conn = _connect()
    try:
        existing = conn.execute("SELECT account_id FROM accounts WHERE lower(name) = lower(?)", (clean_name,)).fetchone()
        if existing:
            raise ValueError(f"Account {clean_name!r} already exists")
        last = conn.execute("SELECT account_id FROM accounts ORDER BY account_id DESC LIMIT 1").fetchone()
        next_id = 1
        if last:
            next_id = int(str(last["account_id"]).lstrip("A") or "0") + 1
        account_id = f"A{next_id:03d}"
        conn.execute(
            "INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?)",
            (account_id, clean_name, kind, place, date.today().isoformat(), "active"),
        )
        conn.commit()
        return {
            "account_id": account_id,
            "name": clean_name,
            "account_type": kind,
            "region": place,
            "created_on": date.today().isoformat(),
            "status": "active",
        }
    finally:
        conn.close()


def _usage_values(account_id: str) -> tuple[list[float], date | None]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT usage_date, usage_gb FROM daily_usage WHERE account_id = ? ORDER BY usage_date",
            (account_id,),
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return [], None
    return [float(row["usage_gb"]) for row in rows], date.fromisoformat(rows[-1]["usage_date"])


def _normalize_horizon(horizon: str) -> str:
    key = " ".join((horizon or "").strip().lower().replace("-", " ").split())
    key = key.replace(" ", "_") if key.replace(" ", "_") in HORIZONS else key
    mapped = HORIZON_ALIASES.get(key) or HORIZON_ALIASES.get(key.replace("_", " "))
    if mapped not in HORIZONS:
        raise ValueError("horizon must be next_week, next_month, or next_3_months")
    return mapped


def _band(predicted: float, cuts: dict[str, float]) -> str:
    if predicted <= cuts["low"]:
        return "low"
    if predicted >= cuts["high"]:
        return "high"
    return "medium"


def forecast_usage(account: str, horizon: str) -> dict[str, Any]:
    record = resolve_account(account)
    mapped = _normalize_horizon(horizon)
    bundle = _load("forecast.joblib")
    values, last_day = _usage_values(record["account_id"])
    days = int(bundle["horizons"][mapped])
    month = (last_day or date.today()).month
    if values:
        features = window_features(values, record["account_type"], month)
        predicted = float(bundle["models"][mapped].predict(np.array([features]))[0])
        history_note = f"Used {len(values)} days of internet usage ending {last_day.isoformat()}."
    else:
        daily = float(bundle["type_daily"].get(record["account_type"], 0.0))
        predicted = daily * days
        history_note = "This account has no usage history yet. The forecast uses the average for its account type."
    predicted = round(max(predicted, 0.0), 2)
    cuts = bundle["bands"][mapped][record["account_type"]]
    start = (last_day or date.today()) + timedelta(days=1)
    end = start + timedelta(days=days - 1)
    return {
        "account_id": record["account_id"],
        "account_name": record["name"],
        "account_type": record["account_type"],
        "horizon": mapped,
        "horizon_days": days,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "predicted_usage_gb": predicted,
        "usage_band": _band(predicted, cuts),
        "band_cuts_gb": {"low": round(cuts["low"], 2), "high": round(cuts["high"], 2)},
        "unit": "GB",
        "note": history_note,
        "source": "trained usage forecast model",
    }


def _account_lookup() -> dict[str, dict[str, Any]]:
    conn = _connect()
    try:
        return {
            row["account_id"]: dict(row)
            for row in conn.execute("SELECT account_id, name, account_type, region FROM accounts")
        }
    finally:
        conn.close()


def _similar_neighbors(record: dict[str, Any], bundle: dict[str, Any]) -> list[dict[str, Any]]:
    vector = _live_vector(record, bundle)
    distances, indexes = bundle["neighbors"].kneighbors(vector)
    lookup = _account_lookup()
    neighbors: list[dict[str, Any]] = []
    for dist, index in zip(distances[0], indexes[0]):
        neighbor_id = bundle["account_ids"][int(index)]
        if neighbor_id == record["account_id"]:
            continue
        info = lookup.get(neighbor_id, {})
        account_type = info.get("account_type") or bundle["types"].get(neighbor_id)
        usage = bundle.get("usage", {}).get(neighbor_id)
        if usage is None:
            usage = float(bundle.get("type_daily", {}).get(account_type or "", 0.0))
        distance = float(dist)
        neighbors.append(
            {
                "account_id": neighbor_id,
                "name": info.get("name") or neighbor_id,
                "account_type": account_type,
                "region": info.get("region"),
                "avg_daily_gb": round(float(usage), 2),
                "distance": round(distance, 4),
                "similarity": 0.0,
            }
        )
    if neighbors:
        closest = min(item["distance"] for item in neighbors)
        for item in neighbors:
            item["similarity"] = round(100.0 * (1.0 + closest) / (1.0 + item["distance"]), 1)
    return neighbors


def _rank_users(users: list[dict[str, Any]], similar_ids: set[str]) -> list[dict[str, Any]]:
    for user in users:
        user["similar"] = user["account_id"] in similar_ids
    users.sort(key=lambda item: (not item["similar"], item["name"]))
    return users


def _product_users(product_ids: list[str], similar_ids: set[str], exclude_id: str) -> dict[str, list[dict[str, Any]]]:
    grouped = {product_id: [] for product_id in product_ids}
    if not product_ids:
        return grouped
    conn = _connect()
    try:
        placeholders = ",".join("?" for _ in product_ids)
        rows = conn.execute(
            f"""
            SELECT t.product_id, a.account_id, a.name, a.account_type, SUM(t.quantity) AS quantity
            FROM transactions t
            JOIN accounts a ON a.account_id = t.account_id
            WHERE t.product_id IN ({placeholders}) AND a.account_id != ?
            GROUP BY t.product_id, a.account_id, a.name, a.account_type
            """,
            [*product_ids, exclude_id],
        ).fetchall()
    finally:
        conn.close()
    for row in rows:
        grouped[row["product_id"]].append(
            {
                "account_id": row["account_id"],
                "name": row["name"],
                "account_type": row["account_type"],
                "quantity": int(row["quantity"]),
            }
        )
    return {product_id: _rank_users(users, similar_ids) for product_id, users in grouped.items()}


def _plan_users(plan_ids: list[str], similar_ids: set[str], exclude_id: str) -> dict[str, list[dict[str, Any]]]:
    grouped = {plan_id: [] for plan_id in plan_ids}
    if not plan_ids:
        return grouped
    conn = _connect()
    try:
        placeholders = ",".join("?" for _ in plan_ids)
        rows = conn.execute(
            f"""
            SELECT s.plan_id, a.account_id, a.name, a.account_type
            FROM subscriptions s
            JOIN accounts a ON a.account_id = s.account_id
            WHERE s.status = 'active' AND s.plan_id IN ({placeholders}) AND a.account_id != ?
            """,
            [*plan_ids, exclude_id],
        ).fetchall()
    finally:
        conn.close()
    for row in rows:
        grouped[row["plan_id"]].append(
            {
                "account_id": row["account_id"],
                "name": row["name"],
                "account_type": row["account_type"],
            }
        )
    return {plan_id: _rank_users(users, similar_ids) for plan_id, users in grouped.items()}


def _used_by_summary(users: list[dict[str, Any]], limit: int = 6) -> dict[str, Any]:
    shown = users[:limit]
    return {
        "used_by": shown,
        "used_by_count": len(users),
        "used_by_names": [item["name"] for item in shown],
    }


def _live_vector(record: dict[str, Any], bundle: dict[str, Any]) -> np.ndarray:
    one_hot = [0.0, 0.0, 0.0]
    one_hot[TYPE_INDEX[record["account_type"]]] = 1.0
    usage = bundle.get("usage", {}).get(record["account_id"])
    if usage is None:
        usage = float(bundle.get("type_daily", {}).get(record["account_type"], 0.0))
    bought = 0.0
    if record["account_id"] in bundle.get("account_ids", []):
        conn = _connect()
        try:
            bought = float(
                conn.execute(
                    "SELECT COUNT(DISTINCT product_id) FROM transactions WHERE account_id = ?",
                    (record["account_id"],),
                ).fetchone()[0]
            )
        finally:
            conn.close()
    return np.array([[*one_hot, float(usage), bought]], dtype=float)


def recommend_products(account: str, limit: int = 5) -> dict[str, Any]:
    record = resolve_account(account)
    bundle = _load("product_recommender.joblib")
    limit = max(1, min(int(limit or 5), 8))
    neighbors = _similar_neighbors(record, bundle)
    neighbor_ids = [item["account_id"] for item in neighbors]
    similar_ids = set(neighbor_ids)
    scores: Counter[str] = Counter()
    for neighbor_id in neighbor_ids:
        if bundle["types"].get(neighbor_id) != record["account_type"]:
            continue
        for product_id, quantity in bundle["purchases"].get(neighbor_id, []):
            scores[product_id] += quantity
    already = {product_id for product_id, _ in bundle["purchases"].get(record["account_id"], [])}
    ranked = []
    for product_id, score in scores.most_common():
        product = bundle["products"][product_id]
        if product["product_type"] != record["account_type"]:
            continue
        ranked.append((product, score, product_id in already))
    if len(ranked) < limit:
        for product in bundle["products"].values():
            if product["product_type"] != record["account_type"]:
                continue
            if any(item[0]["product_id"] == product["product_id"] for item in ranked):
                continue
            ranked.append((product, 0, product["product_id"] in already))
    chosen = ranked[:limit]
    users = _product_users([item[0]["product_id"] for item in chosen], similar_ids, record["account_id"])
    suggestions = []
    for product, score, owned in chosen:
        used = users.get(product["product_id"], [])
        similar_names = [item["name"] for item in used if item["similar"]][:3]
        if similar_names:
            reason = f"Similar {record['account_type']} accounts bought this product: {', '.join(similar_names)}."
        elif used:
            reason = f"{used[0]['name']} and other accounts bought this product."
        elif score:
            reason = f"Similar {record['account_type']} accounts bought this product."
        else:
            reason = f"This product is built for {record['account_type']} accounts."
        suggestions.append(
            {
                "product_id": product["product_id"],
                "name": product["name"],
                "product_type": product["product_type"],
                "category": product["category"],
                "monthly_cost": product["monthly_cost"],
                "included_gb": product["included_gb"],
                "support_tier": product["support_tier"],
                "score": int(score),
                "already_purchased": owned,
                "reason": reason,
                **_used_by_summary(used),
            }
        )
    return {
        "account_id": record["account_id"],
        "account_name": record["name"],
        "account_type": record["account_type"],
        "similar_accounts": neighbors[:5],
        "recommendations": suggestions,
        "source": "product recommendation model",
    }


def recommend_subscription_plan(account: str, limit: int = 3) -> dict[str, Any]:
    record = resolve_account(account)
    bundle = _load("plan_recommender.joblib")
    limit = max(1, min(int(limit or 3), 5))
    neighbors = _similar_neighbors(record, bundle)
    neighbor_ids = [item["account_id"] for item in neighbors]
    similar_ids = set(neighbor_ids)
    votes: Counter[str] = Counter()
    for neighbor_id in neighbor_ids:
        if bundle["types"].get(neighbor_id) != record["account_type"]:
            continue
        plan_id = bundle["subscriptions"].get(neighbor_id)
        if plan_id:
            votes[plan_id] += 1
    ranked_ids = [plan_id for plan_id, _ in votes.most_common()]
    for plan_id, plan in bundle["plans"].items():
        if plan["account_type"] == record["account_type"] and plan_id not in ranked_ids:
            ranked_ids.append(plan_id)
    chosen_ids = ranked_ids[:limit]
    users = _plan_users(chosen_ids, similar_ids, record["account_id"])
    suggestions = []
    for plan_id in chosen_ids:
        plan = bundle["plans"][plan_id]
        used = users.get(plan_id, [])
        similar_names = [item["name"] for item in used if item["similar"]][:3]
        if similar_names:
            reason = f"Similar {record['account_type']} accounts use this plan: {', '.join(similar_names)}."
        elif used:
            reason = f"{used[0]['name']} and other accounts use this plan."
        elif votes.get(plan_id):
            reason = f"Similar {record['account_type']} accounts use this plan."
        else:
            reason = f"This plan is offered to {record['account_type']} accounts."
        suggestions.append(
            {
                "plan_id": plan["plan_id"],
                "name": plan["name"],
                "account_type": plan["account_type"],
                "monthly_price": plan["monthly_price"],
                "included_gb": plan["included_gb"],
                "support_tier": plan["support_tier"],
                "score": int(votes.get(plan_id, 0)),
                "reason": reason,
                **_used_by_summary(used),
            }
        )
    current = bundle["subscriptions"].get(record["account_id"])
    return {
        "account_id": record["account_id"],
        "account_name": record["name"],
        "account_type": record["account_type"],
        "current_plan_id": current,
        "similar_accounts": neighbors[:5],
        "recommendations": suggestions,
        "source": "subscription plan recommendation model",
    }


def compact_recommendation(result: dict[str, Any]) -> dict[str, Any]:
    """Keep recommendation tool results small enough for the model context window."""
    payload = {
        "account_id": result.get("account_id"),
        "account_name": result.get("account_name"),
        "account_type": result.get("account_type"),
        "current_plan_id": result.get("current_plan_id"),
        "source": result.get("source"),
        "similar_accounts": [
            {
                "name": item.get("name"),
                "account_type": item.get("account_type"),
                "avg_daily_gb": item.get("avg_daily_gb"),
                "similarity": item.get("similarity"),
            }
            for item in result.get("similar_accounts") or []
        ],
        "recommendations": [],
    }
    for item in result.get("recommendations") or []:
        payload["recommendations"].append(
            {
                "product_id": item.get("product_id"),
                "plan_id": item.get("plan_id"),
                "name": item.get("name"),
                "monthly_cost": item.get("monthly_cost"),
                "monthly_price": item.get("monthly_price"),
                "included_gb": item.get("included_gb"),
                "reason": item.get("reason"),
                "used_by_count": item.get("used_by_count"),
                "used_by_names": item.get("used_by_names") or [],
            }
        )
    payload["recommendations"] = [
        {key: value for key, value in item.items() if value is not None} for item in payload["recommendations"]
    ]
    if payload.get("current_plan_id") is None:
        payload.pop("current_plan_id", None)
    return payload


def quote_recommendations(account: str) -> dict[str, Any]:
    products = recommend_products(account, limit=5)
    plans = recommend_subscription_plan(account, limit=3)
    return {
        "account": resolve_account(account),
        "similar_accounts": products.get("similar_accounts") or plans.get("similar_accounts") or [],
        "products": products["recommendations"],
        "plans": plans["recommendations"],
        "current_plan_id": plans.get("current_plan_id"),
    }


def create_quote(account: str, product_id: str, plan_id: str | None = None, quantity: int = 1) -> dict[str, Any]:
    record = resolve_account(account)
    qty = int(quantity or 1)
    if qty < 1:
        raise ValueError("quantity must be at least 1")
    conn = _connect()
    try:
        product = conn.execute("SELECT * FROM products WHERE product_id = ?", (product_id,)).fetchone()
        if product is None:
            raise ValueError(f"Unknown product {product_id!r}")
        plan = None
        if plan_id:
            plan = conn.execute("SELECT * FROM subscription_plans WHERE plan_id = ?", (plan_id,)).fetchone()
            if plan is None:
                raise ValueError(f"Unknown plan {plan_id!r}")
        quote_id = f"Q-{uuid.uuid4().hex[:8].upper()}"
        amount = round(float(product["monthly_cost"]) * qty + (float(plan["monthly_price"]) if plan else 0.0), 2)
        conn.execute(
            "INSERT INTO quotes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                quote_id,
                record["account_id"],
                product["product_id"],
                plan["plan_id"] if plan else None,
                qty,
                amount,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "created",
            ),
        )
        conn.commit()
        return {
            "quote_id": quote_id,
            "account_id": record["account_id"],
            "account_name": record["name"],
            "product_id": product["product_id"],
            "product_name": product["name"],
            "plan_id": plan["plan_id"] if plan else None,
            "plan_name": plan["name"] if plan else None,
            "quantity": qty,
            "amount": amount,
            "status": "created",
        }
    finally:
        conn.close()


def list_products(product_type: str | None = None) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        if product_type:
            rows = conn.execute("SELECT * FROM products WHERE product_type = ? ORDER BY product_id", (product_type,))
        else:
            rows = conn.execute("SELECT * FROM products ORDER BY product_id")
        items = []
        for row in rows:
            item = dict(row)
            item["features"] = json.loads(item["features"])
            items.append(item)
        return items
    finally:
        conn.close()


def crm_counts() -> dict[str, int]:
    conn = _connect()
    try:
        tables = [
            "accounts",
            "daily_usage",
            "products",
            "transactions",
            "subscription_plans",
            "subscriptions",
            "quotes",
        ]
        return {name: int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]) for name in tables}
    finally:
        conn.close()
