"""Train usage forecast and recommendation models from the CRM database."""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CRM_DB, CRM_MODEL_DIR

HORIZONS = {
    "next_week": 7,
    "next_month": 30,
    "next_3_months": 90,
}
TYPE_INDEX = {"retail": 0, "healthcare": 1, "enterprise": 2}


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(CRM_DB)
    conn.row_factory = sqlite3.Row
    return conn


def _usage_frame(conn: sqlite3.Connection) -> dict[str, list[tuple[date, float]]]:
    rows = conn.execute(
        "SELECT account_id, usage_date, usage_gb FROM daily_usage ORDER BY account_id, usage_date"
    ).fetchall()
    series: dict[str, list[tuple[date, float]]] = defaultdict(list)
    for row in rows:
        series[row["account_id"]].append((date.fromisoformat(row["usage_date"]), float(row["usage_gb"])))
    return series


def window_features(values: list[float], account_type: str, month: int) -> list[float]:
    arr = np.array(values, dtype=float) if values else np.array([0.0])
    last_7 = arr[-7:] if len(arr) >= 7 else arr
    last_30 = arr[-30:] if len(arr) >= 30 else arr
    last_90 = arr[-90:] if len(arr) >= 90 else arr
    trend = float(last_30[-1] - last_30[0]) if len(last_30) > 1 else 0.0
    one_hot = [0.0, 0.0, 0.0]
    one_hot[TYPE_INDEX[account_type]] = 1.0
    return [
        *one_hot,
        float(last_7.mean()),
        float(last_30.mean()),
        float(last_90.mean()),
        float(last_30.std() if len(last_30) > 1 else 0.0),
        trend,
        float(month),
    ]


def train_forecast(conn: sqlite3.Connection) -> dict:
    accounts = {
        row["account_id"]: row["account_type"]
        for row in conn.execute("SELECT account_id, account_type FROM accounts")
    }
    series = _usage_frame(conn)
    models = {}
    bands: dict[str, dict[str, dict[str, float]]] = {}
    type_daily = {
        row["account_type"]: float(row["avg_gb"])
        for row in conn.execute(
            """
            SELECT a.account_type, AVG(u.usage_gb) AS avg_gb
            FROM daily_usage u
            JOIN accounts a ON a.account_id = u.account_id
            GROUP BY a.account_type
            """
        )
    }
    for horizon, days in HORIZONS.items():
        features = []
        targets = []
        types = []
        for account_id, points in series.items():
            values = [usage for _, usage in points]
            dates = [day for day, _ in points]
            account_type = accounts[account_id]
            for index in range(120, len(values) - days, 30):
                features.append(window_features(values[:index], account_type, dates[index - 1].month))
                targets.append(float(sum(values[index : index + days])))
                types.append(account_type)
        model = GradientBoostingRegressor(random_state=42)
        model.fit(np.array(features), np.array(targets))
        preds = model.predict(np.array(features))
        bands[horizon] = {}
        for account_type in TYPE_INDEX:
            typed = [float(pred) for pred, kind in zip(preds, types) if kind == account_type]
            bands[horizon][account_type] = {
                "low": float(np.quantile(typed, 0.33)),
                "high": float(np.quantile(typed, 0.66)),
            }
        models[horizon] = model
    return {
        "models": models,
        "bands": bands,
        "horizons": HORIZONS,
        "type_daily": type_daily,
    }


def account_vectors(conn: sqlite3.Connection) -> tuple[list[str], np.ndarray, dict[str, str], dict[str, float]]:
    accounts = list(conn.execute("SELECT account_id, account_type FROM accounts ORDER BY account_id"))
    usage = {
        row["account_id"]: float(row["avg_gb"])
        for row in conn.execute(
            "SELECT account_id, AVG(usage_gb) AS avg_gb FROM daily_usage GROUP BY account_id"
        )
    }
    bought = defaultdict(set)
    for row in conn.execute("SELECT account_id, product_id FROM transactions"):
        bought[row["account_id"]].add(row["product_id"])
    ids = [row["account_id"] for row in accounts]
    types = {row["account_id"]: row["account_type"] for row in accounts}
    vectors = []
    for account_id in ids:
        one_hot = [0.0, 0.0, 0.0]
        one_hot[TYPE_INDEX[types[account_id]]] = 1.0
        vectors.append([*one_hot, usage.get(account_id, 0.0), float(len(bought[account_id]))])
    return ids, np.array(vectors, dtype=float), types, usage


def train_product_recommender(conn: sqlite3.Connection) -> dict:
    ids, vectors, types, usage = account_vectors(conn)
    neighbors = NearestNeighbors(n_neighbors=min(8, len(ids)), metric="euclidean")
    neighbors.fit(vectors)
    purchases = defaultdict(list)
    for row in conn.execute("SELECT account_id, product_id, quantity FROM transactions"):
        purchases[row["account_id"]].append((row["product_id"], int(row["quantity"])))
    products = {row["product_id"]: dict(row) for row in conn.execute("SELECT * FROM products")}
    type_daily = {
        row["account_type"]: float(row["avg_gb"])
        for row in conn.execute(
            """
            SELECT a.account_type, AVG(u.usage_gb) AS avg_gb
            FROM daily_usage u
            JOIN accounts a ON a.account_id = u.account_id
            GROUP BY a.account_type
            """
        )
    }
    return {
        "account_ids": ids,
        "vectors": vectors,
        "types": types,
        "usage": usage,
        "type_daily": type_daily,
        "neighbors": neighbors,
        "purchases": dict(purchases),
        "products": products,
    }


def train_plan_recommender(conn: sqlite3.Connection) -> dict:
    ids, vectors, types, usage = account_vectors(conn)
    neighbors = NearestNeighbors(n_neighbors=min(8, len(ids)), metric="euclidean")
    neighbors.fit(vectors)
    plans = {row["plan_id"]: dict(row) for row in conn.execute("SELECT * FROM subscription_plans")}
    subscriptions = {
        row["account_id"]: row["plan_id"]
        for row in conn.execute("SELECT account_id, plan_id FROM subscriptions WHERE status = 'active'")
    }
    type_daily = {
        row["account_type"]: float(row["avg_gb"])
        for row in conn.execute(
            """
            SELECT a.account_type, AVG(u.usage_gb) AS avg_gb
            FROM daily_usage u
            JOIN accounts a ON a.account_id = u.account_id
            GROUP BY a.account_type
            """
        )
    }
    return {
        "account_ids": ids,
        "vectors": vectors,
        "types": types,
        "usage": usage,
        "type_daily": type_daily,
        "neighbors": neighbors,
        "plans": plans,
        "subscriptions": subscriptions,
    }


def train(model_dir: Path = CRM_MODEL_DIR) -> Path:
    if not CRM_DB.exists():
        raise FileNotFoundError(f"CRM database not found at {CRM_DB}")
    model_dir.mkdir(parents=True, exist_ok=True)
    conn = _connect()
    try:
        forecast = train_forecast(conn)
        products = train_product_recommender(conn)
        plans = train_plan_recommender(conn)
    finally:
        conn.close()
    joblib.dump(forecast, model_dir / "forecast.joblib")
    joblib.dump(products, model_dir / "product_recommender.joblib")
    joblib.dump(plans, model_dir / "plan_recommender.joblib")
    meta = {
        "horizons": list(HORIZONS),
        "forecast_model": "GradientBoostingRegressor",
        "product_recommender": "NearestNeighbors + purchase patterns",
        "plan_recommender": "NearestNeighbors + subscription patterns",
    }
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote models to {model_dir}")
    return model_dir


if __name__ == "__main__":
    train()
