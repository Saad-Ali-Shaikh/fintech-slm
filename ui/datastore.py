"""Read-only datastore explorer for the manual test UI."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

from config import BILLING_DB, CRM_DB
from router.crm import ensure_crm

CRM_TABLES = {
    "accounts": {
        "columns": ["account_id", "name", "account_type", "region", "created_on", "status"],
        "filters": ["account_id", "account_type", "region"],
        "order_by": "name",
    },
    "daily_usage": {
        "columns": ["account_id", "usage_date", "usage_gb"],
        "filters": ["account_id", "account_type", "start_date", "end_date"],
        "order_by": "usage_date DESC, account_id",
    },
    "products": {
        "columns": [
            "product_id",
            "name",
            "product_type",
            "category",
            "monthly_cost",
            "included_gb",
            "support_tier",
        ],
        "filters": ["product_type"],
        "order_by": "product_id",
    },
    "transactions": {
        "columns": ["transaction_id", "account_id", "product_id", "quantity", "amount", "purchased_on"],
        "filters": ["account_id", "start_date", "end_date"],
        "order_by": "purchased_on DESC, transaction_id",
    },
    "subscription_plans": {
        "columns": ["plan_id", "name", "account_type", "monthly_price", "included_gb", "support_tier"],
        "filters": ["account_type"],
        "order_by": "account_type, monthly_price",
    },
    "subscriptions": {
        "columns": ["subscription_id", "account_id", "plan_id", "product_id", "started_on", "status"],
        "filters": ["account_id"],
        "order_by": "subscription_id",
    },
    "quotes": {
        "columns": ["quote_id", "account_id", "product_id", "plan_id", "quantity", "amount", "created_on", "status"],
        "filters": ["account_id"],
        "order_by": "created_on DESC",
    },
}

BILLING_TABLES = {
    "fct_usage": {
        "columns": [
            "event_id",
            "tenant_id",
            "customer_id",
            "agent_id",
            "event_ts",
            "event_date",
            "event_type",
            "units",
            "plan",
            "unit_price",
            "billable_amount",
        ],
        "filters": ["tenant_id", "customer_id", "plan", "event_type", "start_date", "end_date"],
        "order_by": "event_ts, event_id",
    },
    "raw_usage_events": {
        "columns": [
            "event_id",
            "tenant_id",
            "customer_id",
            "agent_id",
            "event_ts",
            "event_type",
            "units",
            "plan",
        ],
        "filters": ["tenant_id", "customer_id", "plan", "event_type", "start_date", "end_date"],
        "order_by": "event_ts, event_id",
    },
    "rate_card": {
        "columns": ["plan", "event_type", "unit_price", "effective_from"],
        "filters": ["plan", "event_type"],
        "order_by": "plan, event_type, effective_from",
    },
    "stg_usage_events": {
        "columns": [
            "event_id",
            "tenant_id",
            "customer_id",
            "agent_id",
            "event_ts",
            "event_date",
            "event_type",
            "units",
            "plan",
        ],
        "filters": ["tenant_id", "customer_id", "plan", "event_type", "start_date", "end_date"],
        "order_by": "event_ts, event_id",
    },
    "stg_rate_card": {
        "columns": ["plan", "event_type", "unit_price", "effective_from"],
        "filters": ["plan", "event_type"],
        "order_by": "plan, event_type, effective_from",
    },
    "time_spine_daily": {
        "columns": ["date_day"],
        "filters": ["start_date", "end_date"],
        "order_by": "date_day",
    },
}

STORES = {
    "crm": {
        "id": "crm",
        "name": "CRM store",
        "engine": "SQLite",
        "path": CRM_DB,
        "used_by": "query_data, forecast_usage, recommend_products, recommend_subscription_plan",
        "summary": "Company accounts, daily internet usage, products, purchases, plans, and quotes.",
        "tables": CRM_TABLES,
    },
    "billing": {
        "id": "billing",
        "name": "Billing store",
        "engine": "DuckDB",
        "path": BILLING_DB,
        "used_by": "list_metrics, get_metric",
        "summary": "Usage events, rate card, and the priced fact table behind governed billing metrics.",
        "tables": BILLING_TABLES,
    },
}

PRESETS = [
    {
        "id": "accounts",
        "label": "All accounts",
        "store": "crm",
        "table": "accounts",
        "filters": {},
        "note": "100 company accounts split across retail, healthcare, and enterprise.",
    },
    {
        "id": "healthcare_accounts",
        "label": "Healthcare accounts",
        "store": "crm",
        "table": "accounts",
        "filters": {"account_type": "healthcare"},
        "note": "Healthcare companies in the CRM store.",
    },
    {
        "id": "north_wellness_usage",
        "label": "North Wellness usage",
        "store": "crm",
        "table": "daily_usage",
        "filters": {"account_id": "A001"},
        "note": "Daily internet usage in GB for account A001.",
    },
    {
        "id": "retail_products",
        "label": "Retail products",
        "store": "crm",
        "table": "products",
        "filters": {"product_type": "retail"},
        "note": "Products sold to retail accounts.",
    },
    {
        "id": "transactions",
        "label": "Product transactions",
        "store": "crm",
        "table": "transactions",
        "filters": {},
        "note": "At least 1,000 product purchases by matching account types.",
    },
    {
        "id": "plans",
        "label": "Subscription plans",
        "store": "crm",
        "table": "subscription_plans",
        "filters": {},
        "note": "Retail, healthcare, and enterprise plans.",
    },
    {
        "id": "acme_last_month",
        "label": "Acme last month",
        "store": "billing",
        "table": "fct_usage",
        "filters": {"tenant_id": "tenant_a", "customer_id": "Acme", "relative": "last_month"},
        "note": "Governed billable amount and units for Acme in the previous calendar month.",
    },
    {
        "id": "zeroco_march",
        "label": "ZeroCo March 2026",
        "store": "billing",
        "table": "fct_usage",
        "filters": {
            "tenant_id": "tenant_a",
            "customer_id": "ZeroCo",
            "start_date": "2026-03-01",
            "end_date": "2026-03-31",
        },
        "note": "Planted zero-usage month. Expect zero events and zero billable amount.",
    },
    {
        "id": "upgrade_june",
        "label": "UpgradeCo June 2026",
        "store": "billing",
        "table": "fct_usage",
        "filters": {
            "tenant_id": "tenant_a",
            "customer_id": "UpgradeCo",
            "start_date": "2026-06-01",
            "end_date": "2026-06-30",
        },
        "note": "UpgradeCo is still on starter in June.",
    },
    {
        "id": "upgrade_july",
        "label": "UpgradeCo July 2026",
        "store": "billing",
        "table": "fct_usage",
        "filters": {
            "tenant_id": "tenant_a",
            "customer_id": "UpgradeCo",
            "start_date": "2026-07-01",
            "end_date": "2026-07-31",
        },
        "note": "UpgradeCo moves to growth on 2026-07-01.",
    },
    {
        "id": "betaonly",
        "label": "BetaOnly last month",
        "store": "billing",
        "table": "fct_usage",
        "filters": {"tenant_id": "tenant_b", "customer_id": "BetaOnly", "relative": "last_month"},
        "note": "tenant_b customer. A tenant_a session must not return these values.",
    },
    {
        "id": "rate_card",
        "label": "Rate card",
        "store": "billing",
        "table": "rate_card",
        "filters": {},
        "note": "Growth tool_call price changes on 2026-07-01.",
    },
]


def _month_end(value: date) -> date:
    if value.month == 12:
        return date(value.year, 12, 31)
    return date(value.year, value.month + 1, 1) - timedelta(days=1)


def _serialize(value: Any) -> Any:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _row_dict(columns: list[str], row: Any) -> dict[str, Any]:
    return {column: _serialize(row[idx]) for idx, column in enumerate(columns)}


def _crm_latest_date() -> date:
    ensure_crm()
    conn = sqlite3.connect(CRM_DB)
    try:
        latest = conn.execute("SELECT MAX(usage_date) FROM daily_usage").fetchone()[0]
    finally:
        conn.close()
    if not latest:
        return date.today()
    return date.fromisoformat(str(latest)[:10])


def _billing_latest_date() -> date:
    conn = duckdb.connect(str(BILLING_DB), read_only=True)
    try:
        latest = conn.execute("SELECT MAX(event_date) FROM fct_usage").fetchone()[0]
    finally:
        conn.close()
    if hasattr(latest, "isoformat"):
        return date.fromisoformat(latest.isoformat()[:10])
    return date.fromisoformat(str(latest)[:10])


def resolve_relative(relative: str, latest: date) -> dict[str, str]:
    key = relative.strip().lower()
    if key == "last_month":
        first_this = date(latest.year, latest.month, 1)
        end = first_this - timedelta(days=1)
        start = date(end.year, end.month, 1)
    elif key == "last_quarter":
        quarter = (latest.month - 1) // 3
        if quarter == 0:
            start = date(latest.year - 1, 10, 1)
            end = date(latest.year - 1, 12, 31)
        else:
            start_month = (quarter - 1) * 3 + 1
            start = date(latest.year, start_month, 1)
            end = _month_end(date(latest.year, start_month + 2, 1))
    else:
        raise ValueError(f"Unknown relative range {relative!r}")
    return {"start": start.isoformat(), "end": end.isoformat(), "relative": key}


def _apply_relative(store_id: str, filters: dict[str, Any]) -> dict[str, Any]:
    resolved = dict(filters)
    relative = resolved.pop("relative", None)
    if not relative:
        return resolved
    latest = _crm_latest_date() if store_id == "crm" else _billing_latest_date()
    window = resolve_relative(str(relative), latest)
    if not resolved.get("start_date"):
        resolved["start_date"] = window["start"]
    if not resolved.get("end_date"):
        resolved["end_date"] = window["end"]
    resolved["_relative"] = window
    return resolved


def _crm_where(table: str, filters: dict[str, Any]) -> tuple[str, list[Any], str]:
    spec = CRM_TABLES[table]
    clauses: list[str] = []
    params: list[Any] = []
    join = ""
    prefix = ""
    if table == "daily_usage" and filters.get("account_type"):
        join = " JOIN accounts a ON a.account_id = daily_usage.account_id"
        prefix = "daily_usage."
        clauses.append("a.account_type = ?")
        params.append(str(filters["account_type"]).lower())
    if filters.get("account_id") and "account_id" in spec["filters"]:
        clauses.append(f"{prefix}account_id = ?")
        params.append(filters["account_id"])
    if filters.get("account_type") and table != "daily_usage" and "account_type" in spec["columns"]:
        clauses.append("account_type = ?")
        params.append(str(filters["account_type"]).lower())
    if filters.get("product_type") and "product_type" in spec["columns"]:
        clauses.append("product_type = ?")
        params.append(str(filters["product_type"]).lower())
    if filters.get("region") and "region" in spec["columns"]:
        clauses.append("region = ?")
        params.append(str(filters["region"]).lower())
    date_column = None
    if "usage_date" in spec["columns"]:
        date_column = f"{prefix}usage_date"
    elif "purchased_on" in spec["columns"]:
        date_column = "purchased_on"
    elif "created_on" in spec["columns"] and table != "accounts":
        date_column = "created_on"
    if date_column and filters.get("start_date"):
        clauses.append(f"{date_column} >= ?")
        params.append(str(filters["start_date"])[:10])
    if date_column and filters.get("end_date"):
        clauses.append(f"{date_column} <= ?")
        params.append(str(filters["end_date"])[:10])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    from_sql = f"{table}{join}"
    return where, params, from_sql


def _billing_where(table: str, filters: dict[str, Any]) -> tuple[str, list[Any]]:
    spec = BILLING_TABLES[table]
    clauses: list[str] = []
    params: list[Any] = []
    for key in ("tenant_id", "customer_id", "plan", "event_type"):
        if key in spec["filters"] and filters.get(key):
            clauses.append(f"{key} = ?")
            params.append(filters[key])
    date_column = "event_date" if "event_date" in spec["columns"] else "date_day" if "date_day" in spec["columns"] else None
    if date_column and filters.get("start_date"):
        clauses.append(f"{date_column} >= ?")
        params.append(str(filters["start_date"])[:10])
    if date_column and filters.get("end_date"):
        clauses.append(f"{date_column} <= ?")
        params.append(str(filters["end_date"])[:10])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


def overview() -> dict[str, Any]:
    ensure_crm()
    stores = []
    for store in STORES.values():
        path: Path = store["path"]
        tables = []
        if store["id"] == "crm":
            conn = sqlite3.connect(path)
            try:
                for name, spec in store["tables"].items():
                    count = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                    tables.append({"name": name, "row_count": count, "columns": spec["columns"], "filters": spec["filters"]})
                dims = {
                    "account_ids": [row[0] for row in conn.execute("SELECT account_id FROM accounts ORDER BY 1")],
                    "account_types": [row[0] for row in conn.execute("SELECT DISTINCT account_type FROM accounts ORDER BY 1")],
                    "regions": [row[0] for row in conn.execute("SELECT DISTINCT region FROM accounts ORDER BY 1")],
                    "product_types": [row[0] for row in conn.execute("SELECT DISTINCT product_type FROM products ORDER BY 1")],
                }
            finally:
                conn.close()
            latest = _crm_latest_date()
        else:
            conn = duckdb.connect(str(path), read_only=True)
            try:
                existing = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
                for name, spec in store["tables"].items():
                    if name not in existing:
                        continue
                    count = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                    tables.append({"name": name, "row_count": count, "columns": spec["columns"], "filters": spec["filters"]})
                dims = {
                    "tenants": [row[0] for row in conn.execute("SELECT DISTINCT tenant_id FROM fct_usage ORDER BY 1").fetchall()],
                    "customers": [
                        {"tenant_id": row[0], "customer_id": row[1]}
                        for row in conn.execute(
                            "SELECT DISTINCT tenant_id, customer_id FROM fct_usage ORDER BY 1, 2"
                        ).fetchall()
                    ],
                    "plans": [row[0] for row in conn.execute("SELECT DISTINCT plan FROM fct_usage ORDER BY 1").fetchall()],
                    "event_types": [row[0] for row in conn.execute("SELECT DISTINCT event_type FROM fct_usage ORDER BY 1").fetchall()],
                }
            finally:
                conn.close()
            latest = _billing_latest_date()
        stores.append(
            {
                "id": store["id"],
                "name": store["name"],
                "engine": store["engine"],
                "path": str(path),
                "used_by": store["used_by"],
                "summary": store["summary"],
                "latest": latest.isoformat(),
                "last_month": resolve_relative("last_month", latest),
                "last_quarter": resolve_relative("last_quarter", latest),
                "tables": tables,
                "dimensions": dims,
            }
        )
    return {"stores": stores, "presets": PRESETS}


def query_rows(
    store_id: str,
    table: str,
    filters: dict[str, Any] | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    if store_id == "query":
        store_id = "crm"
        if table == "usage_monthly":
            table = "daily_usage"
    if store_id not in STORES:
        raise ValueError(f"Unknown store {store_id!r}")
    store = STORES[store_id]
    if table not in store["tables"]:
        raise ValueError(f"Unknown table {table!r} for store {store_id!r}")
    spec = store["tables"][table]
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    applied = _apply_relative(store_id, filters or {})
    relative = applied.pop("_relative", None)
    public_filters = {key: value for key, value in applied.items() if value not in (None, "")}

    if store_id == "crm":
        ensure_crm()
        where, params, from_sql = _crm_where(table, applied)
        columns = spec["columns"]
        select_cols = ", ".join(
            f"daily_usage.{column}" if table == "daily_usage" and "JOIN" in from_sql else column
            for column in columns
        )
        order_by = spec["order_by"]
        if table == "daily_usage" and "JOIN" in from_sql:
            order_by = "daily_usage.usage_date DESC, daily_usage.account_id"
        conn = sqlite3.connect(CRM_DB)
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM {from_sql} {where}", params).fetchone()[0]
            summary: dict[str, Any] = {"row_count": total}
            if table == "daily_usage":
                usage = conn.execute(
                    f"SELECT COALESCE(SUM({'daily_usage.' if 'JOIN' in from_sql else ''}usage_gb), 0) FROM {from_sql} {where}",
                    params,
                ).fetchone()[0]
                summary["usage_gb"] = round(float(usage), 2)
            if table == "transactions":
                amount = conn.execute(
                    f"SELECT COALESCE(SUM(amount), 0) FROM {from_sql} {where}",
                    params,
                ).fetchone()[0]
                summary["amount"] = round(float(amount), 2)
            rows = conn.execute(
                f"SELECT {select_cols} FROM {from_sql} {where} ORDER BY {order_by} LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        finally:
            conn.close()
    else:
        where, params = _billing_where(table, applied)
        conn = duckdb.connect(str(BILLING_DB), read_only=True)
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM {table} {where}", params).fetchone()[0]
            summary = {"row_count": total}
            if table in {"fct_usage", "raw_usage_events", "stg_usage_events"}:
                extra = conn.execute(
                    f"""
                    SELECT
                        COALESCE(SUM(units), 0),
                        COUNT(DISTINCT agent_id),
                        COUNT(DISTINCT customer_id)
                    FROM {table} {where}
                    """,
                    params,
                ).fetchone()
                summary["units"] = float(extra[0])
                summary["active_agents"] = int(extra[1])
                summary["customers"] = int(extra[2])
            if table == "fct_usage":
                amount = conn.execute(
                    f"SELECT COALESCE(SUM(billable_amount), 0) FROM {table} {where}",
                    params,
                ).fetchone()[0]
                summary["billable_amount"] = float(amount)
            rows = conn.execute(
                f"SELECT {', '.join(spec['columns'])} FROM {table} {where} ORDER BY {spec['order_by']} LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        finally:
            conn.close()

    return {
        "store": store_id,
        "table": table,
        "columns": spec["columns"],
        "filters": public_filters,
        "relative": relative,
        "summary": summary,
        "limit": limit,
        "offset": offset,
        "total": total,
        "rows": [_row_dict(spec["columns"], row) for row in rows],
    }
