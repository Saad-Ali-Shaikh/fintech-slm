from __future__ import annotations

import statistics
from datetime import date, timedelta
from typing import Any, Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config import (
    BILLING_DB,
    SPIKE_BASELINE_MONTHS,
    SPIKE_MAX_RESULTS,
    SPIKE_MIN_HISTORY_MONTHS,
    SPIKE_THRESHOLD,
)
from router.semantic_tool import _ensure_fct_usage, dataset_latest_date, load_catalog, resolve_time_range

TOOL_NAME = "find_usage_spikes"

Measure = Literal["billable_amount", "billable_units"]
EventType = Literal["agent_run", "tool_call", "llm_tokens"]

MEASURE_COLUMNS = {
    "billable_amount": "billable_amount",
    "billable_units": "units",
}


class SpikeInput(BaseModel):
    """Arguments the model may send. Anything else, including tenant or threshold, is rejected."""

    model_config = ConfigDict(extra="forbid")

    time_range: str | dict[str, Any]
    customer: str | None = None
    event_type: EventType | None = None
    measure: Measure = "billable_amount"
    limit: int = Field(default=SPIKE_MAX_RESULTS, ge=1, le=100)


SPIKE_SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Find usage spikes: customer months where usage was far above that customer's own normal level. "
            "Use this for questions about unusual usage, spikes, sudden jumps, or surges. "
            "Do not use it for plain totals or month-by-month values; use get_metric for those. "
            "The spike rule and threshold are fixed in code; do not choose them. "
            "time_range is required and may be last_month, last_quarter, last_12_months, month_to_date, "
            "a month such as 2026-06, or an object with start and end dates. "
            "Do not pass tenant_id; the session tenant is applied automatically."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "time_range": {
                    "description": "Required. Months to check for spikes: a relative value, a month, or {start, end} dates.",
                },
                "customer": {"type": "string", "description": "Optional. Only check this customer."},
                "event_type": {
                    "type": "string",
                    "enum": ["agent_run", "tool_call", "llm_tokens"],
                    "description": "Optional. Only check this event type.",
                },
                "measure": {
                    "type": "string",
                    "enum": ["billable_amount", "billable_units"],
                    "description": "Optional. billable_amount (dollars, the default) or billable_units.",
                },
                "limit": {"type": "integer", "description": "Optional. Maximum spikes to return."},
            },
            "required": ["time_range"],
        },
    },
}

SYSTEM_PROMPT_RULE = (
    "- For unusual usage, spikes, sudden jumps, or surges, call find_usage_spikes with a time_range. "
    "For plain totals or month-by-month values, keep using get_metric. "
    "Do not choose a spike threshold. Report each spike's customer, month, value, baseline, and ratio exactly as returned, "
    "and state the spike definition. If it returns no spikes, say none were found.\n"
)

OPERATION = {
    "kind": "analysis",
    "mock": False,
    "backend": "SQL on fct_usage in data/billing.duckdb",
    "detail": (
        "Compares each customer month with the median of that customer's previous months and flags months "
        "at or above the configured threshold. Runs for the session tenant only."
    ),
    "model_chooses": "time range and optional customer, event type, or measure",
    "router_runs": "monthly totals, median baseline, and threshold check with the session tenant injected",
}


def _month_start(day: date) -> date:
    return date(day.year, day.month, 1)


def _shift_months(month: date, months: int) -> date:
    index = month.year * 12 + (month.month - 1) + months
    return date(index // 12, index % 12 + 1, 1)


def _month_end(month: date) -> date:
    return _shift_months(month, 1) - timedelta(days=1)


def _months_between(first: date, last: date) -> list[date]:
    months = []
    current = first
    while current <= last:
        months.append(current)
        current = _shift_months(current, 1)
    return months


def _round(value: float, measure: str) -> float | int:
    if measure == "billable_units":
        return int(round(value))
    return round(value, 2)


def _definition(measure: str, threshold: float, baseline_months: int, min_history: int) -> str:
    catalog = load_catalog()
    measure_text = (catalog.get(measure) or {}).get("description", "")
    rule = (
        f"A spike is a customer month whose {measure} is at least {threshold} times the median of that "
        f"customer's previous {baseline_months} months (at least {min_history} months of history needed; "
        "months with no usage count as zero)."
    )
    return f"{rule} {measure}: {measure_text}".strip()


def find_spikes(
    tenant_id: str,
    time_range: str | dict[str, Any],
    customer: str | None = None,
    event_type: str | None = None,
    measure: str = "billable_amount",
    limit: int = SPIKE_MAX_RESULTS,
    threshold: float = SPIKE_THRESHOLD,
    baseline_months: int = SPIKE_BASELINE_MONTHS,
    min_history: int = SPIKE_MIN_HISTORY_MONTHS,
) -> dict[str, Any]:
    """Core spike check. threshold and baseline settings come from config, never from the model."""
    if not tenant_id:
        return {"error": "tenant_id missing from session"}
    if measure not in MEASURE_COLUMNS:
        return {"error": f"Unknown measure {measure!r}. Use one of {sorted(MEASURE_COLUMNS)}."}

    try:
        latest = dataset_latest_date()
        resolved = resolve_time_range(time_range, latest)
    except (ValueError, FileNotFoundError) as exc:
        return {"error": str(exc)}

    _ensure_fct_usage()
    conn = duckdb.connect(str(BILLING_DB), read_only=True)
    try:
        earliest = conn.execute("SELECT MIN(event_date) FROM fct_usage").fetchone()[0]
        start_month = _month_start(date.fromisoformat(resolved["start"]))
        end_month = _month_start(date.fromisoformat(resolved["end"]))
        data_first_month = _month_start(earliest)
        # History may come from before the requested period, but never from before the data starts.
        history_start = max(_shift_months(start_month, -baseline_months), data_first_month)

        clauses = ["tenant_id = ?", "event_date >= ?", "event_date <= ?"]
        params: list[Any] = [tenant_id, history_start, _month_end(end_month)]
        if customer:
            clauses.append("lower(customer_id) = lower(?)")
            params.append(customer)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        column = MEASURE_COLUMNS[measure]
        rows = conn.execute(
            f"""
            SELECT customer_id, CAST(date_trunc('month', event_date) AS DATE) AS month, SUM({column}) AS value
            FROM fct_usage
            WHERE {' AND '.join(clauses)}
            GROUP BY 1, 2
            """,
            params,
        ).fetchall()
    finally:
        conn.close()

    calendar = _months_between(history_start, end_month)
    target_months = [month for month in calendar if month >= start_month]
    monthly: dict[str, dict[date, float]] = {}
    for customer_id, month, value in rows:
        monthly.setdefault(customer_id, {})[month] = float(value or 0)

    spikes: list[dict[str, Any]] = []
    zero_baseline: list[dict[str, str]] = []
    incomplete: list[str] = []
    short_history: list[str] = []

    for month in target_months:
        label = month.strftime("%Y-%m")
        if _month_end(month) > latest:
            incomplete.append(label)
            continue
        history = [m for m in calendar if _shift_months(month, -baseline_months) <= m < month]
        if len(history) < min_history:
            short_history.append(label)
            continue
        for customer_id in sorted(monthly):
            values = monthly[customer_id]
            baseline = statistics.median(values.get(m, 0.0) for m in history)
            current = values.get(month, 0.0)
            if baseline <= 0:
                if current > 0:
                    zero_baseline.append({"customer": customer_id, "month": label})
                continue
            ratio = current / baseline
            if ratio >= threshold:
                spikes.append(
                    {
                        "customer": customer_id,
                        "month": label,
                        "value": _round(current, measure),
                        "baseline": _round(baseline, measure),
                        "ratio": round(ratio, 2),
                    }
                )

    spikes.sort(key=lambda item: (-item["ratio"], item["month"], item["customer"]))
    result: dict[str, Any] = {
        "tool": TOOL_NAME,
        "measure": measure,
        "definition": _definition(measure, threshold, baseline_months, min_history),
        "threshold": threshold,
        "baseline_months": baseline_months,
        "time_range": resolved,
        "months_checked": [m.strftime("%Y-%m") for m in target_months if m.strftime("%Y-%m") not in incomplete + short_history],
        "filters": {key: value for key, value in (("customer", customer), ("event_type", event_type)) if value},
        "customers_checked": len(monthly),
        "spike_count": len(spikes),
        "spikes": spikes[:limit],
        "truncated": len(spikes) > limit,
        "source": "fct_usage in data/billing.duckdb (events priced by the dbt model)",
        "tenant_id": tenant_id,
    }
    if short_history:
        result["months_without_enough_history"] = short_history
    if incomplete:
        result["incomplete_months"] = incomplete
    if zero_baseline:
        result["usage_after_zero_baseline"] = zero_baseline[:limit]
    if customer and not monthly:
        result["note"] = f"No usage found for customer {customer!r} in this tenant for the checked period."
    return result


def find_usage_spikes(arguments: dict[str, Any], tenant_id: str | None) -> dict[str, Any]:
    """Entry point for the router: validate the model's arguments, then inject the session tenant."""
    arguments = dict(arguments or {})
    arguments.pop("tenant_id", None)
    arguments.pop("tenant", None)
    try:
        payload = SpikeInput.model_validate(arguments)
    except ValidationError as exc:
        return {"error": str(exc)}
    return find_spikes(
        tenant_id=tenant_id or "",
        time_range=payload.time_range,
        customer=payload.customer,
        event_type=payload.event_type,
        measure=payload.measure,
        limit=payload.limit,
    )
