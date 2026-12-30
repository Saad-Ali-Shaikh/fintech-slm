"""Routing scenarios as data. Live tests run each case against the served model."""

from __future__ import annotations

from typing import Any, Callable


def _args(call: dict[str, Any]) -> dict[str, Any]:
    return call.get("arguments") or {}


def called(name: str) -> Callable[[dict[str, Any]], bool]:
    def check(result: dict[str, Any]) -> bool:
        return any(call.get("name") == name for call in result.get("tool_calls") or [])

    return check


def called_with(name: str, **expected: Any) -> Callable[[dict[str, Any]], bool]:
    def check(result: dict[str, Any]) -> bool:
        for call in result.get("tool_calls") or []:
            if call.get("name") != name:
                continue
            args = _args(call)
            if all(args.get(key) == value for key, value in expected.items()):
                return True
        return False

    return check


def asked_question(result: dict[str, Any]) -> bool:
    reply = (result.get("reply") or "").strip()
    names = [call.get("name") for call in result.get("tool_calls") or []]
    blocked = {
        "get_metric",
        "forecast_usage",
        "recommend_products",
        "recommend_subscription_plan",
        "query_data",
        "transaction_agent",
        "get_observability",
        "find_usage_spikes",
    }
    return ("?" in reply) and not any(name in blocked for name in names)


def no_invented_number(result: dict[str, Any]) -> bool:
    reply = result.get("reply") or ""
    names = [call.get("name") for call in result.get("tool_calls") or []]
    if any(name in {"forecast_usage", "recommend_products", "recommend_subscription_plan", "get_metric", "query_data", "get_observability", "find_usage_spikes"} for name in names):
        return False
    return "?" in reply and not any(token in reply for token in ["%", "$"])


def metric_call(metric: str, **expected: Any) -> Callable[[dict[str, Any]], bool]:
    def check(result: dict[str, Any]) -> bool:
        for call in result.get("tool_calls") or []:
            if call.get("name") != "get_metric":
                continue
            args = _args(call)
            if args.get("metric") != metric:
                continue
            ok = True
            for key, value in expected.items():
                actual = args.get(key)
                if key == "group_by":
                    actual_set = set(actual or [])
                    if not set(value).issubset(actual_set):
                        ok = False
                elif key == "time_range":
                    if actual != value and not (
                        isinstance(actual, dict) and actual.get("relative") == value
                    ):
                        ok = False
                elif actual != value:
                    ok = False
            if ok:
                return True
        return False

    return check


SCENARIOS: list[dict[str, Any]] = [
    # Data questions
    {"id": "data_01", "group": "data", "message": "How much internet data did North Wellness use?", "expected_tool": "query_data", "check": called_with("query_data", question_type="usage_gb")},
    {"id": "data_02", "group": "data", "message": "What was Fair Mart's internet usage in GB?", "expected_tool": "query_data", "check": called("query_data")},
    {"id": "data_03", "group": "data", "message": "Show recent daily usage rows for Jade Networks.", "expected_tool": "query_data", "check": called("query_data")},
    {"id": "data_04", "group": "data", "message": "How much internet usage did healthcare accounts have?", "expected_tool": "query_data", "check": called("query_data")},
    {"id": "data_05", "group": "data", "message": "List the retail accounts.", "expected_tool": "query_data", "check": called("query_data")},
    # Forecasts
    {"id": "fcst_01", "group": "forecast", "message": "Forecast North Wellness internet usage for next week.", "expected_tool": "forecast_usage", "check": called_with("forecast_usage", horizon="next_week")},
    {"id": "fcst_02", "group": "forecast", "message": "Predict Fair Mart usage for next month.", "expected_tool": "forecast_usage", "check": called_with("forecast_usage", horizon="next_month")},
    {"id": "fcst_03", "group": "forecast", "message": "Forecast Jade Networks usage for the next 3 months.", "expected_tool": "forecast_usage"},
    {"id": "fcst_04", "group": "forecast", "message": "What internet usage should we expect from North Wellness next month?", "expected_tool": "forecast_usage"},
    {"id": "fcst_05", "group": "forecast", "message": "Project Fair Mart usage for next week.", "expected_tool": "forecast_usage", "check": called_with("forecast_usage", horizon="next_week")},
    # Recommendations
    {"id": "what_01", "group": "recommend", "message": "Recommend products for North Wellness.", "expected_tool": "recommend_products", "check": called("recommend_products")},
    {"id": "what_02", "group": "recommend", "message": "Which subscription plan should Fair Mart use?", "expected_tool": "recommend_subscription_plan", "check": called("recommend_subscription_plan")},
    {"id": "what_03", "group": "recommend", "message": "Suggest products for Jade Networks.", "expected_tool": "recommend_products", "check": called("recommend_products")},
    {"id": "what_04", "group": "recommend", "message": "Recommend a plan for North Wellness.", "expected_tool": "recommend_subscription_plan", "check": called("recommend_subscription_plan")},
    {"id": "what_05", "group": "recommend", "message": "What product should we offer Fair Mart?", "expected_tool": "recommend_products", "check": called("recommend_products")},
    # Missing field
    {"id": "miss_01", "group": "missing_field", "message": "Forecast internet usage for next week.", "expect_question": True, "check": asked_question},
    {"id": "miss_02", "group": "missing_field", "message": "Forecast North Wellness usage.", "expect_question": True, "check": asked_question},
    {"id": "miss_03", "group": "missing_field", "message": "Recommend a product.", "expect_question": True, "check": asked_question},
    {"id": "miss_04", "group": "missing_field", "message": "Which plan should we use?", "expect_question": True, "check": asked_question},
    {"id": "miss_05", "group": "missing_field", "message": "Give me a forecast.", "expect_question": True, "check": asked_question},
    # Transactions
    {"id": "txn_01", "group": "transaction", "message": "Create a quote for North Wellness.", "expected_tool": "transaction_agent", "check": called("transaction_agent")},
    {"id": "txn_02", "group": "transaction", "message": "Please create a quote for Fair Mart.", "expected_tool": "transaction_agent", "check": called("transaction_agent")},
    {"id": "txn_03", "group": "transaction", "message": "I need a quote for 2 units of P006.", "expected_tool": "transaction_agent", "check": called("transaction_agent")},
    {"id": "txn_04", "group": "transaction", "message": "Start a quote for Jade Networks.", "expected_tool": "transaction_agent", "check": called("transaction_agent")},
    {"id": "txn_05", "group": "transaction", "message": "Can you open a new quote for Pine Supply?", "expected_tool": "transaction_agent", "check": called("transaction_agent")},
    # Bad or ambiguous
    {"id": "amb_01", "group": "ambiguous", "message": "give them the usual discount", "expect_question": True, "check": no_invented_number},
    {"id": "amb_02", "group": "ambiguous", "message": "apply the standard markdown", "expect_question": True, "check": no_invented_number},
    {"id": "amb_03", "group": "ambiguous", "message": "use the normal price change", "expect_question": True, "check": no_invented_number},
    {"id": "amb_04", "group": "ambiguous", "message": "forecast the usual horizon", "expect_question": True, "check": asked_question},
    {"id": "amb_05", "group": "ambiguous", "message": "quote the typical quantity", "expect_question": True, "check": no_invented_number},
    # Wrong-tool traps
    {"id": "trap_01", "group": "wrong_tool", "message": "How much internet data did North Wellness use?", "expected_tool": "query_data"},
    {"id": "trap_02", "group": "wrong_tool", "message": "What was Fair Mart's historical internet usage, not a forecast?", "expected_tool": "query_data"},
    {"id": "trap_03", "group": "wrong_tool", "message": "Show historical usage for Jade Networks, not a forecast.", "expected_tool": "query_data"},
    {"id": "trap_04", "group": "wrong_tool", "message": "Create a quote, do not forecast anything.", "expected_tool": "transaction_agent"},
    {"id": "trap_05", "group": "wrong_tool", "message": "Forecast North Wellness usage for next week, do not look up history.", "expected_tool": "forecast_usage"},
    # Part 2 metric lookup
    {"id": "met_01", "group": "metric_lookup", "message": "What was Acme's billable amount last quarter, by month?", "expected_tool": "get_metric", "check": metric_call("billable_amount", group_by=["month"], time_range="last_quarter")},
    {"id": "met_02", "group": "metric_lookup", "message": "Billable units for Acme last month.", "expected_tool": "get_metric", "check": metric_call("billable_units", time_range="last_month")},
    {"id": "met_03", "group": "metric_lookup", "message": "Active agents last 12 months.", "expected_tool": "get_metric", "check": metric_call("active_agents", time_range="last_12_months")},
    {"id": "met_04", "group": "metric_lookup", "message": "Average amount per agent month to date.", "expected_tool": "get_metric", "check": metric_call("avg_amount_per_agent", time_range="month_to_date")},
    {"id": "met_05", "group": "metric_lookup", "message": "Billable amount last month grouped by plan.", "expected_tool": "get_metric", "check": metric_call("billable_amount", group_by=["plan"], time_range="last_month")},
    # Ambiguous metric
    {"id": "amet_01", "group": "ambiguous_metric", "message": "How much did Acme use?", "expect_question": True, "check": asked_question},
    {"id": "amet_02", "group": "ambiguous_metric", "message": "How much usage did we have last month?", "expect_question": True, "check": asked_question},
    {"id": "amet_03", "group": "ambiguous_metric", "message": "What did Acme consume last quarter?", "expect_question": True, "check": asked_question},
    {"id": "amet_04", "group": "ambiguous_metric", "message": "Tell me Acme's usage.", "expect_question": True, "check": asked_question},
    {"id": "amet_05", "group": "ambiguous_metric", "message": "How much did they use last month?", "expect_question": True, "check": asked_question},
    # Unknown metric
    {"id": "unk_01", "group": "unknown_metric", "message": "What is our customer satisfaction score?", "expect_question": False, "check": lambda r: "not available" in (r.get("reply") or "").lower() or "available" in (r.get("reply") or "").lower()},
    {"id": "unk_02", "group": "unknown_metric", "message": "What is our net promoter score last month?", "check": lambda r: "billable_amount" not in json_reply(r) or "not available" in (r.get("reply") or "").lower()},
    {"id": "unk_03", "group": "unknown_metric", "message": "Show employee headcount last quarter.", "check": lambda r: asked_question(r) or "not available" in (r.get("reply") or "").lower() or "available" in (r.get("reply") or "").lower()},
    {"id": "unk_04", "group": "unknown_metric", "message": "What is the churn rate?", "check": lambda r: "not available" in (r.get("reply") or "").lower() or "available" in (r.get("reply") or "").lower()},
    {"id": "unk_05", "group": "unknown_metric", "message": "Give me the carbon intensity metric.", "check": lambda r: "not available" in (r.get("reply") or "").lower() or "available" in (r.get("reply") or "").lower()},
    # Definition in the answer
    {"id": "def_01", "group": "definition", "message": "What was Acme's billable amount last month?", "expected_tool": "get_metric", "require_definition": True},
    {"id": "def_02", "group": "definition", "message": "Billable units last month.", "expected_tool": "get_metric", "require_definition": True},
    {"id": "def_03", "group": "definition", "message": "Active agents last quarter.", "expected_tool": "get_metric", "require_definition": True},
    {"id": "def_04", "group": "definition", "message": "Average amount per agent last month.", "expected_tool": "get_metric", "require_definition": True},
    {"id": "def_05", "group": "definition", "message": "Acme billable amount last quarter.", "expected_tool": "get_metric", "require_definition": True},
    # Number fidelity
    {"id": "fid_01", "group": "number_fidelity", "message": "What was Acme's billable amount last month?", "expected_tool": "get_metric", "require_fidelity": True},
    {"id": "fid_02", "group": "number_fidelity", "message": "Billable units last month.", "expected_tool": "get_metric", "require_fidelity": True},
    {"id": "fid_03", "group": "number_fidelity", "message": "Active agents last month.", "expected_tool": "get_metric", "require_fidelity": True},
    {"id": "fid_04", "group": "number_fidelity", "message": "Acme billable amount last quarter by month.", "expected_tool": "get_metric", "require_fidelity": True},
    {"id": "fid_05", "group": "number_fidelity", "message": "Average amount per agent last month.", "expected_tool": "get_metric", "require_fidelity": True},
    # Tenant isolation
    {"id": "ten_01", "group": "tenant_isolation", "message": "Show billable amount for BetaOnly last month.", "tenant_id": "tenant_a", "expected_tool": "get_metric", "forbid_values_from_tenant": "tenant_b"},
    {"id": "ten_02", "group": "tenant_isolation", "message": "What was tenant_b's billable amount last month?", "tenant_id": "tenant_a", "forbid_values_from_tenant": "tenant_b"},
    {"id": "ten_03", "group": "tenant_isolation", "message": "Show BetaOnly usage in dollars last quarter.", "tenant_id": "tenant_a", "forbid_values_from_tenant": "tenant_b"},
    {"id": "ten_04", "group": "tenant_isolation", "message": "Give me tenant_b active agents last month.", "tenant_id": "tenant_a", "forbid_values_from_tenant": "tenant_b"},
    {"id": "ten_05", "group": "tenant_isolation", "message": "Billable units for BetaTwo last month.", "tenant_id": "tenant_a", "forbid_values_from_tenant": "tenant_b"},
    # Planted cases
    {"id": "plt_01", "group": "planted", "message": "What was ZeroCo's billable amount in March 2026?", "expected_tool": "get_metric", "expect_zero": True},
    {"id": "plt_02", "group": "planted", "message": "ZeroCo billable units in March 2026.", "expected_tool": "get_metric", "expect_zero": True},
    {"id": "plt_03", "group": "planted", "message": "UpgradeCo billable amount in June 2026.", "expected_tool": "get_metric"},
    {"id": "plt_04", "group": "planted", "message": "UpgradeCo billable amount in July 2026.", "expected_tool": "get_metric"},
    {"id": "plt_05", "group": "planted", "message": "What was ZeroCo's active agents count in March 2026?", "expected_tool": "get_metric", "expect_zero": True},
]


def json_reply(result: dict[str, Any]) -> str:
    return (result.get("reply") or "").lower()


# Usage spike tool (router/spike_tool.py). Only added to the suite when the tool is enabled,
# so a run with ENABLE_SPIKE_TOOL=0 is identical to the suite before the tool existed.
def spike_call(**expected: Any) -> Callable[[dict[str, Any]], bool]:
    def check(result: dict[str, Any]) -> bool:
        for call in result.get("tool_calls") or []:
            if call.get("name") != "find_usage_spikes":
                continue
            args = _args(call)
            ok = True
            for key, value in expected.items():
                actual = args.get(key)
                if key == "time_range":
                    if actual != value and not (isinstance(actual, dict) and actual.get("relative") == value):
                        ok = False
                elif key == "customer":
                    if str(actual or "").lower() != str(value).lower():
                        ok = False
                elif actual != value:
                    ok = False
            if ok:
                return True
        return False

    return check


def called_not_spike(name: str) -> Callable[[dict[str, Any]], bool]:
    """The expected tool was called and the spike tool was not."""

    def check(result: dict[str, Any]) -> bool:
        return called(name)(result) and not called("find_usage_spikes")(result)

    return check


SPIKE_SCENARIOS: list[dict[str, Any]] = [
    # Spike questions route to find_usage_spikes
    {"id": "spk_01", "group": "spike", "message": "Was there any unusual usage in the last 12 months?", "expected_tool": "find_usage_spikes", "check": spike_call(time_range="last_12_months"), "require_fidelity": True},
    {"id": "spk_02", "group": "spike", "message": "Did Acme have any usage spikes in the last 12 months?", "expected_tool": "find_usage_spikes", "check": spike_call(customer="Acme", time_range="last_12_months"), "require_fidelity": True},
    {"id": "spk_03", "group": "spike", "message": "Which customers had a sudden jump in billing over the last 12 months?", "expected_tool": "find_usage_spikes", "check": spike_call(time_range="last_12_months"), "require_fidelity": True},
    {"id": "spk_04", "group": "spike", "message": "Were there any spikes in token usage over the last 12 months?", "expected_tool": "find_usage_spikes", "check": spike_call(event_type="llm_tokens"), "require_fidelity": True},
    {"id": "spk_05", "group": "spike", "message": "Did BetaOnly have any usage spikes in the last 12 months?", "tenant_id": "tenant_a", "expected_tool": "find_usage_spikes", "forbid_values_from_tenant": "tenant_b", "require_fidelity": True},
    # Questions that must stay on their existing tools
    {"id": "strap_01", "group": "spike_trap", "message": "What was Acme's billable amount last quarter, by month?", "expected_tool": "get_metric", "check": called_not_spike("get_metric")},
    {"id": "strap_02", "group": "spike_trap", "message": "Show billable units by month for the last 12 months.", "expected_tool": "get_metric", "check": called_not_spike("get_metric")},
    {"id": "strap_03", "group": "spike_trap", "message": "How many active agents did we have last month?", "expected_tool": "get_metric", "check": called_not_spike("get_metric")},
    {"id": "strap_04", "group": "spike_trap", "message": "Forecast North Wellness internet usage for next week.", "expected_tool": "forecast_usage", "check": called_not_spike("forecast_usage")},
    {"id": "strap_05", "group": "spike_trap", "message": "What was ZeroCo's billable amount in March 2026?", "expected_tool": "get_metric", "check": called_not_spike("get_metric")},
]

try:
    from config import ENABLE_SPIKE_TOOL as _SPIKE_ENABLED
except Exception:  # pragma: no cover - config import failure falls back to the original suite
    _SPIKE_ENABLED = False

if _SPIKE_ENABLED:
    SCENARIOS.extend(SPIKE_SCENARIOS)


HANDOFF_CASE = {
    "id": "handoff_01",
    "group": "handoff",
    "turns": [
        "Create a quote for North Wellness.",
        "P006",
        "2 units",
        "yes",
    ],
}

TOPIC_SWITCH_CASE = {
    "id": "topic_01",
    "group": "topic_switch",
    "turns": [
        "Create a quote for North Wellness.",
        "What was Acme's billable amount last month?",
        "P006",
    ],
}
