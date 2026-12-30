from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import BILLING_DB, ENABLE_SPIKE_TOOL, SPIKE_BASELINE_MONTHS, SPIKE_THRESHOLD
from router.router import SessionState, _execute_tool, tool_schemas
from router.spike_tool import TOOL_NAME

CASES = [
    ("Was there any unusual usage in the last 12 months?", "tenant_a", {"time_range": "last_12_months"}),
    ("Did Acme have any usage spikes in the last 12 months?", "tenant_a", {"time_range": "last_12_months", "customer": "Acme"}),
    ("Any spikes in token usage (units) over the last 12 months?", "tenant_a",
     {"time_range": "last_12_months", "event_type": "llm_tokens", "measure": "billable_units"}),
    ("Any unusual usage last quarter? (the months right after the June spike)", "tenant_a", {"time_range": "last_quarter"}),
    ("tenant_c is 4x bigger all year. Any spikes?", "tenant_c", {"time_range": "last_12_months"}),
    ("tenant_a user asks about BetaOnly, a tenant_b customer, and the model also sends tenant_id=tenant_b",
     "tenant_a", {"time_range": "last_12_months", "customer": "BetaOnly", "tenant_id": "tenant_b"}),
    ("The model tries to choose its own threshold", "tenant_a", {"time_range": "last_12_months", "threshold": 1.1}),
]


def show(question: str, tenant: str, arguments: dict) -> None:
    print("=" * 90)
    print(f"Question : {question}")
    print(f"Session  : {tenant}")
    print(f"Model sends -> {TOOL_NAME}({arguments})")
    session = SessionState(session_id="spike-demo", tenant_id=tenant, user_id="cfo")
    result = _execute_tool(session, TOOL_NAME, arguments)
    if "error" in result:
        print(f"Tool returns an ERROR: {result['error'].splitlines()[0]} ...")
        return
    print(f"Tool ran for tenant {result['tenant_id']}, measure {result['measure']}, "
          f"period {result['time_range']['start']} to {result['time_range']['end']}")
    print(f"Months checked: {', '.join(result['months_checked']) or 'none'}")
    if result.get("months_without_enough_history"):
        print(f"Not judged (too little history): {', '.join(result['months_without_enough_history'])}")
    print(f"Customers checked: {result['customers_checked']}   Spikes found: {result['spike_count']}")
    if result.get("note"):
        print(f"Note: {result['note']}")
    if result["spikes"]:
        print(f"  {'customer':<12}{'month':<10}{'value':>14}{'normal (median)':>18}{'ratio':>8}")
        for spike in result["spikes"]:
            print(f"  {spike['customer']:<12}{spike['month']:<10}{spike['value']:>14}{spike['baseline']:>18}{spike['ratio']:>7}x")


def main() -> None:
    if not Path(BILLING_DB).exists():
        sys.exit(f"Billing database not found at {BILLING_DB}. Run: python data/generate_usage.py")
    names = [schema["function"]["name"] for schema in tool_schemas()]
    print(f"Tools the model would see: {', '.join(names)}")
    if not ENABLE_SPIKE_TOOL:
        print("ENABLE_SPIKE_TOOL is 0, so the spike tool is hidden and the router refuses it:")
    print(f"Spike rule: at least {SPIKE_THRESHOLD}x the median of the previous {SPIKE_BASELINE_MONTHS} months")
    for question, tenant, arguments in CASES:
        show(question, tenant, arguments)
    print("=" * 90)


if __name__ == "__main__":
    main()
