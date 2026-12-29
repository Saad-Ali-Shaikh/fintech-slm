"""Live observability store and collectors for model serving and router flows."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from config import (
    ACTIVE_MODEL,
    COMPARE_ORDER,
    CRM_DB,
    CRM_MODEL_DIR,
    MODELS,
    RESULTS_DIR,
    ROOT,
    SERVED_MODEL_NAME,
    VLLM_BASE_URL,
    VLLM_PORT,
    get_model,
)

OBSERVE_DB = ROOT / "data" / "observe.sqlite"
FLOW_BY_TOOL = {
    "query_data": "data",
    "forecast_usage": "forecast",
    "recommend_products": "recommendation",
    "recommend_subscription_plan": "recommendation",
    "list_metrics": "metrics",
    "get_metric": "metrics",
    "transaction_agent": "quote",
    "get_observability": "observability",
    "find_usage_spikes": "spike",
}
SAMPLE_COLUMNS = (
    ("gpu_used_mib", "INTEGER"),
    ("gpu_util", "REAL"),
    ("kv_cache_pct", "REAL"),
    ("requests_running", "REAL"),
    ("requests_waiting", "REAL"),
    ("ram_used_pct", "REAL"),
    ("disk_used_pct", "REAL"),
    ("prompt_tokens", "INTEGER"),
    ("generation_tokens", "INTEGER"),
    ("prompt_tps", "REAL"),
    ("generation_tps", "REAL"),
)

_collector_stop = threading.Event()
_collector_thread: threading.Thread | None = None
_infra_fn: Callable[[], dict[str, Any]] | None = None
_last_tokens: dict[str, Any] = {"at": None, "prompt": None, "generation": None}


def _connect() -> sqlite3.Connection:
    OBSERVE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(OBSERVE_DB)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            kind TEXT NOT NULL,
            session_id TEXT,
            tenant_id TEXT,
            message TEXT,
            reply TEXT,
            latency_ms INTEGER,
            ok INTEGER NOT NULL,
            flow TEXT,
            tools TEXT,
            iterations INTEGER,
            flags TEXT,
            error TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            gpu_used_mib INTEGER,
            gpu_util REAL,
            kv_cache_pct REAL,
            requests_running REAL,
            requests_waiting REAL,
            ram_used_pct REAL
        )
        """
    )
    existing = {row[1] for row in conn.execute("PRAGMA table_info(samples)")}
    for name, decl in SAMPLE_COLUMNS:
        if name not in existing:
            conn.execute(f"ALTER TABLE samples ADD COLUMN {name} {decl}")
    conn.commit()
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clip(text: str | None, limit: int = 180) -> str:
    value = " ".join((text or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 1] + "…"


def classify_flow(operations: list[dict[str, Any]] | None, tools: list[str]) -> str:
    steps = {item.get("step") for item in operations or []}
    if "cancel" in steps:
        return "quote_cancel"
    if "topic_switch" in steps:
        return "topic_switch"
    if "handoff" in steps or "transaction_agent" in tools:
        return "quote"
    for name in tools:
        if name in FLOW_BY_TOOL:
            return FLOW_BY_TOOL[name]
    if not tools:
        return "clarify"
    return "other"


def _flags(operations: list[dict[str, Any]] | None, tools: list[str], results: list[dict[str, Any]]) -> list[str]:
    flags: list[str] = []
    steps = [item.get("step") for item in operations or []]
    for name in ("tenant_retry", "topic_switch", "handoff", "cancel"):
        if name in steps:
            flags.append(name)
    if not tools:
        flags.append("no_tool")
    if any(isinstance(item, dict) and item.get("error") for item in results):
        flags.append("tool_error")
    iterations = sum(1 for item in operations or [] if item.get("step") == "model")
    if iterations >= 3:
        flags.append("multi_turn_tools")
    return flags


def record_event(
    *,
    kind: str,
    session_id: str | None = None,
    tenant_id: str | None = None,
    message: str | None = None,
    reply: str | None = None,
    latency_ms: int | None = None,
    ok: bool = True,
    flow: str | None = None,
    tools: list[str] | None = None,
    iterations: int | None = None,
    flags: list[str] | None = None,
    error: str | None = None,
) -> None:
    conn = _connect()
    try:
        conn.execute(
            """
            INSERT INTO events (
                ts, kind, session_id, tenant_id, message, reply, latency_ms, ok,
                flow, tools, iterations, flags, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now(),
                kind,
                session_id,
                tenant_id,
                _clip(message),
                _clip(reply, 220),
                latency_ms,
                1 if ok else 0,
                flow,
                json.dumps(tools or []),
                iterations,
                json.dumps(flags or []),
                _clip(error, 240) if error else None,
            ),
        )
        conn.execute("DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 2000)")
        conn.commit()
    finally:
        conn.close()


def record_chat_result(
    *,
    kind: str,
    message: str,
    session_id: str,
    tenant_id: str,
    result: dict[str, Any] | None,
    latency_ms: int,
    error: str | None = None,
) -> None:
    operations = (result or {}).get("operations") or []
    tool_calls = (result or {}).get("tool_calls") or []
    tools = [str(item.get("name")) for item in tool_calls if item.get("name")]
    results = [item.get("result") or {} for item in tool_calls]
    iterations = sum(1 for item in operations if item.get("step") == "model")
    record_event(
        kind=kind,
        session_id=session_id,
        tenant_id=tenant_id,
        message=message,
        reply=(result or {}).get("reply"),
        latency_ms=latency_ms,
        ok=error is None,
        flow="error" if error else classify_flow(operations, tools),
        tools=tools,
        iterations=iterations,
        flags=_flags(operations, tools, results),
        error=error,
    )


def record_sample(sample: dict[str, Any]) -> None:
    conn = _connect()
    try:
        conn.execute(
            """
            INSERT INTO samples (
                ts, gpu_used_mib, gpu_util, kv_cache_pct, requests_running, requests_waiting,
                ram_used_pct, disk_used_pct, prompt_tokens, generation_tokens, prompt_tps, generation_tps
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now(),
                sample.get("gpu_used_mib"),
                sample.get("gpu_util"),
                sample.get("kv_cache_pct"),
                sample.get("requests_running"),
                sample.get("requests_waiting"),
                sample.get("ram_used_pct"),
                sample.get("disk_used_pct"),
                sample.get("prompt_tokens"),
                sample.get("generation_tokens"),
                sample.get("prompt_tps"),
                sample.get("generation_tps"),
            ),
        )
        conn.execute("DELETE FROM samples WHERE id NOT IN (SELECT id FROM samples ORDER BY id DESC LIMIT 240)")
        conn.commit()
    finally:
        conn.close()


def _parse_prometheus(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for raw in text.splitlines():
        if not raw or raw.startswith("#"):
            continue
        if " " not in raw:
            continue
        name, value = raw.rsplit(" ", 1)
        key = name.split("{", 1)[0]
        try:
            number = float(value)
        except ValueError:
            continue
        if key.endswith("_bucket"):
            continue
        values[key] = values.get(key, 0.0) + number if key.endswith("_total") or key.endswith("_sum") or key.endswith("_count") else number
        if key in {
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:kv_cache_usage_perc",
        }:
            values[key] = number
    return values


def host_snapshot() -> dict[str, Any]:
    gpu = None
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
        ).strip()
        name, total, used, free, util = [part.strip() for part in out.split(",")]
        total_mib = int(float(total))
        used_mib = int(float(used))
        gpu = {
            "name": name,
            "memory_total_mib": total_mib,
            "memory_used_mib": used_mib,
            "memory_free_mib": int(float(free)),
            "memory_used_pct": round(100 * used_mib / total_mib, 1) if total_mib else 0,
            "utilization": float(util),
        }
    except Exception:
        gpu = None
    memory: dict[str, Any] = {}
    try:
        values: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, rest = line.split(":", 1)
            values[key] = int(rest.strip().split()[0]) * 1024
        total = values.get("MemTotal")
        available = values.get("MemAvailable")
        used = (total or 0) - (available or 0) if total else None
        memory = {
            "total_bytes": total,
            "available_bytes": available,
            "used_bytes": used,
            "used_pct": round(100 * used / total, 1) if total and used is not None else None,
        }
    except Exception:
        memory = {}
    disk: dict[str, Any] = {}
    try:
        import os

        stats = os.statvfs(str(ROOT))
        total = stats.f_frsize * stats.f_blocks
        free = stats.f_frsize * stats.f_bavail
        used = total - free
        disk = {
            "total_bytes": total,
            "free_bytes": free,
            "used_bytes": used,
            "used_pct": round(100 * used / total, 1) if total else 0,
        }
    except Exception:
        disk = {}
    return {"gpu": gpu, "memory": memory, "disk": disk}


def scrape_vllm() -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = httpx.get(f"http://127.0.0.1:{VLLM_PORT}/metrics", timeout=2.0)
        response.raise_for_status()
        metrics = _parse_prometheus(response.text)
        hits = metrics.get("vllm:prefix_cache_hits_total", 0.0)
        queries = metrics.get("vllm:prefix_cache_queries_total", 0.0)
        ttft_count = metrics.get("vllm:time_to_first_token_seconds_count", 0.0)
        ttft_sum = metrics.get("vllm:time_to_first_token_seconds_sum", 0.0)
        e2e_count = metrics.get("vllm:e2e_request_latency_seconds_count", 0.0)
        e2e_sum = metrics.get("vllm:e2e_request_latency_seconds_sum", 0.0)
        return {
            "ready": True,
            "scrape_ms": round((time.perf_counter() - started) * 1000),
            "requests_running": metrics.get("vllm:num_requests_running", 0.0),
            "requests_waiting": metrics.get("vllm:num_requests_waiting", 0.0),
            "kv_cache_pct": round(100 * metrics.get("vllm:kv_cache_usage_perc", 0.0), 1),
            "prompt_tokens": int(metrics.get("vllm:prompt_tokens_total", 0.0)),
            "generation_tokens": int(metrics.get("vllm:generation_tokens_total", 0.0)),
            "request_success": int(metrics.get("vllm:request_success_total", 0.0)),
            "preemptions": int(metrics.get("vllm:num_preemptions_total", 0.0)),
            "prefix_hit_pct": round(100 * hits / queries, 1) if queries else 0.0,
            "avg_ttft_ms": round(1000 * ttft_sum / ttft_count) if ttft_count else None,
            "avg_e2e_ms": round(1000 * e2e_sum / e2e_count) if e2e_count else None,
            "parser_calls": int(metrics.get("vllm:tool_call_parser_invocations_total", 0.0)),
        }
    except Exception as exc:
        return {"ready": False, "error": str(exc)}


def _token_rates(vllm: dict[str, Any]) -> tuple[float | None, float | None]:
    now = time.time()
    prompt = vllm.get("prompt_tokens")
    generation = vllm.get("generation_tokens")
    prev_at = _last_tokens.get("at")
    prompt_tps = None
    generation_tps = None
    if prev_at and prompt is not None and generation is not None:
        elapsed = max(0.001, now - float(prev_at))
        if _last_tokens.get("prompt") is not None:
            prompt_tps = round(max(0.0, (prompt - _last_tokens["prompt"]) / elapsed), 1)
        if _last_tokens.get("generation") is not None:
            generation_tps = round(max(0.0, (generation - _last_tokens["generation"]) / elapsed), 1)
    _last_tokens["at"] = now
    _last_tokens["prompt"] = prompt
    _last_tokens["generation"] = generation
    return prompt_tps, generation_tps


def collect_once(infra: dict[str, Any] | None = None) -> dict[str, Any]:
    vllm = scrape_vllm()
    prompt_tps, generation_tps = _token_rates(vllm) if vllm.get("ready") else (None, None)
    gpu = (infra or {}).get("gpu") or {}
    memory = (infra or {}).get("memory") or {}
    disk = (infra or {}).get("disk") or {}
    sample = {
        "gpu_used_mib": gpu.get("memory_used_mib"),
        "gpu_util": gpu.get("utilization"),
        "kv_cache_pct": vllm.get("kv_cache_pct"),
        "requests_running": vllm.get("requests_running"),
        "requests_waiting": vllm.get("requests_waiting"),
        "ram_used_pct": memory.get("used_pct"),
        "disk_used_pct": disk.get("used_pct"),
        "prompt_tokens": vllm.get("prompt_tokens"),
        "generation_tokens": vllm.get("generation_tokens"),
        "prompt_tps": prompt_tps,
        "generation_tps": generation_tps,
    }
    record_sample(sample)
    return sample | {"vllm": vllm, "ts": _now()}


def _collector_loop() -> None:
    while not _collector_stop.is_set():
        try:
            infra = _infra_fn() if _infra_fn else {}
            collect_once(infra)
        except Exception:
            pass
        _collector_stop.wait(2.0)


def start_collector(infra_fn: Callable[[], dict[str, Any]] | None = None) -> None:
    global _collector_thread, _infra_fn
    _infra_fn = infra_fn
    if _collector_thread and _collector_thread.is_alive():
        return
    _collector_stop.clear()
    _collector_thread = threading.Thread(target=_collector_loop, name="observe-collector", daemon=True)
    _collector_thread.start()


def stop_collector() -> None:
    _collector_stop.set()
    if _collector_thread:
        _collector_thread.join(timeout=3)


def _percentile(values: list[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def _eval_summaries() -> list[dict[str, Any]]:
    rows = []
    for name in COMPARE_ORDER:
        path = RESULTS_DIR / f"{name}.json"
        entry = MODELS[name]
        summary = {
            "name": name,
            "display_name": entry["display_name"],
            "active": name == ACTIVE_MODEL,
            "available": path.exists(),
        }
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                runs = payload.get("runs") or []
                passed = sum(1 for item in runs if item.get("passed"))
                latencies = [int(item.get("latency_ms") or 0) for item in runs if item.get("latency_ms") is not None]
                groups: dict[str, list[bool]] = {}
                for item in runs:
                    groups.setdefault(item.get("group") or "other", []).append(bool(item.get("passed")))
                summary.update(
                    {
                        "runs": len(runs),
                        "passed": passed,
                        "pass_rate": round(100 * passed / len(runs), 1) if runs else None,
                        "median_latency_ms": _percentile(latencies, 50),
                        "p95_latency_ms": _percentile(latencies, 95),
                        "groups": {
                            group: {
                                "passed": sum(1 for ok in flags if ok),
                                "total": len(flags),
                                "pass_rate": round(100 * sum(1 for ok in flags if ok) / len(flags), 1) if flags else None,
                            }
                            for group, flags in groups.items()
                        },
                    }
                )
            except Exception as exc:
                summary["error"] = str(exc)
        rows.append(summary)
    return rows


def _flow_latency(events: list[dict[str, Any]]) -> dict[str, dict[str, int | None]]:
    grouped: dict[str, list[int]] = {}
    for item in events:
        if item.get("latency_ms") is None:
            continue
        grouped.setdefault(item.get("flow") or "other", []).append(int(item["latency_ms"]))
    return {
        flow: {"count": len(values), "p50_ms": _percentile(values, 50), "p95_ms": _percentile(values, 95)}
        for flow, values in grouped.items()
    }


def snapshot(infra: dict[str, Any] | None = None) -> dict[str, Any]:
    conn = _connect()
    try:
        events = [dict(row) for row in conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT 80")]
        samples = [dict(row) for row in conn.execute("SELECT * FROM samples ORDER BY id DESC LIMIT 60")]
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN ok = 1 THEN 1 ELSE 0 END) AS ok,
                SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END) AS errors
            FROM events
            """
        ).fetchone()
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(timespec="seconds")
        recent = conn.execute(
            "SELECT COUNT(*) AS total FROM events WHERE ts >= ?",
            (cutoff,),
        ).fetchone()
    finally:
        conn.close()

    for event in events:
        event["tools"] = json.loads(event.get("tools") or "[]")
        event["flags"] = json.loads(event.get("flags") or "[]")
        event["ok"] = bool(event.get("ok"))

    latencies = [int(item["latency_ms"]) for item in events if item.get("latency_ms") is not None]
    flows = Counter(item.get("flow") or "other" for item in events)
    tools = Counter(name for item in events for name in item.get("tools") or [])
    flags = Counter(flag for item in events for flag in item.get("flags") or [])
    vllm = scrape_vllm()
    model = get_model()
    gpu = (infra or {}).get("gpu") or {}
    memory = (infra or {}).get("memory") or {}
    disk = (infra or {}).get("disk") or {}
    if not samples:
        collect_once(infra)
        conn = _connect()
        try:
            samples = [dict(row) for row in conn.execute("SELECT * FROM samples ORDER BY id DESC LIMIT 60")]
        finally:
            conn.close()

    alerts = []
    if not vllm.get("ready"):
        alerts.append({"level": "bad", "text": "vLLM metrics are unreachable. The model server may be down."})
    if (vllm.get("requests_waiting") or 0) > 0:
        alerts.append({"level": "warn", "text": f"{int(vllm['requests_waiting'])} model requests are waiting."})
    if (vllm.get("kv_cache_pct") or 0) >= 85:
        alerts.append({"level": "warn", "text": f"KV cache is at {vllm['kv_cache_pct']}%."})
    if (gpu.get("memory_used_pct") or 0) >= 92:
        alerts.append({"level": "warn", "text": f"GPU memory is at {gpu['memory_used_pct']}%."})
    if (memory.get("used_pct") or 0) >= 90:
        alerts.append({"level": "warn", "text": f"Host RAM is at {memory['used_pct']}%."})
    if (disk.get("used_pct") or 0) >= 90:
        alerts.append({"level": "warn", "text": f"Disk is at {disk['used_pct']}%."})
    if latencies and (_percentile(latencies, 95) or 0) >= 8000:
        alerts.append({"level": "warn", "text": f"p95 router latency is {_percentile(latencies, 95)} ms."})
    stores = {
        "crm_db": CRM_DB.exists(),
        "forecast_model": (CRM_MODEL_DIR / "forecast.joblib").exists(),
        "product_recommender": (CRM_MODEL_DIR / "product_recommender.joblib").exists(),
        "plan_recommender": (CRM_MODEL_DIR / "plan_recommender.joblib").exists(),
    }
    missing = [name for name, ready in stores.items() if not ready]
    if missing:
        alerts.append({"level": "bad", "text": "Missing stores: " + ", ".join(missing) + "."})
    recent_errors = [item for item in events[:20] if not item.get("ok")]
    if recent_errors:
        alerts.append({"level": "bad", "text": f"{len(recent_errors)} of the last 20 turns failed."})
    if not alerts:
        alerts.append({"level": "ok", "text": "Model server, router, and recent turns look healthy."})

    total = int(totals["total"] or 0)
    ok = int(totals["ok"] or 0)
    latest = samples[0] if samples else {}
    return {
        "generated_at": _now(),
        "model": {
            "registry_name": ACTIVE_MODEL,
            "display_name": model["display_name"],
            "served_name": SERVED_MODEL_NAME,
            "max_model_len": model.get("max_model_len"),
            "quantization": model.get("quantization") or "none",
            "api": VLLM_BASE_URL,
        },
        "vllm": vllm,
        "infra": infra or {},
        "totals": {
            "events": total,
            "ok": ok,
            "errors": int(totals["errors"] or 0),
            "success_pct": round(100 * ok / total, 1) if total else None,
            "p50_latency_ms": _percentile(latencies, 50),
            "p95_latency_ms": _percentile(latencies, 95),
            "turns_5m": int(recent["total"] or 0),
        },
        "rates": {
            "prompt_tps": latest.get("prompt_tps"),
            "generation_tps": latest.get("generation_tps"),
        },
        "flows": dict(flows),
        "flow_latency": _flow_latency(events),
        "tools": dict(tools),
        "flags": dict(flags),
        "last_event": events[0] if events else None,
        "events": events,
        "samples": list(reversed(samples[-60:])),
        "evals": _eval_summaries(),
        "stores": stores,
        "alerts": alerts,
    }


OBSERVE_TOPICS = ("serving", "queues", "gpu", "host", "flows", "recent", "evals", "all")


def observability_tool(topic: str = "all") -> dict[str, Any]:
    chosen = (topic or "all").strip().lower()
    if chosen not in OBSERVE_TOPICS:
        return {
            "error": f"Unknown topic {topic}.",
            "topics": list(OBSERVE_TOPICS),
        }
    data = snapshot(host_snapshot())
    vllm = data.get("vllm") or {}
    infra = data.get("infra") or {}
    gpu = infra.get("gpu") or {}
    memory = infra.get("memory") or {}
    disk = infra.get("disk") or {}
    totals = data.get("totals") or {}
    payload: dict[str, Any] = {
        "topic": chosen,
        "generated_at": data.get("generated_at"),
        "model": data.get("model"),
        "alerts": [item.get("text") for item in data.get("alerts") or []],
    }
    serving = {
        "ready": bool(vllm.get("ready")),
        "avg_ttft_ms": vllm.get("avg_ttft_ms"),
        "avg_e2e_ms": vllm.get("avg_e2e_ms"),
        "prefix_hit_pct": vllm.get("prefix_hit_pct"),
        "prompt_tokens": vllm.get("prompt_tokens"),
        "generation_tokens": vllm.get("generation_tokens"),
        "request_success": vllm.get("request_success"),
        "parser_calls": vllm.get("parser_calls"),
        "preemptions": vllm.get("preemptions"),
        "prompt_tps": (data.get("rates") or {}).get("prompt_tps"),
        "generation_tps": (data.get("rates") or {}).get("generation_tps"),
    }
    queues = {
        "requests_running": vllm.get("requests_running"),
        "requests_waiting": vllm.get("requests_waiting"),
        "kv_cache_pct": vllm.get("kv_cache_pct"),
    }
    gpu_view = {
        "name": gpu.get("name"),
        "memory_used_mib": gpu.get("memory_used_mib"),
        "memory_total_mib": gpu.get("memory_total_mib"),
        "gpu_memory_used_pct": gpu.get("memory_used_pct"),
        "gpu_compute_utilization_pct": gpu.get("utilization"),
    }
    host_view = {
        "ram_used_pct": memory.get("used_pct"),
        "disk_used_pct": disk.get("used_pct"),
        "stores": data.get("stores"),
    }
    flows_view = {
        "turns": totals.get("events"),
        "success_pct": totals.get("success_pct"),
        "p50_latency_ms": totals.get("p50_latency_ms"),
        "p95_latency_ms": totals.get("p95_latency_ms"),
        "turns_5m": totals.get("turns_5m"),
        "flows": data.get("flows"),
        "tools": data.get("tools"),
        "flags": data.get("flags"),
        "flow_latency": data.get("flow_latency"),
    }
    recent = [
        {
            "ts": item.get("ts"),
            "flow": item.get("flow"),
            "ok": item.get("ok"),
            "latency_ms": item.get("latency_ms"),
            "tools": item.get("tools"),
            "message": item.get("message"),
        }
        for item in (data.get("events") or [])[:5]
    ]
    evals = [
        {
            "display_name": item.get("display_name"),
            "active": item.get("active"),
            "pass_rate": item.get("pass_rate"),
            "passed": item.get("passed"),
            "runs": item.get("runs"),
            "median_latency_ms": item.get("median_latency_ms"),
        }
        for item in data.get("evals") or []
    ]
    sections = {
        "serving": serving,
        "queues": queues,
        "gpu": gpu_view,
        "host": host_view,
        "flows": flows_view,
        "recent": recent,
        "evals": evals,
    }
    if chosen == "all":
        payload.update(
            {
                "serving": serving,
                "queues": queues,
                "gpu": gpu_view,
                "host": host_view,
                "flows": {
                    "turns": totals.get("events"),
                    "success_pct": totals.get("success_pct"),
                    "p50_latency_ms": totals.get("p50_latency_ms"),
                    "p95_latency_ms": totals.get("p95_latency_ms"),
                    "turns_5m": totals.get("turns_5m"),
                    "by_flow": data.get("flows"),
                },
            }
        )
    else:
        payload[chosen] = sections[chosen]
    return payload
