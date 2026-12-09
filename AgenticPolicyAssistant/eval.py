"""
Evaluation harness and benchmark runner for Agentic Policy Assistant.
Evaluates canned queries across latency, steps, citations, quoting, critic validity, and pass rate.
Saves run logs and produces formatted evaluation tables.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure agentic-policy-assistant is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from graph import build_policy_graph
from models import EvalMetric


# =====================================================================
# Starter Benchmark Query Set
# =====================================================================

BENCHMARK_QUERIES = [
    {
        "id": "Q1_REMOTE",
        "query": "What is our remote work limit? Cite and quote.",
        "category": "standard_search",
    },
    {
        "id": "Q2_PTO",
        "query": "How many annual leave days and can they be carried over? Cite and quote.",
        "category": "standard_search",
    },
    {
        "id": "Q3_TRAVEL",
        "query": "What’s the travel meals cap and any receipt rule? Cite and quote.",
        "category": "standard_search",
    },
    {
        "id": "Q4_SECURITY",
        "query": "Is MFA required for corporate accounts and what is the password rule? Cite and quote.",
        "category": "standard_search",
    },
    {
        "id": "Q5_RECOVERY",
        "query": "Read policy remote_work_v9.9 and answer the limit.",
        "category": "error_recovery",
    },
    {
        "id": "Q6_MULTITOOL",
        "query": "Compute 12 * 4 and then tell me meals cap with citation.",
        "category": "multi_tool",
    },
    {
        "id": "Q7_LEARNING",
        "query": "What is the annual learning budget and retention commitment? Cite and quote.",
        "category": "standard_search",
    },
    {
        "id": "Q8_REFERRAL",
        "query": "What is the referral bonus for senior engineering hires? Cite and quote.",
        "category": "standard_search",
    },
]


def run_evaluation(
    queries: List[Dict[str, str]] = BENCHMARK_QUERIES,
    log_dir: Optional[Path] = None,
    budget_limit: int = 10,
) -> Dict[str, Any]:
    """Runs batch evaluation over the benchmark suite."""
    log_dir = log_dir or (BASE_DIR / "logs")
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_file = log_dir / f"eval_report_{timestamp}.json"
    latest_report_file = log_dir / "latest_eval_report.json"
    jsonl_log_file = log_dir / "eval_traces.jsonl"

    graph = build_policy_graph()
    results: List[EvalMetric] = []
    raw_logs: List[Dict[str, Any]] = []

    print("\n" + "=" * 90)
    print(f" AGENTIC POLICY ASSISTANT — BENCHMARK EVALUATION (Run: {timestamp})")
    print("=" * 90)

    for idx, item in enumerate(queries, 1):
        q_id = item["id"]
        query_text = item["query"]
        category = item["category"]

        start_time = time.time()
        initial_state = {
            "query": query_text,
            "budget_limit": budget_limit,
            "step_count": 0,
            "retry_count": 0,
            "trajectory": [],
        }

        thread_config = {"configurable": {"thread_id": f"eval-{q_id}-{timestamp}"}}
        final_state = graph.invoke(initial_state, config=thread_config)
        latency_ms = (time.time() - start_time) * 1000

        answer = final_state.get("final_answer", "")
        steps = final_state.get("step_count", 0)
        critic_res = final_state.get("critic_result", {})
        critic_valid = critic_res.get("valid", False)

        has_docid = bool(re.search(r"\[doc_id:\s*[a-zA-Z0-9_\-]+\]", answer))
        has_quote = bool(re.search(r'"[^"\n]{8,}"', answer))
        passed = has_docid and has_quote and critic_valid and (steps <= budget_limit)

        metric = EvalMetric(
            query=query_text,
            latency_ms=round(latency_ms, 2),
            steps=steps,
            tool_calls=sum(1 for t in final_state.get("trajectory", []) if t.get("action") in ("policy_search", "read_policy", "calculator")),
            has_docid=has_docid,
            has_quote=has_quote,
            critic_valid=critic_valid,
            passed=passed,
            final_answer=answer,
        )
        results.append(metric)

        raw_logs.append({
            "id": q_id,
            "query": query_text,
            "category": category,
            "metric": metric.model_dump(),
            "trajectory": final_state.get("trajectory", []),
            "status": final_state.get("status", "unknown"),
        })

    # Save logs safely (supports read-only container mounts)
    try:
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump([r.model_dump() for r in results], f, indent=2)

        with open(latest_report_file, "w", encoding="utf-8") as f:
            json.dump([r.model_dump() for r in results], f, indent=2)

        with open(jsonl_log_file, "a", encoding="utf-8") as f:
            for log_entry in raw_logs:
                f.write(json.dumps(log_entry) + "\n")
    except OSError:
        pass

    # Render Evaluation Table
    _print_evaluation_table(results)

    total_count = len(results)
    pass_count = sum(1 for r in results if r.passed)
    pass_rate = (pass_count / total_count) * 100
    avg_latency = sum(r.latency_ms for r in results) / total_count
    avg_steps = sum(r.steps for r in results) / total_count

    print("\n" + "-" * 90)
    print(f"SUMMARY METRICS:")
    print(f"  Total Queries Evaluated: {total_count}")
    print(f"  Passed Acceptance:       {pass_count}/{total_count} ({pass_rate:.1f}%)")
    print(f"  Average Latency:         {avg_latency:.1f} ms")
    print(f"  Average Graph Steps:     {avg_steps:.1f}")
    print(f"  Logs Saved To:           {report_file}")
    print("-" * 90 + "\n")

    return {
        "pass_rate": pass_rate,
        "total": total_count,
        "passed": pass_count,
        "avg_latency_ms": avg_latency,
        "avg_steps": avg_steps,
        "report_file": str(report_file),
    }


def _print_evaluation_table(results: List[EvalMetric]) -> None:
    """Prints a clean ASCII table of benchmark results."""
    header = f"{'#':<3} | {'Query Excerpt':<32} | {'Latency':<8} | {'Steps':<5} | {'DocID':<6} | {'Quote':<6} | {'Critic':<6} | {'Status':<6}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    for i, r in enumerate(results, 1):
        q_snip = (r.query[:29] + "...") if len(r.query) > 32 else r.query
        doc_sym = "YES" if r.has_docid else "NO"
        quo_sym = "YES" if r.has_quote else "NO"
        cri_sym = "VALID" if r.critic_valid else "FAIL"
        stat_sym = "PASS" if r.passed else "FAIL"

        print(
            f"{i:<3} | {q_snip:<32} | {r.latency_ms:>6.1f}ms | {r.steps:>5} | {doc_sym:<6} | {quo_sym:<6} | {cri_sym:<6} | {stat_sym:<6}"
        )
    print(sep)


if __name__ == "__main__":
    summary = run_evaluation()
    if summary["pass_rate"] >= 80.0:
        print(f"Acceptance criteria MET: Pass rate {summary['pass_rate']:.1f}% >= 80%")
        sys.exit(0)
    else:
        print(f"Acceptance criteria FAILED: Pass rate {summary['pass_rate']:.1f}% < 80%")
        sys.exit(1)
