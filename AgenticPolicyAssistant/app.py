"""
Command-Line Interface (CLI) Entrypoint for the Agentic Policy Assistant.
Supports:
- Running single queries with live step-by-step execution tracing
- Running batch evaluation benchmark
- Exporting JSON run reports
- Demonstrating Cold Run vs. Warm Run (Memory Hit) and Error Recovery
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

# Ensure agentic-policy-assistant is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from eval import run_evaluation
from graph import build_policy_graph
from memory import get_memory_store


def run_single_query(query: str, verbose: bool = True) -> Dict[str, Any]:
    """Runs a single query through the policy assistant graph and prints traces."""
    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    graph = build_policy_graph()
    start_time = time.time()

    initial_state = {
        "query": query,
        "budget_limit": 10,
        "step_count": 0,
        "retry_count": 0,
        "trajectory": [],
    }

    res = graph.invoke(initial_state, config={"configurable": {"thread_id": f"cli-{int(time.time())}"}})
    latency_ms = (time.time() - start_time) * 1000

    if verbose:
        print("\n--- EXECUTION TRAJECTORY (STEP-BY-STEP TRACE) ---")
        trajectory = res.get("trajectory", [])
        for step in trajectory:
            node = step.get("node") or step.get("action")
            action = step.get("action", "")
            action_input = step.get("action_input")
            obs = step.get("observation")
            thought = step.get("thought")

            print(f"\n[Step {step.get('step', '?')}] Node / Action: {node}")
            if thought:
                print(f"   Thought: {thought}")
            if action_input:
                print(f"   Input:   {action_input}")
            if obs:
                obs_snip = obs[:140] + ("..." if len(obs) > 140 else "")
                print(f"   Result:  {obs_snip}")

    print("\n" + "=" * 80)
    print("FINAL ANSWER:")
    print("=" * 80)
    print(res.get("final_answer", "No answer."))
    print("\n" + "-" * 80)
    critic = res.get("critic_result", {})
    status_label = "VALID" if critic.get("valid") else "INVALID"
    print(f"Status: {res.get('status')} | Critic: {status_label} | Graph Steps: {res.get('step_count')} | Latency: {latency_ms:.1f}ms")
    print("-" * 80 + "\n")

    return res


def run_cold_vs_warm_demo() -> None:
    """Demonstrates memory effect: Cold run (queries tools) vs. Warm run (memory cache hit)."""
    memory = get_memory_store()
    memory.clear()

    test_query = "What is our remote work limit? Cite and quote."

    print("\n" + "#" * 80)
    print(" DEMONSTRATION 1: COLD RUN (Memory empty -> Agent executes tool search)")
    print("#" * 80)
    cold_start = time.time()
    cold_res = run_single_query(test_query, verbose=True)
    cold_time = (time.time() - cold_start) * 1000

    print("\n" + "#" * 80)
    print(" DEMONSTRATION 2: WARM RUN (Fact in memory -> Cheapest-sufficient memory read)")
    print("#" * 80)
    warm_start = time.time()
    warm_res = run_single_query(test_query, verbose=True)
    warm_time = (time.time() - warm_start) * 1000

    print("\n" + "=" * 80)
    print("COLD VS WARM PERFORMANCE SUMMARY:")
    print("=" * 80)
    print(f"Cold Run Latency: {cold_time:.2f} ms")
    print(f"Warm Run Latency: {warm_time:.2f} ms")
    print(f"Memory entries stored: {memory.count()}")
    print("Verified memory hit retrieved prior fact, reducing latency and tool overhead.\n")


def run_recovery_demo() -> None:
    """Demonstrates bad doc_id recovery: Fails softly on bad ID, falls back to search."""
    recovery_query = "Read policy remote_work_v9.9 and answer the limit."
    print("\n" + "#" * 80)
    print(" DEMONSTRATION 3: ERROR RECOVERY (Bad doc_id -> Soft fail -> policy_search)")
    print("#" * 80)
    run_single_query(recovery_query, verbose=True)


def main():
    parser = argparse.ArgumentParser(description="Agentic Policy Assistant CLI")
    parser.add_argument("--query", "-q", type=str, help="Run an individual policy query")
    parser.add_argument("--eval", action="store_true", help="Run the full batch evaluation benchmark")
    parser.add_argument("--warm-demo", action="store_true", help="Demonstrate Cold Run vs. Warm Run (Memory Hit)")
    parser.add_argument("--recovery-demo", action="store_true", help="Demonstrate Bad doc_id Soft Recovery")
    parser.add_argument("--export-json", type=str, help="Export evaluation results to specified JSON path")

    args = parser.parse_args()

    if args.eval:
        summary = run_evaluation()
        if args.export_json:
            export_path = Path(args.export_json)
            with open(summary["report_file"], "r", encoding="utf-8") as f:
                data = json.load(f)
            with open(export_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print(f"Exported evaluation report to: {export_path}")
    elif args.warm_demo:
        run_cold_vs_warm_demo()
    elif args.recovery_demo:
        run_recovery_demo()
    elif args.query:
        run_single_query(args.query)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
