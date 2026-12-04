"""
PyTests for LangGraph Orchestration:
- Explicit node flow: plan -> memory_read -> agent_answer -> critic -> memory_write -> stop
- Budget enforcement and stop rule
- Memory write invariants (only verified facts with valid doc_ids)
- Memory read cheapest-sufficient lookup
"""

import sys
from pathlib import Path
import pytest

# Ensure agentic-policy-assistant is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from graph import build_policy_graph, router_after_critic
from memory import get_memory_store
from models import GraphState


class TestGraphOrchestration:
    @pytest.fixture
    def compiled_graph(self):
        return build_policy_graph()

    def test_graph_node_execution_sequence(self, compiled_graph):
        state = {
            "query": "What is our remote work limit? Cite and quote.",
            "budget_limit": 10,
            "step_count": 0,
            "retry_count": 0,
            "trajectory": [],
        }
        res = compiled_graph.invoke(state, config={"configurable": {"thread_id": "test-sequence"}})

        assert res["status"] in ("completed", "memory_written")
        trajectory_nodes = [t.get("node") for t in res["trajectory"] if t.get("node")]

        # Verify explicit progression through graph nodes
        assert "plan" in trajectory_nodes
        assert "memory_read" in trajectory_nodes
        assert "agent_answer" in trajectory_nodes
        assert "critic" in trajectory_nodes
        assert "stop" in trajectory_nodes

    def test_budget_stop_rule_enforcement(self, compiled_graph):
        # Set an ultra-tight budget of 2 steps to force budget exhaustion
        state = {
            "query": "What is our remote work limit? Cite and quote.",
            "budget_limit": 2,
            "step_count": 0,
            "retry_count": 0,
            "trajectory": [],
        }
        res = compiled_graph.invoke(state, config={"configurable": {"thread_id": "test-budget"}})

        # Graph must complete without infinite loop
        assert res["step_count"] >= 2
        assert "final_answer" in res

    def test_router_terminates_when_budget_exceeded(self):
        state: GraphState = {
            "step_count": 10,
            "budget_limit": 5,
            "critic_result": {"valid": False, "issues": ["Some issue"]},
            "retry_count": 0,
        }
        next_node = router_after_critic(state)
        assert next_node == "stop"

    def test_router_retries_once_on_critic_failure(self):
        # First failure with retry_count = 0 -> routes to agent_answer
        state: GraphState = {
            "step_count": 2,
            "budget_limit": 10,
            "critic_result": {"valid": False, "issues": ["Missing quote"]},
            "retry_count": 0,
        }
        next_node = router_after_critic(state)
        assert next_node == "agent_answer"

        # Second failure with retry_count = 1 -> routes to stop
        state["retry_count"] = 1
        next_node_second = router_after_critic(state)
        assert next_node_second == "stop"


class TestMemoryInvariants:
    def test_memory_rejects_missing_doc_id(self):
        memory = get_memory_store()
        success = memory.write_verified_fact(
            query="test query",
            doc_id="",
            fact="some fact",
            quote="some quote",
        )
        assert success is False

    def test_memory_rejects_nonexistent_doc_id(self):
        memory = get_memory_store()
        success = memory.write_verified_fact(
            query="test query",
            doc_id="fabricated_policy_id",
            fact="some fact",
            quote="some quote",
        )
        assert success is False

    def test_memory_accepts_valid_doc_id_and_reads_cheapest(self):
        memory = get_memory_store()
        memory.clear()

        written = memory.write_verified_fact(
            query="What is the travel per diem meal allowance?",
            doc_id="travel_expense_policy",
            fact="The daily meal allowance is $75 standard.",
            quote='"Daily meal allowance (per diem) is $75 per day"',
        )
        assert written is True

        # Test cheapest-sufficient read
        retrieved = memory.read_cheapest_sufficient("What is the travel per diem meal allowance?")
        assert retrieved is not None
        fact, score = retrieved
        assert fact.doc_id == "travel_expense_policy"
        assert score > 0.5
