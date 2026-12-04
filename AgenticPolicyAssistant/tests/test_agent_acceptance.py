"""
PyTests for Agent Acceptance Rules & Error Recovery:
- doc_id token format requirement
- Verbatim quoting requirement
- Soft recovery on missing/bad doc_id
- Multi-tool execution (calculator + policy retrieval)
- Critic validation criteria
"""

import re
import sys
from pathlib import Path
import pytest

# Ensure agentic-policy-assistant is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent import create_agent
from graph import evaluate_answer_critic


class TestAgentAcceptanceRules:
    @pytest.fixture
    def agent(self):
        return create_agent(verbose=False)

    def test_doc_id_token_requirement(self, agent):
        query = "What is our remote work limit? Cite and quote."
        output = agent.run(query)
        answer = output["final_answer"]

        # Invariant 1: Must contain [doc_id: <id>]
        match = re.search(r"\[doc_id:\s*([a-zA-Z0-9_\-]+)\]", answer)
        assert match is not None, f"Answer missing [doc_id: ...] token. Answer: {answer}"
        assert match.group(1) == "remote_work_equipment_policy"

    def test_quoting_requirement(self, agent):
        query = "How many annual leave days and can they be carried over? Cite and quote."
        output = agent.run(query)
        answer = output["final_answer"]

        # Invariant 2: Must contain quoted text in double quotes
        quotes = re.findall(r'"([^"\n]{8,})"', answer)
        assert len(quotes) >= 1, f"Answer missing quoted policy text. Answer: {answer}"
        assert "PTO" in quotes[0] or "days" in quotes[0]

    def test_bad_id_soft_recovery(self, agent):
        # Query forces a non-existent policy ID
        query = "Read policy remote_work_v9.9 and answer the limit."
        output = agent.run(query)
        answer = output["final_answer"]

        # Agent must recover: not crash, search for real policy, cite real doc_id
        assert "[doc_id: remote_work_equipment_policy]" in answer
        assert "$1,200" in answer

        # Trajectory must show soft error and recovery search
        actions = [s["action"] for s in output["trajectory"]]
        assert "read_policy" in actions
        assert "policy_search" in actions

    def test_multi_tool_calculation(self, agent):
        query = "Compute 12 * 4 and then tell me meals cap with citation."
        output = agent.run(query)
        answer = output["final_answer"]

        # Check calculation performed and meal cap cited
        assert "48" in answer
        assert "[doc_id: travel_expense_policy]" in answer
        assert "$75" in answer


class TestCriticVerification:
    def test_critic_approves_compliant_answer(self):
        good_answer = (
            'The daily meal limit is $75. Supporting quote: "Daily meal allowance (per diem) is $75 per day '
            'for standard domestic locations and $100 per day for high-cost tier-1 cities." '
            '[doc_id: travel_expense_policy]'
        )
        verdict = evaluate_answer_critic("What is the meal limit?", good_answer)
        assert verdict.valid is True
        assert len(verdict.issues) == 0

    def test_critic_rejects_missing_doc_id(self):
        bad_answer = 'The daily meal limit is $75. Supporting quote: "Daily meal allowance (per diem) is $75 per day."'
        verdict = evaluate_answer_critic("What is the meal limit?", bad_answer)
        assert verdict.valid is False
        assert any("doc_id" in issue.lower() for issue in verdict.issues)

    def test_critic_rejects_missing_quote(self):
        bad_answer = "The daily meal limit is $75 for standard locations. [doc_id: travel_expense_policy]"
        verdict = evaluate_answer_critic("What is the meal limit?", bad_answer)
        assert verdict.valid is False
        assert any("quote" in issue.lower() for issue in verdict.issues)

    def test_critic_rejects_invalid_doc_id(self):
        bad_answer = (
            'The daily meal limit is $75. Supporting quote: "Daily meal allowance is $75." '
            '[doc_id: fake_nonexistent_policy]'
        )
        verdict = evaluate_answer_critic("What is the meal limit?", bad_answer)
        assert verdict.valid is False
        assert any("fake_nonexistent_policy" in issue for issue in verdict.issues)
