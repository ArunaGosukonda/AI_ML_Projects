"""
Unit tests for tools.py:
- policy_search with FAISS retriever
- read_policy with typed PolicyNotFoundError
- calculator with safe division and AST sandboxing
"""

import pytest
import sys
from pathlib import Path

# Ensure agentic-policy-assistant is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models import CalculationError, PolicyNotFoundError
from tools import calculator, policy_search, read_policy, ALL_TOOLS


class TestPolicySearch:
    def test_search_retrieves_relevant_policy(self):
        result = policy_search("meal per diem travel lodging", k=1)
        assert "travel_expense_policy" in result
        assert "$75" in result

    def test_search_remote_work(self):
        result = policy_search("home office desk stipend", k=2)
        assert "remote_work_equipment_policy" in result
        assert "$1,200" in result

    def test_search_k_parameter(self):
        result = policy_search("policy", k=3)
        assert "Found 3 matching policy document(s)" in result

    def test_search_empty_query(self):
        result = policy_search("")
        assert "No search query provided" in result


class TestReadPolicy:
    def test_read_policy_success(self):
        text = read_policy("paid_time_off_leave_policy")
        assert "Paid Time Off (PTO), Holidays, and Leave Policy" in text
        assert "20 days" in text

    def test_read_policy_missing_raises_typed_error(self):
        with pytest.raises(PolicyNotFoundError) as exc_info:
            read_policy("non_existent_policy_999")

        err = exc_info.value
        assert err.doc_id == "non_existent_policy_999"
        assert "non_existent_policy_999" in str(err)

    def test_read_policy_invoke_raises_typed_error(self):
        with pytest.raises(PolicyNotFoundError) as exc_info:
            read_policy.invoke({"doc_id": "invalid_doc"})

        assert exc_info.value.doc_id == "invalid_doc"


class TestCalculator:
    def test_arithmetic_operations(self):
        assert calculator("75 * 5") == "375"
        assert calculator("1200 / 4") == "300"
        assert calculator("10 / 4") == "2.5"
        assert calculator("(1200 - 300) / 3") == "300"
        assert calculator("2 ** 8") == "256"

    def test_safe_division_by_zero(self):
        with pytest.raises(CalculationError) as exc_info:
            calculator("100 / 0")
        assert "Division by zero" in str(exc_info.value)

        with pytest.raises(CalculationError):
            calculator("50 // 0")

        with pytest.raises(CalculationError):
            calculator("10 % 0")

    def test_blocks_arbitrary_code_injection(self):
        unsafe_payloads = [
            "__import__('os').system('ls')",
            "open('data/policies.jsonl').read()",
            "eval('2 + 2')",
            "exec('x = 1')",
            "__builtins__",
        ]
        for payload in unsafe_payloads:
            with pytest.raises(CalculationError):
                calculator(payload)

    def test_empty_or_syntax_error(self):
        with pytest.raises(CalculationError):
            calculator("")

        with pytest.raises(CalculationError):
            calculator("5 + * 3")


class TestToolContracts:
    def test_all_tools_exported(self):
        assert len(ALL_TOOLS) == 3
        names = {t.name for t in ALL_TOOLS}
        assert names == {"policy_search", "read_policy", "calculator"}

    def test_dual_interface_calling(self):
        # Direct call
        res_direct = calculator("50 + 25")
        # LangChain invoke
        res_invoke = calculator.invoke({"expression": "50 + 25"})
        assert res_direct == "75"
        assert res_invoke == "75"
