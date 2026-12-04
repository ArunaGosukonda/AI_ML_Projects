"""
Pydantic schemas, typed errors, and contracts for Agentic Policy Assistant.
"""

from typing import Optional, List, Dict, Any, TypedDict
from pydantic import BaseModel, Field


# =====================================================================
# Typed Exceptions
# =====================================================================

class PolicyAssistantError(Exception):
    """Base exception for all agentic policy assistant errors."""
    pass


class PolicyNotFoundError(PolicyAssistantError):
    """Raised when a requested policy doc_id does not exist in the corpus."""

    def __init__(self, doc_id: str, message: Optional[str] = None):
        self.doc_id = doc_id
        if not message:
            message = f"Policy document with ID '{doc_id}' was not found in the policies repository."
        super().__init__(message)


class CalculationError(PolicyAssistantError):
    """Raised when calculation fails due to syntax or division by zero."""

    def __init__(self, expression: str, reason: str):
        self.expression = expression
        self.reason = reason
        super().__init__(f"Calculation failed for '{expression}': {reason}")


class ToolExecutionError(PolicyAssistantError):
    """Raised when a tool encounters an unrecoverable runtime failure."""
    pass


# =====================================================================
# Domain & Memory Models
# =====================================================================

class PolicyDocument(BaseModel):
    """Schema representing an individual corporate policy document."""
    doc_id: str = Field(description="Unique policy identifier")
    text: str = Field(description="Full text content of the policy")
    date: str = Field(description="Effective or last updated date in YYYY-MM-DD format")


class VerifiedFact(BaseModel):
    """Represents a validated factual assertion stored in semantic memory."""
    query: str = Field(description="Original user query that prompted the fact")
    doc_id: str = Field(description="Verified policy doc_id citation")
    fact: str = Field(description="Core answer or claim")
    quote: str = Field(description="Direct verbatim quote from policy text")
    timestamp: str = Field(description="ISO timestamp when verified")


# =====================================================================
# Tool Input Contracts
# =====================================================================

class PolicySearchInput(BaseModel):
    """Input contract for policy_search tool."""
    query: str = Field(
        description="Search keywords or question about company policies"
    )
    k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of matching policy documents to retrieve"
    )


class ReadPolicyInput(BaseModel):
    """Input contract for read_policy tool."""
    doc_id: str = Field(
        description="Unique identifier of the policy to retrieve (e.g., 'travel_expense_policy')"
    )


class CalculatorInput(BaseModel):
    """Input contract for calculator tool."""
    expression: str = Field(
        description="Mathematical expression to evaluate safely (e.g. '75 * 5' or '(1200 - 300) / 3')"
    )


# =====================================================================
# Tool Output Contracts
# =====================================================================

class PolicySearchResultItem(BaseModel):
    """Individual item returned in policy search."""
    doc_id: str
    date: str
    snippet: str
    score: Optional[float] = None


class PolicySearchOutput(BaseModel):
    """Structured output for policy search results."""
    query: str
    results: List[PolicySearchResultItem]


class CalculatorOutput(BaseModel):
    """Structured output for calculator evaluation."""
    expression: str
    result: float


# =====================================================================
# Critic & Eval Models
# =====================================================================

class CriticOutput(BaseModel):
    """Structured evaluation returned by the critic."""
    valid: bool = Field(description="True if the response passes all acceptance rules")
    issues: List[str] = Field(default_factory=list, description="List of rule violations or quality issues")


class EvalMetric(BaseModel):
    """Evaluation record for a single benchmark query."""
    query: str
    latency_ms: float
    steps: int
    tool_calls: int
    has_docid: bool
    has_quote: bool
    critic_valid: bool
    passed: bool
    final_answer: str


# =====================================================================
# LangGraph State Schema
# =====================================================================

class GraphState(TypedDict, total=False):
    """Complete execution state flowing through LangGraph nodes."""
    query: str
    plan: Optional[str]
    memory_context: Optional[str]
    agent_response: Optional[str]
    critic_result: Optional[Dict[str, Any]]
    retry_count: int
    step_count: int
    budget_limit: int
    trajectory: List[Dict[str, Any]]
    final_answer: Optional[str]
    status: str
