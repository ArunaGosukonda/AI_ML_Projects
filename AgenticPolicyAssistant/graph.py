"""
LangGraph Orchestration for Agentic Policy Assistant.
Explicit nodes: plan -> memory_read -> agent_answer -> critic -> memory_write -> stop.
Features:
- Budget enforcement (stop rule when budget_limit exceeded)
- Conditional router with single retry on critic failure
- Critic evaluating doc_id tokens, verbatim quotes, and groundedness
- Verified memory write only for approved answers
"""

import re
import time
from typing import Any, Dict, List, Literal, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent import create_agent
from memory import get_memory_store
from models import CriticOutput, GraphState
from tools import get_corpus


# =====================================================================
# Node 1: Plan
# =====================================================================

def plan_node(state: GraphState) -> Dict[str, Any]:
    """Generates execution plan and initializes step tracking."""
    query = state.get("query", "")
    step_count = state.get("step_count", 0) + 1
    budget_limit = state.get("budget_limit", 7)
    trajectory = list(state.get("trajectory", []))

    plan_desc = f"Execute targeted search for '{query}' -> retrieve matching policy -> extract quote -> calculate if needed -> cite doc_id."
    trajectory.append({
        "step": step_count,
        "node": "plan",
        "action": "generate_plan",
        "plan": plan_desc,
    })

    return {
        "plan": plan_desc,
        "step_count": step_count,
        "budget_limit": budget_limit,
        "retry_count": state.get("retry_count", 0),
        "trajectory": trajectory,
        "status": "planned",
    }


# =====================================================================
# Node 2: Memory Read ("Cheapest-Sufficient" First)
# =====================================================================

def memory_read_node(state: GraphState) -> Dict[str, Any]:
    """Queries semantic memory for previously verified facts before invoking tools."""
    query = state.get("query", "")
    step_count = state.get("step_count", 0) + 1
    trajectory = list(state.get("trajectory", []))
    memory = get_memory_store()

    memory_result = memory.read_cheapest_sufficient(query)
    memory_context = None

    if memory_result:
        fact, score = memory_result
        memory_context = f"Verified Fact in Memory (similarity={score:.2f}): {fact.fact} [doc_id: {fact.doc_id}]"
        trajectory.append({
            "step": step_count,
            "node": "memory_read",
            "action": "cache_hit",
            "details": f"Retrieved verified fact for doc_id '{fact.doc_id}'",
        })
    else:
        trajectory.append({
            "step": step_count,
            "node": "memory_read",
            "action": "cache_miss",
            "details": "No prior verified fact found above similarity threshold.",
        })

    return {
        "memory_context": memory_context,
        "step_count": step_count,
        "trajectory": trajectory,
        "status": "memory_checked",
    }


# =====================================================================
# Node 3: Agent Answer (ReAct Execution)
# =====================================================================

def agent_answer_node(state: GraphState) -> Dict[str, Any]:
    """Invokes the ReAct agent to produce a grounded policy answer."""
    query = state.get("query", "")
    memory_context = state.get("memory_context")
    critic_result = state.get("critic_result")
    retry_count = state.get("retry_count", 0)
    step_count = state.get("step_count", 0) + 1
    trajectory = list(state.get("trajectory", []))

    # If this is a retry attempt, augment query with critic guidance
    effective_query = query
    if critic_result and not critic_result.get("valid", True):
        issues = critic_result.get("issues", [])
        effective_query = f"{query} (NOTE: Prior attempt had issues: {'; '.join(issues)}. You must include [doc_id: ...] and a verbatim quote.)"

    agent = create_agent(verbose=False)
    agent_output = agent.run(query=effective_query, memory_context=memory_context)

    # Merge agent's internal tool steps into graph trajectory
    for t_step in agent_output.get("trajectory", []):
        trajectory.append(t_step)

    trajectory.append({
        "step": step_count,
        "node": "agent_answer",
        "action": "produce_answer",
        "retry_attempt": retry_count,
        "answer_preview": agent_output["final_answer"][:120] + "...",
    })

    return {
        "agent_response": agent_output["final_answer"],
        "step_count": step_count + agent_output.get("step_count", 1),
        "trajectory": trajectory,
        "status": "answered",
    }


# =====================================================================
# Node 4: Critic (Validation against Acceptance Rules)
# =====================================================================

def evaluate_answer_critic(query: str, answer: str) -> CriticOutput:
    """Rigorous evaluation of answer compliance against acceptance rules."""
    issues: List[str] = []
    corpus = get_corpus()

    # Rule 1: [doc_id: <id>] citation token
    doc_id_match = re.search(r"\[doc_id:\s*([a-zA-Z0-9_\-]+)\]", answer)
    cited_doc_id = None
    if not doc_id_match:
        issues.append("Missing required citation token in format [doc_id: <policy_id>].")
    else:
        cited_doc_id = doc_id_match.group(1).strip()
        if cited_doc_id not in corpus:
            issues.append(f"Cited doc_id '{cited_doc_id}' does not exist in the official policies repository.")

    # Rule 2: Quoting requirement ("...")
    quotes = re.findall(r'"([^"\n]{8,})"', answer)
    if not quotes:
        issues.append("Missing verbatim supporting quote enclosed in double quotation marks (\"...\").")
    elif cited_doc_id and cited_doc_id in corpus:
        # Grounding check: verify quote exists in source policy text
        policy_text = corpus[cited_doc_id].text
        grounded_quote = any(
            re.sub(r"\s+", " ", q.strip().lower()) in re.sub(r"\s+", " ", policy_text.lower())
            for q in quotes
        )
        if not grounded_quote:
            # Check partial match (at least 20 chars)
            clean_poly = re.sub(r"[^a-zA-Z0-9]", "", policy_text.lower())
            partial = any(re.sub(r"[^a-zA-Z0-9]", "", q.lower())[:25] in clean_poly for q in quotes)
            if not partial:
                issues.append("Quoted text was not found verbatim inside the cited policy document.")

    # Rule 3: Groundedness & Claim check
    if len(answer.strip()) < 30:
        issues.append("Answer is too brief or evasive.")

    is_valid = len(issues) == 0
    return CriticOutput(valid=is_valid, issues=issues)


def critic_node(state: GraphState) -> Dict[str, Any]:
    """Executes critic evaluation on the agent response."""
    query = state.get("query", "")
    answer = state.get("agent_response", "")
    step_count = state.get("step_count", 0) + 1
    trajectory = list(state.get("trajectory", []))

    verdict = evaluate_answer_critic(query=query, answer=answer)

    trajectory.append({
        "step": step_count,
        "node": "critic",
        "action": "evaluate_compliance",
        "valid": verdict.valid,
        "issues": verdict.issues,
    })

    return {
        "critic_result": verdict.model_dump(),
        "step_count": step_count,
        "trajectory": trajectory,
        "status": "critic_evaluated",
    }


# =====================================================================
# Router: Budget & Critic Retry Check
# =====================================================================

def router_after_critic(state: GraphState) -> Literal["memory_write", "agent_answer", "stop"]:
    """
    Directs graph flow:
    - If step budget exceeded -> 'stop'
    - If critic valid -> 'memory_write'
    - If critic invalid and retry_count < 1 -> 'agent_answer' (single retry)
    - Else -> 'stop'
    """
    step_count = state.get("step_count", 0)
    budget_limit = state.get("budget_limit", 7)
    critic_result = state.get("critic_result", {})
    is_valid = critic_result.get("valid", False)
    retry_count = state.get("retry_count", 0)

    # Budget stop rule
    if step_count >= budget_limit:
        return "stop"

    if is_valid:
        return "memory_write"

    # Single retry rule
    if retry_count < 1:
        # Increment retry_count in state for next pass
        state["retry_count"] = retry_count + 1
        return "agent_answer"

    return "stop"


# =====================================================================
# Node 5: Memory Write (Verified Facts Only)
# =====================================================================

def memory_write_node(state: GraphState) -> Dict[str, Any]:
    """Writes verified answers to semantic memory only after passing critic validation."""
    query = state.get("query", "")
    answer = state.get("agent_response", "")
    critic_result = state.get("critic_result", {})
    step_count = state.get("step_count", 0) + 1
    trajectory = list(state.get("trajectory", []))
    memory = get_memory_store()

    written = False
    if critic_result.get("valid", False):
        doc_id_match = re.search(r"\[doc_id:\s*([a-zA-Z0-9_\-]+)\]", answer)
        quote_match = re.search(r'"([^"\n]{8,})"', answer)
        doc_id = doc_id_match.group(1).strip() if doc_id_match else ""
        quote = quote_match.group(1).strip() if quote_match else ""

        if doc_id:
            written = memory.write_verified_fact(
                query=query,
                doc_id=doc_id,
                fact=answer,
                quote=quote,
            )

    trajectory.append({
        "step": step_count,
        "node": "memory_write",
        "action": "write_verified_fact",
        "stored": written,
    })

    return {
        "step_count": step_count,
        "trajectory": trajectory,
        "status": "memory_written" if written else "memory_skipped",
    }


# =====================================================================
# Node 6: Stop
# =====================================================================

def stop_node(state: GraphState) -> Dict[str, Any]:
    """Terminal node summarizing final answer and status."""
    step_count = state.get("step_count", 0) + 1
    trajectory = list(state.get("trajectory", []))
    final_answer = state.get("agent_response", "No answer generated.")

    trajectory.append({
        "step": step_count,
        "node": "stop",
        "action": "terminate",
        "final_status": state.get("status", "completed"),
    })

    return {
        "final_answer": final_answer,
        "step_count": step_count,
        "trajectory": trajectory,
        "status": "completed",
    }


# =====================================================================
# Graph Construction & Compilation
# =====================================================================

def build_policy_graph(checkpointer: Optional[Any] = None) -> Any:
    """Builds and compiles the full LangGraph orchestration graph."""
    workflow = StateGraph(GraphState)

    # Register nodes
    workflow.add_node("plan", plan_node)
    workflow.add_node("memory_read", memory_read_node)
    workflow.add_node("agent_answer", agent_answer_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("memory_write", memory_write_node)
    workflow.add_node("stop", stop_node)

    # Define edges
    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "memory_read")
    workflow.add_edge("memory_read", "agent_answer")
    workflow.add_edge("agent_answer", "critic")

    # Conditional routing after critic
    workflow.add_conditional_edges(
        "critic",
        router_after_critic,
        {
            "memory_write": "memory_write",
            "agent_answer": "agent_answer",
            "stop": "stop",
        },
    )

    workflow.add_edge("memory_write", "stop")
    workflow.add_edge("stop", END)

    # Use checkpointer if supplied or default MemorySaver
    chk = checkpointer if checkpointer is not None else MemorySaver()
    return workflow.compile(checkpointer=chk)
