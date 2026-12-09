"""
FastAPI Serverless Backend for Vercel Deployment (@vercel/python).
Exposes REST endpoints for the LangGraph ReAct Policy Assistant, live reliability demos,
policy corpus & FAISS verified semantic memory explorer, and benchmark evaluation suite.
"""

import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval import BENCHMARK_QUERIES
from graph import build_policy_graph
from memory import get_memory_store
from models import CalculationError
from tools import calculator, get_corpus, policy_search

app = FastAPI(
    title="Agentic Policy Assistant API",
    description="Stateful ReAct + LangGraph + FAISS Semantic Memory API for Vercel",
    version="1.0.0",
)

_GRAPH_INSTANCE = None


def _get_graph():
    global _GRAPH_INSTANCE
    if _GRAPH_INSTANCE is None:
        _GRAPH_INSTANCE = build_policy_graph()
    return _GRAPH_INSTANCE


def _invoke_policy_graph(query: str, budget_limit: int = 10) -> Dict[str, Any]:
    graph = _get_graph()
    memory = get_memory_store()
    t0 = time.time()
    initial_state = {
        "query": query,
        "budget_limit": budget_limit,
        "step_count": 0,
        "retry_count": 0,
        "trajectory": [],
    }
    res = graph.invoke(
        initial_state,
        config={"configurable": {"thread_id": f"vercel-{int(time.time() * 1000)}"}},
    )
    latency_ms = round((time.time() - t0) * 1000, 2)
    traj = res.get("trajectory", [])
    critic = res.get("critic_result", {})
    mem_hit = any(step.get("action") == "cache_hit" for step in traj)

    formatted_steps = []
    for idx, step in enumerate(traj, 1):
        detail = (
            step.get("details")
            or step.get("observation")
            or step.get("plan")
            or (", ".join(step.get("issues", [])) if step.get("issues") else "")
            or ("Compliance passed" if step.get("valid") is True else "")
        )
        formatted_steps.append(
            {
                "index": idx,
                "node": step.get("node") or step.get("action", ""),
                "action": step.get("action", ""),
                "input": step.get("action_input"),
                "detail": str(detail)[:220],
            }
        )

    return {
        "query": query,
        "final_answer": res.get("final_answer", "No answer generated."),
        "status": res.get("status", "completed"),
        "critic_valid": bool(critic.get("valid", False)),
        "critic_issues": critic.get("issues", []),
        "memory_status": "CACHE HIT" if mem_hit else "CACHE MISS",
        "steps": res.get("step_count", 0),
        "budget_limit": budget_limit,
        "latency_ms": latency_ms,
        "trajectory": formatted_steps,
        "memory_count": memory.count(),
    }


# =====================================================================
# Request Schemas
# =====================================================================

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    budget_limit: int = Field(default=10, ge=2, le=20)


class DemoQueryRequest(BaseModel):
    query: Optional[str] = None
    budget_limit: int = Field(default=10, ge=2, le=20)


class CalculatorRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=200)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    k: int = Field(default=2, ge=1, le=8)


class BenchmarkRequest(BaseModel):
    budget_limit: int = Field(default=10, ge=2, le=20)


# =====================================================================
# API Router
# =====================================================================

router = APIRouter()


@router.get("/health")
def health_check() -> Dict[str, Any]:
    corpus = get_corpus()
    memory = get_memory_store()
    return {
        "status": "ok",
        "policies_count": len(corpus),
        "memory_count": memory.count(),
    }


@router.post("/chat")
def chat_endpoint(payload: ChatRequest) -> Dict[str, Any]:
    q = payload.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query must not be empty.")
    return _invoke_policy_graph(q, budget_limit=payload.budget_limit)


@router.post("/demos/cold-warm")
def cold_vs_warm_endpoint(payload: DemoQueryRequest) -> Dict[str, Any]:
    memory = get_memory_store()
    memory.clear()
    q = (payload.query or "What is our remote work limit? Cite and quote.").strip()
    cold = _invoke_policy_graph(q, budget_limit=payload.budget_limit)
    warm = _invoke_policy_graph(q, budget_limit=payload.budget_limit)
    return {
        "query": q,
        "cold": cold,
        "warm": warm,
        "memory_count": memory.count(),
    }


@router.post("/demos/recovery")
def recovery_demo_endpoint(payload: DemoQueryRequest) -> Dict[str, Any]:
    q = (payload.query or "Read policy remote_work_v9.9 and answer the limit.").strip()
    return _invoke_policy_graph(q, budget_limit=payload.budget_limit)


@router.post("/demos/calculator")
def calculator_demo_endpoint(payload: CalculatorRequest) -> Dict[str, Any]:
    expr = payload.expression.strip()
    try:
        out = calculator(expr)
        return {"ok": True, "expression": expr, "result": out, "error": None}
    except CalculationError as err:
        return {
            "ok": False,
            "expression": expr,
            "result": None,
            "error": str(err),
        }


@router.get("/policies")
def list_policies() -> Dict[str, Any]:
    corpus = get_corpus()
    memory = get_memory_store()
    return {
        "policies": [doc.model_dump() for doc in corpus.values()],
        "memory_facts": [f.model_dump() for f in memory.facts],
        "memory_count": memory.count(),
    }


@router.post("/policies/search")
def search_policies_endpoint(payload: SearchRequest) -> Dict[str, Any]:
    text = policy_search(payload.query.strip(), k=payload.k)
    return {"query": payload.query, "k": payload.k, "result_text": text}


@router.post("/memory/clear")
def clear_memory_endpoint() -> Dict[str, Any]:
    memory = get_memory_store()
    memory.clear()
    return {"ok": True, "memory_count": memory.count()}


@router.get("/benchmark/latest")
def get_latest_benchmark() -> Dict[str, Any]:
    latest_path = PROJECT_ROOT / "logs" / "latest_eval_report.json"
    if latest_path.exists():
        with open(latest_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        total = len(rows) or 1
        passed = sum(1 for r in rows if r.get("passed"))
        avg_lat = round(sum(r.get("latency_ms", 0.0) for r in rows) / total, 2)
        avg_steps = round(sum(r.get("steps", 0) for r in rows) / total, 1)
        return {
            "results": rows,
            "summary": {
                "total": len(rows),
                "passed": passed,
                "pass_rate": round((passed / total) * 100, 1),
                "avg_latency_ms": avg_lat,
                "avg_steps": avg_steps,
            },
        }
    return {"results": [], "summary": {"total": 0, "passed": 0, "pass_rate": 0.0, "avg_latency_ms": 0.0, "avg_steps": 0.0}}


@router.post("/benchmark/run")
def run_live_benchmark(payload: BenchmarkRequest) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for item in BENCHMARK_QUERIES:
        out = _invoke_policy_graph(item["query"], budget_limit=payload.budget_limit)
        ans = out["final_answer"]
        has_docid = bool(re.search(r"\[doc_id:\s*[a-zA-Z0-9_\-]+\]", ans))
        has_quote = bool(re.search(r'"[^"\n]{8,}"', ans))
        passed = has_docid and has_quote and out["critic_valid"] and (out["steps"] <= payload.budget_limit)
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "query": item["query"],
                "latency_ms": out["latency_ms"],
                "steps": out["steps"],
                "has_docid": has_docid,
                "has_quote": has_quote,
                "critic_valid": out["critic_valid"],
                "passed": passed,
            }
        )
    total = len(rows) or 1
    passed_cnt = sum(1 for r in rows if r["passed"])
    return {
        "results": rows,
        "summary": {
            "total": len(rows),
            "passed": passed_cnt,
            "pass_rate": round((passed_cnt / total) * 100, 1),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / total, 2),
            "avg_steps": round(sum(r["steps"] for r in rows) / total, 1),
        },
    }


app.include_router(router, prefix="/api")
app.include_router(router)

# Mount static public/ directory for local `uvicorn api.index:app` dev execution
# (On Vercel, files in public/ are served automatically by Vercel's Edge CDN)
PUBLIC_DIR = PROJECT_ROOT / "public"
if not __import__("os").environ.get("VERCEL") and PUBLIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")
