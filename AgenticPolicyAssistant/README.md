# Agentic Policy Assistant — Stateful ReAct Agent with LangGraph, FAISS & FastAPI (Vercel-Ready)

A deterministic, production-grade **ReAct tool-calling policy assistant** orchestrating corporate policy search, document retrieval, AST-sandboxed calculation, critic verification, and semantic memory using **LangGraph**, **LangChain Core**, **FAISS**, and a **Vercel-ready FastAPI + Static Web UI**.

---

## Manual Deployment to Vercel

### Option A: Deploy via Vercel Dashboard (GitHub Import)
1. Open [vercel.com/new](https://vercel.com/new) and import **`ArunaGosukonda/AI_ML_Projects`**.
2. Set **Root Directory** to **`AgenticPolicyAssistant`**.
3. Keep **Framework Preset** as **Other** (Vercel automatically detects `vercel.json`, `public/`, and the Python Serverless Function `api/index.py` with `requirements.txt`).
4. *(Optional)* Add `OPENAI_API_KEY` under **Environment Variables** (runs 100% offline with deterministic FAISS & ReAct engine if unset).
5. Click **Deploy**.

### Option B: Deploy via Vercel CLI
```bash
cd AgenticPolicyAssistant
npx vercel --prod
```

---

## Architecture Overview

### 1. LangGraph State Machine & Orchestration

The workflow orchestrates 6 explicit nodes with execution step budgets and a single-retry critic loop:

![LangGraph Architecture](./public/results/graph_architecture.png)

- **`plan`**: Decomposes the query into targeted tool steps.
- **`memory_read`**: Performs a **"cheapest-sufficient"** semantic lookup first to reuse verified facts before invoking full tool cycles.
- **`agent_answer`**: Executes the ReAct tool loop (`temperature = 0`). On retries, injects critic feedback into context.
- **`critic`**: Verifies `[doc_id: <id>]` presence, verbatim policy quote grounding, and claim validity, returning `{ "valid": bool, "issues": [] }`.
- **`router_after_critic`**: Enforces the **step budget stop rule** and allows a single corrective retry when validation fails.
- **`memory_write`**: Enforces the **write invariant**—persisting *only* critic-verified facts backed by a valid corpus `doc_id`.
- **`stop`**: Terminates execution cleanly and returns the final answer with full step traces.

---

## Directory Structure

```text
AgenticPolicyAssistant/
├── api/
│   └── index.py                              # FastAPI serverless entrypoint (@vercel/python)
├── public/                                   # Static Edge CDN web frontend
│   ├── index.html                            # Accessible light/dark adaptive UI
│   ├── styles.css                            # Modern CSS tokens & container-query tables
│   ├── app.js                                # Client controller calling /api/* endpoints
│   ├── results/                              # Architecture & execution trace figures (.png)
│   └── Agentic_Policy_Assistant_Report.pdf   # Direct PDF technical report download
├── data/
│   ├── policies.jsonl                        # Corporate policy corpus (doc_id, text, date)
│   └── verified_facts_memory.jsonl           # FAISS-backed verified fact memory store
├── logs/
│   └── latest_eval_report.json               # Benchmark evaluation scorecard
├── tests/
│   ├── test_tools.py                         # Unit tests for FAISS search, typed errors, AST safety
│   ├── test_agent_acceptance.py              # Acceptance tests for citations, quotes, soft recovery
│   └── test_graph_budget.py                  # Graph routing, budget cutoff, and memory invariant tests
├── models.py                                 # Pydantic v2 schemas, GraphState, and typed exceptions
├── tools.py                                  # policy_search (FAISS), read_policy, safe AST calculator
├── prompts.py                                # System, planner, and critic prompt contracts
├── agent.py                                  # ReAct agent factory with tracing & bad-ID recovery
├── memory.py                                 # FAISS-backed semantic memory helpers
├── graph.py                                  # LangGraph StateGraph, conditional router, and nodes
├── eval.py                                   # Automated 8-query benchmark harness
├── app.py                                    # CLI & local dev server entrypoint
├── vercel.json                               # Vercel rewrites (/api/* -> /api/index.py)
├── .vercelignore                             # Excludes tests & notebooks from serverless bundle
├── requirements.txt                          # Lean Vercel Python dependencies
└── README.md
```

---

## Local Development & CLI Usage

### 1. Setup Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Local Web UI + FastAPI Server
```bash
python app.py --serve --port 8000
# Open http://localhost:8000
```

### 3. CLI & Test Commands
```bash
# Run a single policy query with step-by-step trace
python app.py --query "What is our remote work limit? Cite and quote."

# Run Cold Run vs. Warm Run (FAISS semantic memory hit) demo
python app.py --warm-demo

# Run Bad doc_id Soft Error Recovery demo
python app.py --recovery-demo

# Run full 8-query benchmark suite
python eval.py

# Run all 28 automated PyTests
pytest tests/ -v
```
