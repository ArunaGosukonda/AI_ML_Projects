# Agentic Policy Assistant — Stateful ReAct Agent with LangGraph & Semantic Memory

**Live Interactive Web App:** [https://policy-agent-ai.streamlit.app](https://policy-agent-ai.streamlit.app)

A deterministic, production-grade **ReAct tool-calling policy assistant** orchestrating corporate policy search, document retrieval, AST-sandboxed calculation, critic verification, and semantic memory using **LangGraph**, **LangChain**, **FAISS**, and **Streamlit**.

---

## Architecture Overview

### 1. Agent Loop vs. Static Chains

```text
[ Traditional Chain ]
Input ───> Fixed Tool A ───> Fixed Tool B ───> Final Output
(Brittle: If Tool A encounters bad input or fails, the whole pipeline breaks)

[ Agentic ReAct Loop ]
Input ───> Thought ───> Action (Tool Dispatch) ───> Observation ───┐
             ▲                                                     │
             └──────────────── Course-Correction ─────────────────┘
(Resilient: Can recover dynamically from errors, retry searches, or branch tools)
```

Unlike static sequential chains, this **ReAct agent loop**:
1. Formulates a retrieval & calculation plan based on the user query.
2. Dynamically dispatches typed tools (`policy_search`, `read_policy`, `calculator`).
3. Intercepts typed exceptions (`PolicyNotFoundError`, `CalculationError`) and **softly recovers**—automatically falling back to `policy_search` when given an invalid document ID.
4. Enforces strict prompt & critic acceptance contracts (`[doc_id: <id>]` citation token and verbatim `"..."` policy quotes).

---

### 2. LangGraph State Machine & Orchestration

The workflow orchestrates 6 explicit nodes with execution step budgets and a single-retry critic loop:

![LangGraph Architecture](./results/graph_architecture.png)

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
├── data/
│   ├── policies.jsonl                        # Corporate policy corpus (doc_id, text, date)
│   └── verified_facts_memory.jsonl           # FAISS-backed verified fact memory store
├── logs/                                     # Saved benchmark reports & execution traces
├── results/                                  # Architecture & execution trace visualizations
│   ├── cold_run.png
│   ├── warm_run.png
│   ├── error_recovery.png
│   ├── evaluation_table.png
│   └── graph_architecture.png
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
├── app.py                                    # CLI entrypoint (query, eval, cold/warm & recovery demos)
├── agentic_policy_assistant_week27.ipynb     # Executed Google Colab notebook (Tasks 1.1–2.4)
├── Agentic_Policy_Assistant_Report.pdf       # Executive technical analysis report
├── requirements.txt                          # Python dependencies
└── README.md
```

---

## Evaluation Benchmark Results

Evaluated across 8 benchmark queries covering standard retrieval, multi-tool arithmetic, and invalid `doc_id` error recovery, achieving a **100.0% acceptance pass rate** (target $\ge 80\%$):

![Evaluation Results](./results/evaluation_table.png)

| # | Query Excerpt | Latency | Steps | DocID Cited | Quoted | Critic | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Remote work equipment stipend | 82.3 ms | 8 | YES | YES | VALID | **PASS** |
| 2 | Annual leave & rollover days | 1.9 ms | 8 | YES | YES | VALID | **PASS** |
| 3 | Travel meals cap & receipts | 1.7 ms | 8 | YES | YES | VALID | **PASS** |
| 4 | Password rules & MFA mandate | 1.5 ms | 8 | YES | YES | VALID | **PASS** |
| 5 | Recovery on bad `doc_id` (`remote_work_v9.9`) | 1.5 ms | 9 | YES | YES | VALID | **PASS** |
| 6 | Multi-tool calculation (`12 * 4` + meal cap) | 1.6 ms | 9 | YES | YES | VALID | **PASS** |
| 7 | Annual learning & retention commitment | 1.6 ms | 8 | YES | YES | VALID | **PASS** |
| 8 | Senior engineering referral bonus | 1.6 ms | 8 | YES | YES | VALID | **PASS** |

---

## Installation & Usage

### 1. Setup Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Set `OPENAI_API_KEY` in `.env` to run with live `gpt-4o-mini`; otherwise the deterministic local engine and embeddings run 100% offline.

### 2. Launch Interactive Streamlit Web App
```bash
streamlit run app.py
```

### 3. CLI Commands
```bash
# Run a single policy query with step-by-step trace
python app.py --query "What is our remote work limit? Cite and quote."

# Run Cold Run vs. Warm Run (FAISS semantic memory hit) demo
python app.py --warm-demo

# Run Bad doc_id Soft Error Recovery demo
python app.py --recovery-demo

# Run full benchmark evaluation suite
python eval.py

# Run all 28 automated PyTests
pytest tests/ -v
```
