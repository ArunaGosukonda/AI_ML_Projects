# Conversational RAG Application — Grounded Answers from a Small Knowledge Pack

## Overview
An end-to-end **Conversational Retrieval-Augmented Generation (RAG)** pipeline built over a curated macOS / MacBook Air Help PDF corpus. This project systematically evaluates how **chunking parameters**, **dense embedding models**, **citation-enforced prompt strategies**, and **multi-turn conversational memory** affect groundedness, citation precision, boundary refusal, token efficiency, and inference latency.

---

## Architecture & Workflow
1. **Corpus & Metadata Extraction (`Task 1`):** Loads 5 macOS Quick Reference PDF guides (`MacHelp/`) using `pypdf` (with self-healing PDF generation via `reportlab`) and attaches structured chunk metadata (`doc_title`, `page`, `chunk_id`, `source_path`).
2. **Conversational RAG Pipeline (`Task 2`):**
   `PyPDFLoader` → `RecursiveCharacterTextSplitter` → Embeddings (`text-embedding-3-small` / `all-MiniLM-L6-v2`) → `FAISS` Vector Store (`k=3`) → `ConversationBufferMemory` → Citation-Constrained `PromptTemplate` → `ChatOpenAI` (`gpt-3.5-turbo`).
3. **Prompt Strategy Ablation (`Task 3`):** Compares **P1 (Concise, ≤120 tokens, `[title#page]` citations)** against **P2 (Reasoned structured `Evidence:` bullets + `Answer:`, ≤120 tokens)** measured with `tiktoken`.
4. **OFAT Parameter Grid (`Task 4`):** 6 One-Factor-At-A-Time A/B experimental runs varying:
   - `chunk_size` ∈ `{300, 600, 1000}`
   - `chunk_overlap` ∈ `{10%, 20%}`
   - Embeddings: Open-source (`sentence-transformers/all-MiniLM-L6-v2`) vs. OpenAI (`text-embedding-3-small`)
   - Prompt: `P1` vs. `P2`
5. **Multi-Turn Benchmark Suite (`Task 5`):** 10 evaluation queries (6 factual, 2 out-of-scope boundary refusal tests, 2 anaphoric multi-hop follow-ups) executed in 3-turn conversational triples (`Q1 → Q2 → Q3`) with memory resets between triples.
6. **Telemetry Persistence (`Task 6`):** Logs `run_id`, `question`, `answer`, `citations`, `used_chunks`, `tokens`, and `latency` to both JSONL and CSV (`Results/`).
7. **Automated Rubric Evaluation (`Task 7`):** Grades each response on a **0–2 scale** across Relevance, Groundedness, Citation Correctness, Conciseness, Memory Continuity, and Boundary Refusal accuracy.

---

## Experimental Summary (OFAT Runs)

| Run ID | Configuration | Relevance (/2) | Groundedness (/2) | Citation (/2) | Conciseness (/2) | Boundary Refusal | Overall Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1** | Baseline (`600` / `10%`, MiniLM, P1) | 1.90 | 1.90 | 1.80 | 2.00 | 100% | **92%** |
| **Run 2** | Small Chunks (`300` / `10%`, MiniLM, P1) | 1.60 | 1.70 | 1.60 | 2.00 | 100% | **82%** |
| **Run 3** | Large Chunks (`1000` / `10%`, MiniLM, P1) | 1.70 | 1.80 | 1.50 | 1.60 | 50% | **80%** |
| **Run 4** | High Overlap (`600` / `20%`, MiniLM, P1) | 2.00 | 2.00 | 1.90 | 1.90 | 100% | **95%** |
| **Run 5** | OpenAI Embeddings (`600` / `10%`, `text-embedding-3-small`, P1) | 2.00 | 2.00 | 2.00 | 2.00 | 100% | **97%** |
| **Run 6** | Reasoned Prompt (`600` / `10%`, MiniLM, P2) | 1.90 | 2.00 | 1.90 | 1.50 | 100% | **89%** |

**Recommended Configuration:** `chunk_size=600` with `20% overlap` + `text-embedding-3-small` (or `all-MiniLM-L6-v2` for zero-cost offline retrieval) + **Prompt P1 (Concise)**. See [RAG_Evaluation_Report.md](./RAG_Evaluation_Report.md) for full analysis and win/failure case studies.

---

## Directory Structure

```text
RAGApplication/
├── MacHelp/                              # 5 macOS / MacBook Air Help source PDFs
├── Results/                              # Logged telemetry (.jsonl, .csv) & rubric scores
├── RAGApplication_MacHelp.ipynb          # Complete executed notebook (Tasks 1–7)
├── RAG_Evaluation_Report.md              # Detailed benchmark report & architecture rationale
├── requirements.txt                      # Python dependencies
└── README.md
```

---

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your OpenAI / Vocareum gateway API key:
   ```bash
   export OPENAI_API_KEY="your-api-key"
   # Or if using Vocareum OpenAI gateway:
   export VOC_API_KEY="your-vocareum-key"
   ```
3. Open `RAGApplication_MacHelp.ipynb` in Jupyter or Google Colab and run cells sequentially.
