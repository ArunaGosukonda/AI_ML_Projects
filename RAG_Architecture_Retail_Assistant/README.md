# RAG Architecture Retail Assistant — Text RAG + Multimodal RAG

## Overview
A production-minded **Dual-Mode Retail Assistant** combining **Text Retrieval-Augmented Generation (RAG)** and **Multimodal Vision-to-Text RAG** for grounded product discovery and recommendation. Designed under strict reliability engineering constraints, the system enforces **Pydantic schema validation**, **step-budgeted execution (`max_steps`)**, **negative-constraint filtering**, **structured observability logging**, and an **automated regression evaluation harness**.

---

## System Architecture

```text
                       ┌──────────────────────┐
                       │   Image Input (.jpg) │
                       └──────────┬───────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │  Vision Query Extractor (VLM)   │
                 │  extract_query_from_image()     │
                 │  → Strict JSON: category, brand │
                 │    key_attributes, search_query │
                 └────────────────┬────────────────┘
                                  │
┌──────────────────────┐          ▼
│   User Text Query    │───► [ Unified Retrieval Query ]
└──────────────────────┘          │
                                  ▼
                 ┌─────────────────────────────────┐
                 │   Dense Embeddings + FAISS      │
                 │   IndexFlatIP (L2-Normalized)   │
                 │   retrieve_products(query, k=6) │
                 └────────────────┬────────────────┘
                                  │ Top-k Catalog Docs + Scores
                                  ▼
                 ┌─────────────────────────────────┐
                 │  Grounded Recommendation Tool   │
                 │  + Spec & Price Filter          │
                 │  + Strict JSON + Product ID     │
                 │    Citations                    │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │  Reliability & Observability    │
                 │  • Pydantic Schema Validation   │
                 │  • Step Budget (max_steps)      │
                 │  • Safe Failure Fallback        │
                 │  • Structured Step Trace Logs   │
                 └─────────────────────────────────┘
```

### Key Design Decisions
1. **`Image → Query → Text Retrieval` Bridge:** Instead of maintaining separate multimodal and text vector indices, a Vision LLM (`gpt-4o-mini`) converts product images into a structured `ImageQueryExtraction` JSON (`category_guess`, `brand_guess`, `key_attributes`, `search_query`) that queries the single canonical **FAISS `IndexFlatIP`** catalog index—supporting text-only, image-only, and hybrid (`image + price/feature filter`) queries seamlessly.
2. **Negative-Constraint & Price Guardrails:** Pure cosine similarity can retrieve products mentioning a feature negatively (e.g., `"Wireless charging: No"` or `"not designed for running"`). The recommendation layer enforces explicit specification and price constraint verification alongside grounded catalog citations.
3. **Reliability Controls (`run_retail_agent`):** Enforces strict JSON parsing, Pydantic v2 schema validation (`RetailAssistantOutput`, `RecommendedProduct`, `ImageQueryExtraction`), a hard `max_steps` execution budget, and deterministic safe-failure fallbacks when upstream API calls or malformed outputs occur.
4. **End-to-End Observability (`log_event`):** Records timestamped step traces capturing step number, tool invoked, effective retrieval query, top-$k$ product IDs and similarity scores, raw LLM payload length, and schema validation status.

---

## Evaluation Summary

Evaluated across a 6-case benchmark suite testing positive retrieval relevance (`must_include_any_ids`) and negative constraint exclusion (`must_not_include_ids`) with a hard regression threshold of **`80.0%`**:

| Case ID | Query | Must Include (Any) | Must Exclude | Returned IDs | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CASE-1** | Recommend running shoes under \$100 for daily road running. | `S1, S4, S6` | `S3` | `['S6', 'S4', 'S1']` | **PASS** |
| **CASE-2** | Which phone supports wireless charging under \$600? | `P2` | `P3, P4` | `['P2']` | **PASS** |
| **CASE-3** | Suggest a gaming laptop under \$1000 with a dedicated GPU. | `L1, L2, L6` | `L4, L5` | `['L2', 'L6', 'L1']` | **PASS** |
| **CASE-4** | Recommend noise cancelling headphones under \$150. | `H1, H2` | `H4` | `['H2', 'H1']` | **PASS** |
| **CASE-5** | What are casual budget lifestyle shoes not designed for running? | `S3` | `S1, S2` | `['S3']` | **PASS** |
| **CASE-6** | Show me wireless earbuds with active noise cancellation. | `E1, E3` | `E2, E4` | `['E1', 'E3', 'H3']` | **PASS** |

**Overall Pass Rate:** **100.0% (6/6)** — exceeds the `80.0%` regression guardrail (`assert acc >= 0.80`).

---

## Directory Structure

```text
RAG_Architecture_Retail_Assistant/
├── data/
│   └── product_catalog.json                  # 35-item multi-category retail product catalog
├── demo_outputs/
│   ├── demo_text_query_1.json                # Grounded text RAG output (running shoes < $100)
│   ├── demo_text_query_2.json                # Grounded text RAG output (wireless charging phone < $600)
│   ├── demo_multimodal_query.json            # Multimodal RAG output (shoe.jpg -> query -> retrieval)
│   └── observability_run_log.txt             # Structured step-by-step execution trace log
├── Reliable_Retail_Assistant.ipynb           # Complete Google Colab / Jupyter notebook (Sections A–H)
├── Reliable_Retail_Assistant_Report.pdf      # Technical architecture & evaluation report (PDF)
├── retail_assistant.py                       # Modular Python implementation (schemas, FAISS RAG, agent)
├── run_unified_pipeline.py                   # Standalone CLI runner & automated evaluation suite
├── shoe.jpg                                  # Reference product image for Multimodal RAG discovery
├── requirements.txt                          # Python dependencies
└── README.md
```

---

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your OpenAI API key (optional — deterministic local embedding & grounded fallback modes are supported when offline):
   ```bash
   export OPENAI_API_KEY="your-api-key"
   ```
3. Run the standalone evaluation harness and demo pipeline:
   ```bash
   python3 run_unified_pipeline.py
   ```
4. Or open `Reliable_Retail_Assistant.ipynb` in Jupyter or Google Colab and execute cells sequentially.
