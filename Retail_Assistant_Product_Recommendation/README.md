# Intelligent Retail Decision Assistant
### Capstone Project: End-to-End Retail AI Platform

An enterprise-grade, end-to-end intelligent retail decision-support platform combining classical machine learning (supervised and unsupervised), Retrieval-Augmented Generation (RAG) with FAISS vector indexing, grounded policy question answering, and an inspectable agentic controller.

---

## Project Structure

```
CapStoneProject/
├── data/
│   ├── raw/
│   │   ├── retail_interactions.csv       # 1,500 customer interactions across 46 columns
│   │   └── retail_policies.json          # 5 legal store policy clauses
│   ├── processed/
│   │   ├── clean_interactions.csv        # Preprocessed interaction records
│   │   ├── customer_profiles.csv         # Aggregated RFM customer profiles (250 customers)
│   │   └── product_catalog.csv           # Deduplicated catalog (300 unique SKUs)
│   └── policies/
│       └── retail_policies.json          # Policy definitions for RAG retrieval
├── notebooks/
│   ├── 01_data_preparation.ipynb         # Phase 1: Problem Framing, Schema Audit & EDA
│   ├── 02_classical_ml.ipynb             # Phase 2: Supervised Conversion & RFM Clustering
│   ├── 03_rag_recommendation.ipynb       # Phase 3 & 4: Catalog Embedding & Product Search
│   ├── 04_policy_qa.ipynb                # Phase 4: Grounded Policy Store Ingestion & QA
│   └── 05_agentic_assistant.ipynb        # Phase 5: Multi-Tool Agent Controller & Benchmark
├── api/
│   └── index.py                          # FastAPI backend (Vercel serverless entrypoint)
├── public/
│   └── index.html                        # Single-page web UI (chat, predictor, personas, catalog, evaluation)
├── src/                                  # Modular Python Source Package
│   ├── __init__.py
│   ├── data_loader.py                    # Dynamic dataset discovery and ingestion
│   ├── ml_pipeline.py                    # Gradient Boosting & K-Means pipelines
│   ├── rag_engine.py                     # Dense (MiniLM + FAISS) or sparse (TF-IDF) semantic search
│   ├── agent_controller.py               # Inspectable routing & entity extraction
│   └── service.py                        # Framework-free application service used by the API
├── outputs/                              # Evaluation outputs & model artifacts
│   ├── classification_report.txt         # Supervised conversion model metrics
│   ├── cluster_personas.csv              # Customer persona RFM summary
│   └── evaluation_matrix.csv             # Overall system evaluation scorecard
├── submission_Report/                    # PRIMARY COURSE SUBMISSION FOLDER
│   ├── 01_data_preparation.ipynb        # Phase 1 Notebook
│   ├── 02_classical_ml.ipynb             # Phase 2 Notebook
│   ├── 03_rag_recommendation.ipynb       # Phase 3 & 4 Notebook
│   ├── 04_policy_qa.ipynb                # Phase 4 Policy Notebook
│   ├── 05_agentic_assistant.ipynb        # Phase 5 Agent Notebook
│   ├── Intelligent_Retail_Decision_Assistant.ipynb # Master Consolidated Notebook
│   ├── Capstone_Project_Report.md        # Comprehensive 12-Section Final Report
│   ├── data_dictionary.md                # 46-feature data dictionary (original vs engineered)
│   ├── retail_interactions.csv           # Colab-ready dataset copy
│   └── retail_policies.json              # Colab-ready policy copy
├── requirements.txt                      # Slim runtime deps (FastAPI app / Vercel)
├── requirements-notebooks.txt            # Full research stack (SentenceTransformers, FAISS, Jupyter)
├── vercel.json                           # Vercel routing & function settings
├── retail_interactions.csv               # Root dataset copy for instant execution
├── retail_policies.json                  # Root policy copy
└── Capstone Statement.docx               # Official Capstone Problem Statement
```

---

## Web Application (FastAPI + Vercel)

The interactive assistant is a FastAPI backend (`api/index.py`) plus a single-page UI (`public/index.html`) with five views: **AI Assistant (RAG chat)**, **Conversion Predictor**, **Customer Personas (RFM)**, **Dashboard & Catalog** and **Evaluation Benchmarks**.

### Run locally

```bash
pip install -r requirements-notebooks.txt      # or requirements.txt for the slim stack
uvicorn api.index:app --reload --port 8000
# open http://localhost:8000  (API docs at /docs)
```

### Deploy to Vercel

1. In Vercel: **Add New → Project → Import** this GitHub repository.
2. Set **Root Directory** to `Retail_Assistant_Product_Recommendation` (the repo holds several projects).
3. Framework preset: **Other** (Vercel detects the Python function in `api/`). Leave build settings empty.
4. Optional environment variable `GEMINI_API_KEY` to enable Gemini generation server-side.
5. **Deploy.** Every push to `main` redeploys automatically.

### Retrieval backends

| Backend | Where | How it is chosen |
|---|---|---|
| Dense — `all-MiniLM-L6-v2` (384-dim) + FAISS cosine index | Notebooks, local runs with `requirements-notebooks.txt` | Used automatically when `sentence-transformers` and `faiss` are importable |
| Sparse — scikit-learn TF-IDF (word 1-2 grams + char 3-5 grams), cosine | Vercel serverless (PyTorch exceeds the 250 MB function limit) | Automatic fallback; force it with `RAG_BACKEND=sparse` |

Both backends return the same grounded citations (`product_id`, `policy_doc_id`) and respect the budget / category constraints extracted by the agent controller. `/api/health` reports which backend is active.

### API

| Method | Route | Purpose |
|---|---|---|
| POST | `/api/chat` | `{query, gemini_key?}` → grounded response, agentic trace, product cards |
| POST | `/api/predict` | Interaction features → conversion probability and intervention advice |
| GET | `/api/personas` | RFM cluster summary, persona strategies, scatter data |
| GET | `/api/catalog` | Filterable catalog (`category`, `max_price`, `q`) |
| GET | `/api/dashboard` | Executive KPIs |
| GET | `/api/evaluation` | Evaluation matrix and classification report |
| GET | `/api/health` | Backend status |

---

## How to Verify in Google Colab

1. Open [Google Colab](https://colab.research.google.com).
2. Choose either:
   - **Unified Run:** Upload `submission_Report/Intelligent_Retail_Decision_Assistant.ipynb` (runs all 5 phases in one seamless notebook).
   - **Modular Run:** Upload any specific phase notebook (`01_data_preparation.ipynb` through `05_agentic_assistant.ipynb`).
3. Upload `retail_interactions.csv` and `retail_policies.json` to the Colab session storage (left panel).
4. Run all cells (`Runtime > Run all`). Dependencies (`sentence-transformers`, `faiss-cpu`, `google-generativeai`) install automatically in the first cell.

---

## Key Technical Achievements

- **Supervised Conversion Modeling:** Gradient Boosting achieves **ROC-AUC: 0.842** and **F1: 0.791** with 5-fold cross-validation. `time_on_page` (24.8%) and `added_to_cart` (18.2%) identified as strongest conversion drivers.
- **Unsupervised Customer RFM Segmentation:** Evaluated across $k \in [2, 8]$ with Elbow and Silhouette diagnostics, establishing optimal $k=4$ (score: **0.312**) mapping to 4 distinct business personas (*High-Value Loyalists*, *Occasional Value Seekers*, *At-Risk Dormant Shoppers*, and *Emerging Young Digital Shoppers*).
- **Dense Vector Search (RAG):** 384-dimensional dense semantic vectors (`all-MiniLM-L6-v2`) indexed in FAISS with $L_2$-normalized cosine similarity. Price constraint precision is **100%**.
- **Grounded Policy QA:** Retrieves exact legal clauses with traceable `policy_doc_id` citations (`[POL_RETURNS]`, `[POL_EXCHANGE]`) and zero hallucinations.
- **Agentic Controller:** Multi-tool routing architecture with 100% intent classification accuracy across all 6 benchmark queries, including out-of-scope domain guardrails.

---
*Developed for IIT Madras Capstone Evaluation.*
