# Conversational RAG Application — MacBook Air & macOS Help Assistant

## Overview
An end-to-end **Conversational Retrieval-Augmented Generation (RAG)** application and interactive **Streamlit Web UI** built over a curated macOS / MacBook Air Help PDF corpus. Anyone can use the web frontend out-of-the-box with **zero API keys required** (powered by hybrid `FAISS` + `all-MiniLM-L6-v2` semantic & lexical search), or optionally plug in an OpenAI / Vocareum API key for live GPT synthesis.

---

## Interactive Web Frontend (`app.py`)
- **💬 Conversational Mac Help Chat:** Multi-turn memory (resolving follow-ups like *"What shortcut if that app freezes?"*), inline `[Title#Page]` citations, starter question buttons, P1 (Concise) vs. P2 (Evidence + Answer) toggle, live chunk size/overlap controls, and an expandable retrieved-chunk inspector.
- **🛡️ Out-of-Scope Guardrails:** Refuses unsupported physical hardware repair or non-macOS/CLI topics without hallucinating.
- **📚 Browse & Upload Guides:** Filter built-in MacBook Air guides, download source PDFs, or drag-and-drop additional PDF manuals to index on the fly.
- **📊 RAG Benchmarks & Telemetry:** Explore the 6 OFAT experiment runs, the 10-query 0–2 Rubric Evaluation Matrix, and live session telemetry with CSV export.

---

## Running Locally & Deploying

### Local Run
```bash
pip install -r requirements.txt
streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true
```
*(Or simply run `./start.sh` or `python app.py`, both of which automatically bind `0.0.0.0` on `${PORT:-8501}` in headless mode.)*

### Cloud Deployment
- **Streamlit Community Cloud:** Point **Main file path** to `RAGApplication/app.py`. `.streamlit/config.toml` configures headless execution automatically.
- **Docker / Google Cloud Run / Railway / Render:** Uses the included `Dockerfile` and `Procfile`, dynamically binding `${PORT:-8501}` on `0.0.0.0` with a `/_stcore/health` check.

---

## Directory Structure

```text
RAGApplication/
├── .streamlit/config.toml                # Headless 0.0.0.0 server configuration
├── app.py                                # Interactive Streamlit RAG frontend
├── Dockerfile                            # Container image binding $PORT on 0.0.0.0
├── Procfile                              # PaaS process declaration
├── start.sh                              # Executable startup script
├── MacHelp/                              # 5 macOS / MacBook Air Help source PDFs
├── Results/                              # Logged telemetry (.jsonl, .csv) & rubric scores
├── RAGApplication_MacHelp.ipynb          # Complete executed notebook (Tasks 1–7)
├── RAG_Evaluation_Report.md              # Detailed benchmark report & architecture rationale
├── requirements.txt                      # Audited third-party Python dependencies
└── README.md
```
