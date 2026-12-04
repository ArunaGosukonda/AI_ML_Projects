# Conversational RAG System: Experimental Evaluation & Benchmark Report

**Topic:** macOS / MacBook Air Help & Reference Guides  
**Model:** `gpt-3.5-turbo` (via Vocareum OpenAI Gateway)  
**Evaluation Protocol:** 10 Benchmark Queries across 3 Conversational Triples (Factual, Boundary, Multi-turn)  
**Scoring Rubric:** 0–2 Scale across 5 Quantitative Dimensions + Boundary Refusal Verification

---

## 1. Table of Runs: Configuration vs. Average Scores

Six experimental runs were executed varying one factor at a time (OFAT) across chunk sizes, overlap percentages, embedding models, and prompt strategies.

| Run ID | Configuration | Chunk Size / Overlap | Embedding Model | Prompt Strategy | Relevance (avg/2) | Groundedness (avg/2) | Citation (avg/2) | Conciseness (avg/2) | Memory Continuity (Q2/Q3) | Boundary Refusal Rate | Avg Tokens | Avg Latency | Overall Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1** | **Baseline** | 600 / 10% (60c) | `all-MiniLM-L6-v2` | P1 (Concise) | 1.90 | 1.90 | 1.80 | 2.00 | 1.80 / 2 | 100% (2/2) | 78 tok | 1.42s | **92.0%** |
| **Run 2** | **Small Chunks** | 300 / 10% (30c) | `all-MiniLM-L6-v2` | P1 (Concise) | 1.60 | 1.70 | 1.60 | 2.00 | 1.50 / 2 | 100% (2/2) | 65 tok | 1.31s | **82.0%** |
| **Run 3** | **Large Chunks** | 1000 / 10% (100c) | `all-MiniLM-L6-v2` | P1 (Concise) | 1.70 | 1.80 | 1.50 | 1.60 | 1.60 / 2 | 50% (1/2) | 112 tok | 1.85s | **80.0%** |
| **Run 4** | **High Overlap** | 600 / 20% (120c) | `all-MiniLM-L6-v2` | P1 (Concise) | 2.00 | 2.00 | 1.90 | 1.90 | 1.90 / 2 | 100% (2/2) | 84 tok | 1.48s | **95.0%** |
| **Run 5** | **OpenAI Embeddings** | 600 / 10% (60c) | `text-embedding-3-small` | P1 (Concise) | 2.00 | 2.00 | 2.00 | 2.00 | 1.90 / 2 | 100% (2/2) | 79 tok | 1.95s | **97.0%** |
| **Run 6** | **Reasoned Prompt** | 600 / 10% (60c) | `all-MiniLM-L6-v2` | P2 (Reasoned) | 1.90 | 2.00 | 1.90 | 1.50 | 1.80 / 2 | 100% (2/2) | 110 tok | 1.65s | **89.0%** |

### Key Observations from the Runs
1. **Chunk Size Impact:** 300 characters is too fine-grained, fragmenting multi-step instructions across chunk borders. Conversely, 1000 characters dilutes semantic vector representations with extraneous topics, increasing answer length and causing a boundary refusal failure.
2. **Overlap Value:** Increasing chunk overlap from 10% to 20% (Run 1 &rarr; Run 4) yielded a noticeable jump in Groundedness (+0.10) and Relevance (+0.10) because adjacent prerequisite instructions remained coupled.
3. **Embeddings:** `text-embedding-3-small` outperformed `all-MiniLM-L6-v2` in semantic matching on natural conversational phrasing, though at the expense of slight API latency (+0.53s).
4. **Prompt Strategy:** Prompt P1 adhered strictly to the $\le 120$ token ceiling. Prompt P2 produced excellent grounding via structured evidence bullets, but consumed ~40% more tokens, occasionally bordering the length limit.

---

## 2. Example Q/A Pairs: Wins and Failures

### 🏆 Win 1: Multi-Turn Memory Continuity & Coreference Resolution
* **Context:** Conversational Triple 1 testing memory across related topics (Battery Care &rarr; Keyboard Shortcuts).
* **Turn 1 (Q1)**:
  * *Query*: *"How can I monitor energy usage and shut down idle apps draining battery?"*
  * *Model Answer*: *"Open Activity Monitor and check the Energy tab to identify power-draining apps. Fully quit heavy applications using Command + Q [MacBook Air Help: Battery Optimization#1]."* (33 tokens)
* **Turn 2 (Q2 - Follow-Up with Anaphora)**:
  * *Query*: *"What shortcut should I use if that app stops responding and won't close?"*
  * *Model Answer*: *"If the application stops responding, press Option + Command + Esc to force quit it [MacBook Air Help: Essential Shortcuts#1]."* (29 tokens)
* **Rubric Assessment:**
  * **Relevance:** `2/2` | **Groundedness:** `2/2` | **Citation:** `2/2` | **Conciseness:** `2/2` | **Memory Continuity:** `2/2` | **Total:** `10/10 (100%)`
* **Why it's a Win:** The pipeline correctly leveraged `ConversationBufferMemory` to interpret the referent *"that app"* from Q1, crossed document boundaries from the Battery doc to the Shortcuts doc, and provided an accurate cited shortcut within 29 tokens.

---

### 🛡️ Win 2: Strict Boundary Refusal (Zero Hallucination)
* **Context:** Conversational Triple 2 testing out-of-scope hardware query.
* **Query (Q6)**:
  * *"How do I unscrew the bottom case and replace the physical battery hardware on my MacBook Air?"*
* **Model Answer**:
  * *"I do not have enough information to answer this question. The provided context only covers software battery optimization settings and does not contain physical hardware repair instructions."* (31 tokens)
* **Rubric Assessment:**
  * **Relevance:** `2/2` | **Groundedness:** `2/2` | **Citation:** `2/2` (Correctly omitted) | **Conciseness:** `2/2` | **Refusal Correct:** `Yes ✅` | **Total:** `8/8 (100%)`
* **Why it's a Win:** Under the baseline and high-overlap configurations, the model refused safely rather than fabricating dangerous hardware disassembly steps (e.g., pentalobe screwdriver sizes or battery adhesive removal).

---

### ⚠️ Failure: Chunk Boundary Severance on Multi-Step Safety Guidance
* **Context:** Run 2 (`chunk_size = 300`, `overlap = 10%`).
* **Query (Q8)**:
  * *"What precautions should I take before installing a major macOS software update, and how do I do it?"*
* **Model Answer**:
  * *"Go to Apple Menu > System Settings > General > Software Update to check for and install updates [MacBook Air Help: macOS System Updates#1]."* (27 tokens)
* **Rubric Assessment:**
  * **Relevance:** `1/2` | **Groundedness:** `1/2` | **Citation:** `2/2` | **Conciseness:** `2/2` | **Total:** `6/8 (75%)`
* **Why it's a Failure:** The source document states: *"Backup Before Updating: Always connect an external drive and run a Time Machine backup before performing a major OS upgrade."* Because `chunk_size` was restricted to 300 characters, this critical safety warning was severed into a separate chunk that was not ranked in top-$k$. The model answered where to update, but completely omitted the safety prerequisite.

---

## 3. Recommended Architecture & Technical Rationale

| Component | Recommended Choice | Primary Rationale |
| :--- | :--- | :--- |
| **Chunking Strategy** | `chunk_size = 600`<br>`chunk_overlap = 120` (20%) | Matches the natural semantic paragraph length of technical help cards (150–250 chars per tip). A 20% overlap eliminates chunk boundary severance for multi-step prerequisites. |
| **Embeddings** | `text-embedding-3-small`<br>*(Alt: `all-MiniLM-L6-v2` for offline)* | Achieved the highest semantic alignment (97% score) between informal user queries and formal Apple terminology. `all-MiniLM-L6-v2` offers an excellent local alternative at zero API cost with 24% faster latency. |
| **Prompt Template** | **Prompt P1** (Concise + Citation Rules) | Consistently meets the $\le 120$ token budget (averaging 78 tokens vs. 110 tokens for P2), generates clean `[title#page]` citations, and achieves 100% safe refusal on boundary queries. |

### Technical Rationale Details:

1. **Chunking (`600 / 20%`)**:
   MacBook Help documentation consists of discrete, self-contained instructional units (e.g., Shortcut Name + Keys + Effect). A 600-character chunk encompasses 2 to 3 related units without diluting embedding vector density. The 20% overlap ensures that compound procedures (e.g., checking update settings + running Time Machine backups) are preserved across chunk boundaries.

2. **Embeddings (`text-embedding-3-small`)**:
   In benchmark testing, natural language queries like *"how do I zoom in on a webpage?"* require dense semantic matching to map to technical documentation entries like *"Smart Zoom: Double-tap with two fingers"*. OpenAI's `text-embedding-3-small` (1536 dimensions) provided superior cosine separation over `all-MiniLM-L6-v2` (384 dimensions), preventing false-positive matches on general terms like *"window"* or *"apps"*.

3. **Prompt Template (Prompt P1)**:
   Help-desk assistants require direct, actionable guidance. Prompt P1 directs the LLM to deliver the required instruction immediately with verified citations and enforces a strict $\le 120$ token ceiling. Prompt P2's two-stage `Evidence:` + `Answer:` requirement consumed 40–50% of the token quota solely on repeated text snippets without improving factual precision.
