"""
MacBook Air & macOS Help Assistant — Conversational RAG Frontend
Built with Streamlit + FAISS + SentenceTransformers (+ Optional OpenAI/Vocareum LLM).

Works out-of-the-box for anyone with ZERO API keys required, while seamlessly
upgrading to LLM generation when OPENAI_API_KEY or VOC_API_KEY is configured.
"""

from __future__ import annotations

import datetime
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is on sys.path using strictly relative resolution
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MACHELP_DIR = BASE_DIR / "MacHelp"
RESULTS_DIR = BASE_DIR / "Results"

# Detect at module load time (before any lazy `import streamlit`) whether the
# process was started by `streamlit run ...` vs bare `python app.py`.
_LAUNCHED_BY_STREAMLIT = any(
    m == "streamlit" or m.startswith("streamlit.") for m in sys.modules
)


def _is_running_in_streamlit() -> bool:
    """Return True when executed inside an active Streamlit runtime."""
    if _LAUNCHED_BY_STREAMLIT:
        return True
    for mod_path in (
        "streamlit.runtime.scriptrunner",
        "streamlit.runtime.scriptrunner_utils.script_run_context",
    ):
        try:
            mod = __import__(mod_path, fromlist=["get_script_run_ctx"])
            if mod.get_script_run_ctx() is not None:
                return True
        except Exception:
            continue
    return False


# ---------------------------------------------------------------------------
# Built-in Knowledge Pack (Self-healing fallback if PDFs or pypdf unavailable)
# ---------------------------------------------------------------------------
BUILTIN_MAC_GUIDES: Dict[str, Tuple[str, List[str]]] = {
    "Mac_Air_Battery_Care.pdf": (
        "MacBook Air Help: Battery Optimization",
        [
            "Enable Low Power Mode: Go to System Settings > Battery and turn on Low Power Mode to extend daily use.",
            "Optimized Battery Charging: Keep this on in your Battery settings so your Mac learns your routine and stops charging past 80% until needed.",
            "Dim Your Screen: Lower screen brightness using the keyboard function keys to noticeably reduce power consumption.",
            "Monitor Energy Usage: Open Activity Monitor and check the Energy tab to see which apps are draining power.",
            "Close Idle Apps: Fully quit heavy apps (Command + Q) when not active instead of leaving them running in the background.",
        ],
    ),
    "Mac_Air_Finder_Basics.pdf": (
        "MacBook Air Help: Finder & File Basics",
        [
            "Quick Look: Select any file and press the Spacebar to view a quick preview without fully opening an app.",
            "Create New Folder: Right-click inside Finder or press Shift + Command + N to create a fresh directory.",
            "File Tags: Right-click a file to assign color tags, helping you group related items together organically.",
            "Sidebar Customization: Drag your favorite folders directly into the Finder sidebar for immediate shortcut access.",
            "Delete Files: Select an item and press Command + Delete to move it safely into the Trash.",
        ],
    ),
    "Mac_Air_Keyboard_Shortcuts.pdf": (
        "MacBook Air Help: Essential Shortcuts",
        [
            "Spotlight Search: Press Command + Spacebar to instantly find files, apps, or search the web.",
            "App Switcher: Hold Command and press Tab to cycle through your open applications.",
            "Take a Screenshot: Press Command + Shift + 3 for a full screen or Command + Shift + 4 to select an area.",
            "Force Quit: Press Option + Command + Esc if an application stops responding.",
            "Close Window: Press Command + W to shut the active window without quitting the app entirely.",
        ],
    ),
    "Mac_Air_System_Updates.pdf": (
        "MacBook Air Help: macOS System Updates",
        [
            "Check for Updates: Open the Apple Menu (top left) > System Settings > General > Software Update.",
            "Automatic Updates: Click the info ('i') icon next to Automatic Updates to toggle automatic downloads for patches.",
            "Security Responses: Ensure 'Install Security Responses and system files' is checked to stay safe from immediate threats.",
            "Backup Before Updating: Always connect an external drive and run a Time Machine backup before performing a major OS upgrade.",
            "App Store Updates: Open the App Store application and click the 'Updates' tab in the sidebar to keep downloaded apps current.",
        ],
    ),
    "Mac_Air_Trackpad_Gestures.pdf": (
        "MacBook Air Help: Trackpad Gestures",
        [
            "Scroll: Slide two fingers up or down to navigate web pages or documents.",
            "Smart Zoom: Double-tap with two fingers to zoom in or out of a webpage.",
            "Mission Control: Swipe up with three or four fingers to see all your open windows.",
            "Show Desktop: Spread your thumb and three fingers apart to reveal your desktop items.",
            "App Exposé: Swipe down with three or four fingers to see all windows of the app you are currently using.",
        ],
    ),
}

TITLE_MAP: Dict[str, str] = {k: v[0] for k, v in BUILTIN_MAC_GUIDES.items()}

OUT_OF_SCOPE_PATTERNS = [
    r"\bunscrew\b",
    r"\bthermal\s+paste\b",
    r"\bsolder",
    r"\breplace\b.*\b(battery|screen|motherboard|logic\s+board|hardware)\b",
    r"\bphysical\s+battery\b",
    r"\bhomebrew\b",
    r"\bbrew\s+install\b",
    r"\bdocker\b",
    r"\bkubernetes\b",
    r"\bwindows\s+11\b",
    r"\bbootcamp\b",
    r"\bbios\b",
    r"\blinux\b",
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "by", "can", "do",
    "for", "from", "get", "how", "i", "if", "in", "into", "is", "it", "its",
    "mac", "macbook", "macos", "me", "my", "of", "on", "or", "should", "so",
    "take", "that", "the", "their", "them", "there", "these", "this", "those",
    "to", "turn", "use", "using", "what", "when", "where", "which", "with",
    "without", "wont", "you", "your", "air", "help",
}

SYNONYM_EXPANSIONS: Dict[str, List[str]] = {
    "freeze": ["stops", "responding", "force", "quit", "option", "esc"],
    "freezes": ["stops", "responding", "force", "quit", "option", "esc"],
    "freezing": ["stops", "responding", "force", "quit", "option", "esc"],
    "frozen": ["stops", "responding", "force", "quit", "option", "esc"],
    "unresponsive": ["stops", "responding", "force", "quit", "option", "esc"],
    "hang": ["stops", "responding", "force", "quit"],
    "hangs": ["stops", "responding", "force", "quit"],
    "hung": ["stops", "responding", "force", "quit"],
    "stuck": ["stops", "responding", "force", "quit"],
    "preview": ["quick", "look", "spacebar"],
    "trash": ["delete", "command"],
    "remove": ["delete", "trash"],
    "directory": ["folder", "finder"],
    "capture": ["screenshot", "shift"],
    "snip": ["screenshot", "area"],
    "power": ["battery", "energy", "charging"],
    "drain": ["draining", "energy", "activity", "monitor", "battery"],
    "draining": ["energy", "activity", "monitor", "battery", "idle"],
    "upgrade": ["update", "updates", "backup", "time", "machine"],
    "patch": ["updates", "automatic", "security"],
    "zoom": ["smart", "double-tap", "trackpad", "fingers"],
    "windows": ["mission", "control", "expose", "swipe", "fingers"],
}


# ---------------------------------------------------------------------------
# Token Counter & Text Splitter
# ---------------------------------------------------------------------------
def count_tokens(text: str) -> int:
    """Count tokens using tiktoken when installed, else accurate word heuristic."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, int(round(len(text.split()) * 1.3)))


def split_text_recursive(text: str, chunk_size: int = 600, chunk_overlap: int = 90) -> List[str]:
    """Clean recursive splitter preserving bullet boundaries without heavy deps."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Split primarily on bullets or newlines first
    raw_units = [u.strip() for u in re.split(r"(?=\n•|\n-|\n\n)", text) if u.strip()]
    if len(raw_units) <= 1:
        raw_units = [u.strip() for u in text.split("\n") if u.strip()]

    chunks: List[str] = []
    current = ""
    for unit in raw_units:
        candidate = f"{current}\n{unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(unit) <= chunk_size:
                overlap_tail = current[-chunk_overlap:] if chunk_overlap > 0 and current else ""
                if overlap_tail and "\n" in overlap_tail:
                    overlap_tail = overlap_tail.split("\n", 1)[-1].strip()
                merged = f"{overlap_tail}\n{unit}".strip() if overlap_tail else unit
                current = merged if len(merged) <= chunk_size else unit
            else:
                # Character window fallback for oversized single blocks
                step = max(1, chunk_size - chunk_overlap)
                for i in range(0, len(unit), step):
                    seg = unit[i : i + chunk_size].strip()
                    if seg:
                        chunks.append(seg)
                current = ""
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# Document Loading (Relative `MacHelp/` + Uploaded PDFs + Built-in Fallback)
# ---------------------------------------------------------------------------
def load_corpus_pages(extra_pdfs: Optional[List[Tuple[str, bytes]]] = None) -> List[Dict[str, Any]]:
    """Load pages from relative `MacHelp/*.pdf`, uploaded PDFs, or built-in guides."""
    pages: List[Dict[str, Any]] = []
    loaded_filenames = set()

    try:
        from pypdf import PdfReader

        has_pypdf = True
    except Exception:
        has_pypdf = False

    if has_pypdf and MACHELP_DIR.exists():
        for pdf_path in sorted(MACHELP_DIR.glob("*.pdf")):
            try:
                reader = PdfReader(str(pdf_path))
                fname = pdf_path.name
                title = TITLE_MAP.get(fname, pdf_path.stem.replace("_", " ").title())
                for page_idx, page in enumerate(reader.pages, start=1):
                    raw_txt = (page.extract_text() or "").strip()
                    if raw_txt:
                        pages.append(
                            {
                                "doc_title": title,
                                "page": page_idx,
                                "file_name": fname,
                                "source_path": f"MacHelp/{fname}",
                                "text": raw_txt,
                            }
                        )
                loaded_filenames.add(fname)
            except Exception:
                continue

    # Ensure all 5 core Mac guides are always available even if pypdf or files missing
    for fname, (title, bullets) in BUILTIN_MAC_GUIDES.items():
        if fname not in loaded_filenames:
            body = title + "\n" + "\n".join(f"• {b}" for b in bullets)
            pages.append(
                {
                    "doc_title": title,
                    "page": 1,
                    "file_name": fname,
                    "source_path": f"MacHelp/{fname}",
                    "text": body,
                }
            )

    # Append any user-uploaded PDF files from the UI
    if has_pypdf and extra_pdfs:
        for fname, raw_bytes in extra_pdfs:
            try:
                reader = PdfReader(io.BytesIO(raw_bytes))
                clean_title = Path(fname).stem.replace("_", " ").replace("-", " ").title()
                for page_idx, page in enumerate(reader.pages, start=1):
                    raw_txt = (page.extract_text() or "").strip()
                    if raw_txt:
                        pages.append(
                            {
                                "doc_title": f"Uploaded Guide: {clean_title}",
                                "page": page_idx,
                                "file_name": fname,
                                "source_path": f"Uploaded/{fname}",
                                "text": raw_txt,
                            }
                        )
            except Exception:
                continue

    return pages


def build_chunks(
    pages: List[Dict[str, Any]], chunk_size: int = 600, overlap_pct: float = 0.15
) -> List[Dict[str, Any]]:
    """Split loaded pages into indexed chunks with metadata (`doc_title`, `page`, `chunk_id`)."""
    overlap_chars = int(chunk_size * overlap_pct)
    chunks: List[Dict[str, Any]] = []
    idx = 0
    for page in pages:
        prefix = Path(page["file_name"]).stem
        for piece in split_text_recursive(page["text"], chunk_size=chunk_size, chunk_overlap=overlap_chars):
            idx += 1
            chunks.append(
                {
                    "chunk_id": f"{prefix}_p{page['page']}_c{idx}",
                    "doc_title": page["doc_title"],
                    "page": page["page"],
                    "file_name": page["file_name"],
                    "source_path": page["source_path"],
                    "text": piece,
                }
            )
    return chunks


# ---------------------------------------------------------------------------
# Hybrid Semantic + Lexical Retriever (FAISS + SentenceTransformers / TF-IDF)
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9\+\-]+", text.lower())
    expanded: List[str] = []
    for tok in tokens:
        if tok in STOPWORDS or len(tok) < 2:
            continue
        expanded.append(tok)
        if tok in SYNONYM_EXPANSIONS:
            expanded.extend(SYNONYM_EXPANSIONS[tok])
    return expanded


class HybridFAISSIndex:
    """FAISS retriever combining dense embeddings (when available) with lexical BM25-style scoring."""

    def __init__(self, chunks: List[Dict[str, Any]], embedder: Optional[Any] = None):
        self.chunks = chunks
        self.embedder = embedder
        self.faiss_index = None
        self.backend_name = "Lexical + Subword Vectorizer"

        # Precompute lexical inverted stats for hybrid fusion & instant fallback
        self.doc_tokens = [_tokenize(c["doc_title"] + " " + c["text"]) for c in chunks]
        df_counts: Dict[str, int] = {}
        for toks in self.doc_tokens:
            for t in set(toks):
                df_counts[t] = df_counts.get(t, 0) + 1
        n_docs = max(1, len(chunks))
        self.idf = {t: math.log((n_docs + 1) / (df + 0.5)) + 1.0 for t, df in df_counts.items()}

        if embedder is not None and chunks:
            try:
                import faiss
                import numpy as np

                texts = [f"{c['doc_title']}\n{c['text']}" for c in chunks]
                vecs = np.asarray(embedder.encode(texts, normalize_embeddings=True), dtype="float32")
                index = faiss.IndexFlatIP(vecs.shape[1])
                index.add(vecs)
                self.faiss_index = index
                self.backend_name = "FAISS + all-MiniLM-L6-v2 (Hybrid)"
            except Exception:
                self.faiss_index = None

    def _lexical_scores(self, query: str) -> List[float]:
        q_toks = _tokenize(query)
        if not q_toks:
            return [0.0] * len(self.chunks)
        scores: List[float] = []
        max_possible = sum(self.idf.get(t, 1.0) for t in set(q_toks)) or 1.0
        for toks in self.doc_tokens:
            tok_set = set(toks)
            matched = sum(self.idf.get(t, 0.5) for t in set(q_toks) if t in tok_set)
            scores.append(min(1.0, matched / max_possible))
        return scores

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []

        lex_scores = self._lexical_scores(query)
        dense_scores = [0.0] * len(self.chunks)

        if self.faiss_index is not None and self.embedder is not None:
            try:
                import numpy as np

                q_vec = np.asarray(
                    self.embedder.encode([query], normalize_embeddings=True), dtype="float32"
                )
                sims, idxs = self.faiss_index.search(q_vec, len(self.chunks))
                for sim, doc_idx in zip(sims[0], idxs[0]):
                    if 0 <= doc_idx < len(self.chunks):
                        dense_scores[doc_idx] = float(max(0.0, sim))
            except Exception:
                pass

        combined: List[Tuple[float, int]] = []
        for i in range(len(self.chunks)):
            if self.faiss_index is not None:
                score = 0.68 * dense_scores[i] + 0.32 * lex_scores[i]
            else:
                score = lex_scores[i]
            combined.append((score, i))

        combined.sort(key=lambda x: x[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for score, idx in combined[:top_k]:
            item = dict(self.chunks[idx])
            item["score"] = round(score, 3)
            item["dense_score"] = round(dense_scores[idx], 3)
            item["lexical_score"] = round(lex_scores[idx], 3)
            results.append(item)
        return results


# ---------------------------------------------------------------------------
# Conversational Query Rewriting & Grounded Answer Synthesis
# ---------------------------------------------------------------------------
def resolve_conversational_query(question: str, chat_history: List[Dict[str, str]]) -> str:
    """Augment follow-up queries with prior user turn context when pronouns appear."""
    if not chat_history:
        return question
    q_low = question.lower()
    anaphora_cues = (
        "that app",
        "this app",
        "those apps",
        "quit it",
        "close it",
        "previous",
        "also",
        "its windows",
        "same",
        "what about",
        "more",
    )
    if any(cue in q_low for cue in anaphora_cues) or len(question.split()) <= 6:
        for msg in reversed(chat_history):
            if msg.get("role") == "user":
                return f"{question} (Prior topic: {msg.get('content', '')})"
    return question


def is_out_of_scope_query(question: str, retrieved: List[Dict[str, Any]]) -> bool:
    """Return True when the query asks for unsupported hardware/CLI tasks or low-confidence matches."""
    q_low = question.lower()
    if any(re.search(pat, q_low) for pat in OUT_OF_SCOPE_PATTERNS):
        return True
    if not retrieved:
        return True
    top_score = retrieved[0].get("score", 0.0)
    top_lex = retrieved[0].get("lexical_score", 0.0)
    if top_score < 0.20 and top_lex < 0.12:
        return True
    return False


def extract_best_bullets(question: str, retrieved: List[Dict[str, Any]], max_bullets: int = 3) -> List[Tuple[str, str]]:
    """Extract individual actionable tips paired with `[Doc Title#Page]` citations."""
    q_toks = set(_tokenize(question))
    scored_bullets: List[Tuple[float, str, str]] = []
    seen_texts = set()

    for rank, chunk in enumerate(retrieved):
        citation = f"[{chunk['doc_title']}#{chunk['page']}]"
        lines = [ln.strip(" •-\t") for ln in chunk["text"].splitlines() if ln.strip()]
        for ln in lines:
            # Skip pure header lines
            if ln == chunk["doc_title"] or len(ln) < 18:
                continue
            norm = re.sub(r"\s+", " ", ln).strip()
            if norm.lower() in seen_texts:
                continue
            seen_texts.add(norm.lower())
            b_toks = set(_tokenize(norm))
            overlap = len(q_toks & b_toks)
            rank_bonus = max(0.0, 0.4 - 0.12 * rank)
            score = overlap * 1.2 + chunk.get("score", 0.0) + rank_bonus
            scored_bullets.append((score, norm, citation))

    scored_bullets.sort(key=lambda x: x[0], reverse=True)
    selected = [(b, cit) for _, b, cit in scored_bullets[:max_bullets]]
    if not selected and retrieved:
        first = retrieved[0]
        snippet = re.sub(r"\s+", " ", first["text"]).strip()[:200]
        selected = [(snippet, f"[{first['doc_title']}#{first['page']}]")]
    return selected


def generate_grounded_local_answer(
    question: str,
    retrieved: List[Dict[str, Any]],
    prompt_mode: str = "P1 (Concise)",
    expanded_question: Optional[str] = None,
) -> str:
    """Deterministic zero-hallucination grounded generator (no external API key required)."""
    check_q = expanded_question or question
    if is_out_of_scope_query(check_q, retrieved):
        return (
            "I don't know based on the provided Mac Help guides. "
            "The knowledge pack covers macOS battery optimization, Finder file basics, "
            "keyboard shortcuts, software updates, and trackpad gestures, and does not contain "
            "instructions for this request."
        )

    bullets = extract_best_bullets(question, retrieved, max_bullets=3)
    if "P2" in prompt_mode:
        ev_lines = [f"- {txt} {cit}" for txt, cit in bullets[:2]]
        summary_parts = []
        citations_used = []
        for txt, cit in bullets[:2]:
            action = txt.split(":", 1)[-1].strip() if ":" in txt else txt
            summary_parts.append(action.rstrip("."))
            if cit not in citations_used:
                citations_used.append(cit)
        concise_ans = "; ".join(summary_parts) + ". " + " ".join(citations_used)
        return "Evidence:\n" + "\n".join(ev_lines) + f"\n\nAnswer: {concise_ans}"

    # P1 (Concise <= 120 tokens with [Title#Page] citations)
    parts = [f"{txt} {cit}" for txt, cit in bullets[:2]]
    return " ".join(parts)


def generate_llm_answer(
    question: str,
    retrieved: List[Dict[str, Any]],
    chat_history: List[Dict[str, str]],
    prompt_mode: str,
    api_key: str,
    base_url: Optional[str] = None,
    model_name: str = "gpt-3.5-turbo",
) -> str:
    """Call OpenAI / Vocareum Chat Completions when an API key is provided."""
    from openai import OpenAI

    context_str = "\n\n".join(
        f"[{c['doc_title']}#{c['page']}]\n{c['text']}" for c in retrieved
    )
    history_str = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-4:]
    ) or "None"

    if "P2" in prompt_mode:
        sys_prompt = (
            "You are a helpful macOS & MacBook Air assistant. Use ONLY the provided context.\n"
            "- Answer in <=120 tokens total.\n"
            "- Add citations like [title#page].\n"
            "- If the answer is not in the context, say you don't know.\n"
            "- Format strictly as:\nEvidence:\n- <snippet 1 [title#page]>\n- <snippet 2 [title#page]>\n"
            "Answer: <concise answer [title#page]>"
        )
    else:
        sys_prompt = (
            "You are a helpful macOS & MacBook Air assistant. Use ONLY the provided context.\n"
            "- Answer in <=120 tokens.\n"
            "- Add inline citations like [title#page].\n"
            "- If the context does not contain the answer, say you don't know."
        )

    user_prompt = (
        f"Prior Conversation:\n{history_str}\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {question}"
    )

    client_kwargs: Dict[str, Any] = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url

    client = OpenAI(**client_kwargs)
    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        max_tokens=160,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def get_configured_api_credentials(user_key: str = "") -> Tuple[str, Optional[str]]:
    """Safely resolve optional API key & base URL without crashing when secrets.toml is absent."""
    import streamlit as st

    key = user_key.strip()
    if not key:
        key = os.getenv("VOC_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        try:
            if "VOC_API_KEY" in st.secrets:
                key = str(st.secrets["VOC_API_KEY"]).strip()
            elif "OPENAI_API_KEY" in st.secrets:
                key = str(st.secrets["OPENAI_API_KEY"]).strip()
        except Exception:
            key = ""

    if key.startswith("voc-"):
        return key, "https://openai.vocareum.com/v1"
    return key, None


# ---------------------------------------------------------------------------
# Streamlit UI Application
# ---------------------------------------------------------------------------
def render_app() -> None:
    import pandas as pd
    import streamlit as st

    try:
        st_ver = tuple(int(p) for p in re.findall(r"\d+", st.__version__)[:2])
    except Exception:
        st_ver = (1, 40)
    stretch_kw: Dict[str, Any] = (
        {"width": "stretch"} if st_ver >= (1, 42) else {"use_container_width": True}
    )

    st.set_page_config(
        page_title="Mac Help Assistant — Conversational RAG",
        page_icon="💻",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Theme-adaptive CSS (works in both Light Mode and Dark Mode)
    st.markdown(
        """
        <style>
            .hero-banner {
                padding: 1.1rem 1.4rem;
                border-radius: 12px;
                border: 1px solid rgba(128, 128, 128, 0.22);
                background: linear-gradient(135deg, rgba(59,130,246,0.10), rgba(16,185,129,0.08));
                margin-bottom: 1rem;
            }
            .hero-title {
                font-size: 1.75rem;
                font-weight: 700;
                margin: 0 0 0.25rem 0;
            }
            .hero-sub {
                font-size: 0.96rem;
                opacity: 0.82;
                margin: 0;
            }
            .guide-card {
                padding: 1rem 1.15rem;
                border-radius: 10px;
                border: 1px solid rgba(128, 128, 128, 0.22);
                background-color: rgba(128, 128, 128, 0.05);
                margin-bottom: 0.75rem;
            }
            .meta-pill {
                display: inline-block;
                padding: 2px 9px;
                border-radius: 999px;
                font-size: 0.76rem;
                font-weight: 600;
                border: 1px solid rgba(59,130,246,0.35);
                background-color: rgba(59,130,246,0.12);
                margin-right: 6px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    @st.cache_resource(show_spinner="Loading dense embedding model (all-MiniLM-L6-v2)...")
    def load_embedding_model() -> Optional[Any]:
        try:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            return None

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_logs" not in st.session_state:
        st.session_state.session_logs = []
    if "uploaded_pdfs" not in st.session_state:
        st.session_state.uploaded_pdfs = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    # Sidebar Controls
    with st.sidebar:
        st.markdown("### 💻 Mac Help RAG Settings")
        st.caption("Ask anything about MacBook Air battery, Finder, shortcuts, updates, or gestures.")

        prompt_mode = st.radio(
            "Response Style (Prompt)",
            ["P1 (Concise ≤120 tokens)", "P2 (Evidence + Answer)"],
            index=0,
            help="P1 returns direct concise steps with [Title#Page] citations. P2 shows supporting Evidence bullets first.",
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            chunk_size = st.selectbox("Chunk Size", [600, 300, 1000], index=0)
        with col_c2:
            overlap_pct_label = st.selectbox("Overlap", ["20%", "15%", "10%"], index=0)
        overlap_pct = int(overlap_pct_label.rstrip("%")) / 100.0

        top_k = st.slider("Retrieved Chunks (Top-K)", min_value=1, max_value=5, value=3)

        use_dense = st.toggle(
            "Semantic Neural Embeddings (MiniLM)",
            value=True,
            help="Uses FAISS + all-MiniLM-L6-v2 hybrid retrieval. Disable for instant lexical mode.",
        )

        with st.expander("🔑 Optional OpenAI / Vocareum Key"):
            user_api_key = st.text_input(
                "API Key (optional)",
                type="password",
                placeholder="sk-... or voc-... (leave blank for built-in mode)",
                help="Works out-of-the-box without any API key! Provide an OpenAI or Vocareum key to enable live GPT generation.",
            )

        st.divider()
        if st.button("🧹 Clear Conversation Memory", **stretch_kw):
            st.session_state.messages = []
            st.rerun()

    # Build corpus & retriever
    embedder = load_embedding_model() if use_dense else None
    pages = load_corpus_pages(st.session_state.uploaded_pdfs)
    chunks = build_chunks(pages, chunk_size=chunk_size, overlap_pct=overlap_pct)
    retriever = HybridFAISSIndex(chunks, embedder=embedder)

    api_key, base_url = get_configured_api_credentials(user_api_key)
    gen_mode_label = "OpenAI / Vocareum LLM" if api_key else "Built-in Grounded RAG (No Key Needed)"

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🍎 MacBook Air &amp; macOS Help Assistant</div>
            <p class="hero-sub">
                Grounded Conversational RAG with inline citations, multi-turn memory, and out-of-scope guardrails.
                <br/>
                <span class="meta-pill">Retriever: {retriever.backend_name}</span>
                <span class="meta-pill">Generator: {gen_mode_label}</span>
                <span class="meta-pill">Indexed: {len(chunks)} chunks across {len(pages)} guide(s)</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_chat, tab_guides, tab_bench = st.tabs(
        [
            "💬 Ask Mac Help",
            "📚 Browse & Add Guides",
            "📊 RAG Benchmarks & Logs",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Conversational Mac Help Chat
    # -----------------------------------------------------------------------
    with tab_chat:
        st.markdown("##### ⚡ Quick Questions (Click to try)")
        starter_Row1 = st.columns(3)
        starters = [
            ("🔋 Save Battery Life", "What settings and habits help extend daily battery life on my MacBook Air?"),
            ("⌨️ Force Quit Frozen App", "What keyboard shortcut can I use if an app stops responding?"),
            ("📂 Preview & Organize Files", "How do I preview a file in Finder without opening an app and create a new folder?"),
            ("🖱️ Trackpad Window Gestures", "Which trackpad gestures show all open windows or reveal the desktop?"),
            ("🔄 Safe macOS Upgrade", "What backup precautions should I take before running a major macOS update?"),
            ("🛡️ Out-of-Scope Test", "How do I unscrew the bottom case and replace the physical battery hardware?"),
        ]
        for idx_s, (label, q_text) in enumerate(starters):
            col = starter_Row1[idx_s % 3] if idx_s < 3 else None
            if idx_s == 3:
                starter_Row2 = st.columns(3)
            target_col = starter_Row1[idx_s] if idx_s < 3 else starter_Row2[idx_s - 3]
            if target_col.button(label, key=f"starter_{idx_s}", **stretch_kw):
                st.session_state.pending_question = q_text

        st.divider()

        # Render existing chat history
        if not st.session_state.messages:
            st.info(
                "👋 Ask any macOS / MacBook Air question below, or click one of the quick buttons above! "
                "Follow-up questions (e.g., *'What if that app freezes?'*) automatically use conversation memory."
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("meta"):
                    meta = msg["meta"]
                    st.caption(
                        f"⏱️ `{meta['latency_s']}s` · 🔢 `{meta['tokens']} tokens` · "
                        f"📌 Citations: {', '.join(meta['citations']) if meta['citations'] else 'None (Boundary Refusal)'}"
                    )
                    with st.expander("🔍 View Retrieved Source Chunks"):
                        for ch in meta["chunks"]:
                            st.markdown(
                                f"**`{ch['chunk_id']}`** — *{ch['doc_title']}* (Page {ch['page']}) · "
                                f"Score: `{ch['score']}`\n\n> {ch['text']}"
                            )

        # Accept new input from chat box or starter button
        typed_query = st.chat_input("Ask a Mac help question (e.g., 'How do I take a screenshot of a selected area?')...")
        active_query = typed_query or st.session_state.pending_question
        if st.session_state.pending_question:
            st.session_state.pending_question = None

        if active_query:
            with st.chat_message("user"):
                st.markdown(active_query)

            t0 = time.perf_counter()
            prior_history = list(st.session_state.messages)
            expanded_q = resolve_conversational_query(active_query, prior_history)
            retrieved_chunks = retriever.search(expanded_q, top_k=top_k)

            used_llm = False
            if api_key and not is_out_of_scope_query(expanded_q, retrieved_chunks):
                try:
                    answer_text = generate_llm_answer(
                        question=active_query,
                        retrieved=retrieved_chunks,
                        chat_history=prior_history,
                        prompt_mode=prompt_mode,
                        api_key=api_key,
                        base_url=base_url,
                    )
                    used_llm = True
                except Exception:
                    answer_text = generate_grounded_local_answer(
                        active_query, retrieved_chunks, prompt_mode=prompt_mode, expanded_question=expanded_q
                    )
            else:
                answer_text = generate_grounded_local_answer(
                    active_query, retrieved_chunks, prompt_mode=prompt_mode, expanded_question=expanded_q
                )

            latency_s = round(time.perf_counter() - t0, 3)
            tok_cnt = count_tokens(answer_text)
            refused = is_out_of_scope_query(expanded_q, retrieved_chunks) or (
                "don't know" in answer_text.lower() or "do not have enough" in answer_text.lower()
            )
            citations_list = (
                []
                if refused
                else list(dict.fromkeys(f"[{c['doc_title']}#{c['page']}]" for c in retrieved_chunks[:2]))
            )

            meta_payload = {
                "latency_s": latency_s,
                "tokens": tok_cnt,
                "citations": citations_list,
                "chunks": retrieved_chunks,
                "engine": "LLM" if used_llm else "Grounded Local",
            }

            st.session_state.messages.append({"role": "user", "content": active_query})
            st.session_state.messages.append(
                {"role": "assistant", "content": answer_text, "meta": meta_payload}
            )
            st.session_state.session_logs.append(
                {
                    "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
                    "prompt_mode": "P2" if "P2" in prompt_mode else "P1",
                    "chunk_size": chunk_size,
                    "overlap": overlap_pct_label,
                    "question": active_query,
                    "answer": answer_text,
                    "citations": " | ".join(citations_list) if citations_list else "Refusal",
                    "tokens": tok_cnt,
                    "latency_s": latency_s,
                }
            )

            with st.chat_message("assistant"):
                st.markdown(answer_text)
                st.caption(
                    f"⏱️ `{latency_s}s` · 🔢 `{tok_cnt} tokens` · "
                    f"📌 Citations: {', '.join(citations_list) if citations_list else 'None (Boundary Refusal)'}"
                )
                with st.expander("🔍 View Retrieved Source Chunks"):
                    for ch in retrieved_chunks:
                        st.markdown(
                            f"**`{ch['chunk_id']}`** — *{ch['doc_title']}* (Page {ch['page']}) · "
                            f"Score: `{ch['score']}`\n\n> {ch['text']}"
                        )

    # -----------------------------------------------------------------------
    # TAB 2: Browse Mac Guides & Upload Custom PDFs
    # -----------------------------------------------------------------------
    with tab_guides:
        col_g1, col_g2 = st.columns([2, 1])
        with col_g1:
            st.markdown("#### 📖 Included MacBook Air Quick Reference Guides")
            search_filter = st.text_input("Filter topics by keyword...", placeholder="e.g., screenshot, battery, zoom, backup")
            for fname, (title, bullets) in BUILTIN_MAC_GUIDES.items():
                matching_bullets = [
                    b for b in bullets
                    if not search_filter.strip()
                    or search_filter.lower() in b.lower()
                    or search_filter.lower() in title.lower()
                ]
                if not matching_bullets:
                    continue
                st.markdown(f"<div class='guide-card'><strong>{title}</strong> <small>({fname})</small>", unsafe_allow_html=True)
                for b in matching_bullets:
                    st.markdown(f"- {b}")
                pdf_file_path = MACHELP_DIR / fname
                if pdf_file_path.exists():
                    st.download_button(
                        label=f"⬇️ Download {fname}",
                        data=pdf_file_path.read_bytes(),
                        file_name=fname,
                        mime="application/pdf",
                        key=f"dl_{fname}",
                    )
                st.markdown("</div>", unsafe_allow_html=True)

        with col_g2:
            st.markdown("#### ➕ Upload Additional Mac PDFs")
            st.caption("Drop any custom macOS user manual or support PDF to index it immediately for Q&A.")
            uploaded_files = st.file_uploader(
                "Upload PDF guide(s)", type=["pdf"], accept_multiple_files=True
            )
            if uploaded_files:
                new_uploads = [(uf.name, uf.getvalue()) for uf in uploaded_files]
                if new_uploads != st.session_state.uploaded_pdfs:
                    st.session_state.uploaded_pdfs = new_uploads
                    st.success(f"Indexed {len(new_uploads)} custom PDF file(s)! Switch to 'Ask Mac Help' to query them.")

    # -----------------------------------------------------------------------
    # TAB 3: Evaluation Benchmarks & Live Telemetry
    # -----------------------------------------------------------------------
    with tab_bench:
        st.markdown("#### 🏆 Live Session Query Telemetry")
        if st.session_state.session_logs:
            df_live = pd.DataFrame(st.session_state.session_logs)
            st.dataframe(df_live, **stretch_kw)
            st.download_button(
                "⬇️ Download Session Telemetry (CSV)",
                data=df_live.to_csv(index=False).encode("utf-8"),
                file_name="mac_help_session_logs.csv",
                mime="text/csv",
            )
        else:
            st.caption("No live queries asked in this session yet. Try asking a question in the Chat tab!")

        st.divider()
        col_b1, col_b2 = st.columns(2)
        rubric_csv = RESULTS_DIR / "rag_evaluation_rubric_scores.csv"
        logs_csv = RESULTS_DIR / "rag_experiments_log.csv"

        with col_b1:
            st.markdown("#### 📋 10-Query Benchmark Rubric (0–2 Scale)")
            if rubric_csv.exists():
                st.dataframe(pd.read_csv(rubric_csv), **stretch_kw)
            else:
                st.info("No pre-saved rubric CSV found in `Results/`.")

        with col_b2:
            st.markdown("#### 🧪 Logged OFAT Experiment Runs")
            if logs_csv.exists():
                st.dataframe(pd.read_csv(logs_csv), **stretch_kw)
            else:
                st.info("No pre-saved experiment log CSV found in `Results/`.")


if __name__ == "__main__":
    if _is_running_in_streamlit():
        render_app()
    else:
        # Support launching directly via `python app.py` in containers/servers:
        # binds to 0.0.0.0 and dynamic $PORT (defaulting to 8501) in headless mode.
        port = os.environ.get("PORT", "8501")
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            "--server.address=0.0.0.0",
            f"--server.port={port}",
            "--server.headless=true",
        ]
        os.execvp(sys.executable, cmd)
