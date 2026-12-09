"""
Tool implementations for Agentic Policy Assistant:
- policy_search(query, k): Semantic search over policies using FAISS retriever.
- read_policy(doc_id): Returns full text of a policy; raises PolicyNotFoundError if missing.
- calculator(expression): Safe mathematical evaluator with protected division and injection prevention.
"""

import ast
import json
import operator
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import StructuredTool

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None

try:
    from langchain_openai import OpenAIEmbeddings
except ImportError:
    OpenAIEmbeddings = None


class FAISS:
    """Lightweight FAISS IndexFlatL2 vector store without langchain-community bloat."""

    def __init__(self, documents: List[Document], embeddings: Embeddings, vectors: np.ndarray):
        self.documents = documents
        self.embeddings = embeddings
        self.vectors = vectors
        self.index = None
        if faiss is not None and len(vectors) > 0:
            self.index = faiss.IndexFlatL2(vectors.shape[1])
            self.index.add(vectors)

    @classmethod
    def from_documents(cls, documents: List[Document], embedding: Embeddings) -> "FAISS":
        texts = [d.page_content for d in documents]
        raw_vecs = embedding.embed_documents(texts) if texts else []
        arr = np.asarray(raw_vecs, dtype=np.float32) if raw_vecs else np.zeros((0, 1), dtype=np.float32)
        return cls(documents=documents, embeddings=embedding, vectors=arr)

    def similarity_search_with_score(self, query: str, k: int = 3) -> List[Tuple[Document, float]]:
        if not self.documents:
            return []
        top_k = min(max(1, k), len(self.documents))
        q_vec = np.asarray([self.embeddings.embed_query(query)], dtype=np.float32)
        if self.index is not None:
            distances, indices = self.index.search(q_vec, top_k)
            return [
                (self.documents[int(idx)], float(dist))
                for dist, idx in zip(distances[0], indices[0])
                if 0 <= int(idx) < len(self.documents)
            ]
        diffs = self.vectors - q_vec
        sq_dists = np.sum(diffs * diffs, axis=1)
        order = np.argsort(sq_dists)[:top_k]
        return [(self.documents[int(idx)], float(sq_dists[int(idx)])) for idx in order]

    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        return [doc for doc, _ in self.similarity_search_with_score(query, k=k)]

from models import (
    CalculationError,
    CalculatorInput,
    PolicyAssistantError,
    PolicyDocument,
    PolicyNotFoundError,
    PolicySearchInput,
    ReadPolicyInput,
)

load_dotenv()


# =====================================================================
# Callable StructuredTool Wrapper
# =====================================================================

class CallableStructuredTool(StructuredTool):
    """StructuredTool that can also be called directly as a regular Python function."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.func is not None:
            return self.func(*args, **kwargs)
        return self.invoke(kwargs)


# =====================================================================
# Deterministic Local Embeddings (Zero External API Dependency)
# =====================================================================

class DeterministicLocalEmbeddings(Embeddings):
    """
    Lightweight deterministic token-hash embeddings.
    Enables fully local FAISS retrieval without external API calls or network dependencies.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)

    def _embed_text(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = [token.strip(",.()$:-;!?/").lower() for token in text.split()]
        tokens = [t for t in tokens if len(t) > 1]
        for token in tokens:
            # Deterministic hash mapping
            h = 0
            for char in token:
                h = (h * 31 + ord(char)) % self.dim
            vec[h] += 1.0

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()


# =====================================================================
# Corpus Loading and Vector Store Indexing
# =====================================================================

def find_data_file(filename: str = "policies.jsonl") -> Path:
    """Resolve policies.jsonl across common execution directories."""
    candidates = [
        Path.cwd() / "data" / filename,
        Path.cwd() / "agentic-policy-assistant" / "data" / filename,
        Path(__file__).resolve().parent / "data" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {filename}. Searched: {[str(c) for c in candidates]}"
    )


def load_policies_corpus(data_path: Optional[Union[str, Path]] = None) -> Dict[str, PolicyDocument]:
    """Load policy documents into a dictionary keyed by doc_id."""
    path = Path(data_path) if data_path else find_data_file("policies.jsonl")
    corpus: Dict[str, PolicyDocument] = {}

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                doc = PolicyDocument(**record)
                corpus[doc.doc_id] = doc
            except Exception as e:
                raise ValueError(f"Invalid record at line {line_num} in {path}: {e}")

    return corpus


# Module-level cached corpus and retriever
_CORPUS_CACHE: Optional[Dict[str, PolicyDocument]] = None
_VECTORSTORE_CACHE: Optional[FAISS] = None


def get_corpus(data_path: Optional[Union[str, Path]] = None, reload: bool = False) -> Dict[str, PolicyDocument]:
    global _CORPUS_CACHE
    if _CORPUS_CACHE is None or reload:
        _CORPUS_CACHE = load_policies_corpus(data_path)
    return _CORPUS_CACHE


def get_embedding_provider(force_local: bool = False) -> Embeddings:
    """Select embedding model: OpenAI if API key exists, otherwise DeterministicLocalEmbeddings."""
    if not force_local and os.getenv("OPENAI_API_KEY") and OpenAIEmbeddings is not None:
        try:
            return OpenAIEmbeddings(model="text-embedding-3-small")
        except Exception:
            return DeterministicLocalEmbeddings()
    return DeterministicLocalEmbeddings()


def build_faiss_vectorstore(
    data_path: Optional[Union[str, Path]] = None,
    embeddings: Optional[Embeddings] = None,
    force_reload: bool = False,
) -> FAISS:
    """Index policy corpus into a FAISS vector store."""
    global _VECTORSTORE_CACHE
    if _VECTORSTORE_CACHE is not None and not force_reload:
        return _VECTORSTORE_CACHE

    corpus = get_corpus(data_path=data_path, reload=force_reload)
    embedding_fn = embeddings or get_embedding_provider()

    documents = [
        Document(
            page_content=doc.text,
            metadata={"doc_id": doc.doc_id, "date": doc.date},
        )
        for doc in corpus.values()
    ]

    vectorstore = FAISS.from_documents(documents, embedding_fn)
    _VECTORSTORE_CACHE = vectorstore
    return vectorstore


# =====================================================================
# Tool 1: policy_search
# =====================================================================

def policy_search_func(
    query: str,
    k: int = 3,
    data_path: Optional[Union[str, Path]] = None,
    embeddings: Optional[Embeddings] = None,
) -> str:
    """
    Search the policy repository using FAISS semantic retrieval.

    Args:
        query: Search keywords or inquiry.
        k: Maximum number of relevant policy excerpts to retrieve.
        data_path: Optional custom path to policies.jsonl.
        embeddings: Optional custom embeddings provider.

    Returns:
        Formatted string containing matched policy documents.
    """
    if not query or not query.strip():
        return "No search query provided."

    vectorstore = build_faiss_vectorstore(data_path=data_path, embeddings=embeddings)
    results = vectorstore.similarity_search(query.strip(), k=k)

    if not results:
        return f"No relevant policies found matching query: '{query}'."

    output_lines = [f"Found {len(results)} matching policy document(s):"]
    for i, doc in enumerate(results, 1):
        doc_id = doc.metadata.get("doc_id", "unknown")
        date = doc.metadata.get("date", "unknown")
        output_lines.append(f"\n[{i}] Document ID: {doc_id} (Effective: {date})")
        output_lines.append(f"Content: {doc.page_content}")

    return "\n".join(output_lines)


policy_search_raw = StructuredTool.from_function(
    func=policy_search_func,
    name="policy_search",
    description="Search company policies by topic, keyword, or query using FAISS semantic search. Returns doc_id and matching excerpts.",
    args_schema=PolicySearchInput,
)
policy_search_raw.__class__ = CallableStructuredTool
policy_search = policy_search_raw


# =====================================================================
# Tool 2: read_policy
# =====================================================================

def read_policy_func(
    doc_id: str,
    data_path: Optional[Union[str, Path]] = None,
) -> str:
    """
    Retrieve the complete text of a policy by its unique doc_id.

    Args:
        doc_id: Unique policy identifier (e.g. 'travel_expense_policy').
        data_path: Optional custom path to policies.jsonl.

    Returns:
        Full text string of the policy.

    Raises:
        PolicyNotFoundError: If doc_id does not exist in the corpus.
    """
    corpus = get_corpus(data_path=data_path)
    clean_id = doc_id.strip()

    if clean_id not in corpus:
        raise PolicyNotFoundError(doc_id=clean_id)

    policy = corpus[clean_id]
    return f"Policy ID: {policy.doc_id}\nEffective Date: {policy.date}\nFull Text:\n{policy.text}"


read_policy_raw = StructuredTool.from_function(
    func=read_policy_func,
    name="read_policy",
    description="Retrieve the full text of a specific policy by its exact doc_id (e.g. 'travel_expense_policy'). Raises a typed error if the document is missing.",
    args_schema=ReadPolicyInput,
)
read_policy_raw.__class__ = CallableStructuredTool
read_policy = read_policy_raw


# =====================================================================
# Tool 3: calculator
# =====================================================================

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_ast(node: ast.AST, original_expr: str) -> Union[int, float]:
    """Recursively evaluates an AST node containing safe mathematical operators only."""
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body, original_expr)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        operand = _safe_eval_ast(node.operand, original_expr)
        op_fn = _ALLOWED_OPERATORS[type(node.op)]
        return op_fn(operand)

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left = _safe_eval_ast(node.left, original_expr)
        right = _safe_eval_ast(node.right, original_expr)

        # Protected division / modulo check
        if type(node.op) in (ast.Div, ast.FloorDiv, ast.Mod):
            if right == 0:
                raise CalculationError(
                    expression=original_expr,
                    reason="Division by zero is undefined.",
                )

        op_fn = _ALLOWED_OPERATORS[type(node.op)]
        return op_fn(left, right)

    raise CalculationError(
        expression=original_expr,
        reason=f"Disallowed expression node '{node.__class__.__name__}'. Only basic arithmetic operations (+, -, *, /, //, %, **) and numbers are permitted.",
    )


def calculator_func(expression: str) -> str:
    """
    Safely evaluate an arithmetic expression.

    Args:
        expression: Mathematical expression string (e.g., '75 * 5', '(1200 - 300) / 4').

    Returns:
        Formatted result string.

    Raises:
        CalculationError: On division by zero, syntax errors, or disallowed constructs.
    """
    if not expression or not expression.strip():
        raise CalculationError(expression=expression, reason="Empty expression provided.")

    clean_expr = expression.strip()
    try:
        parsed = ast.parse(clean_expr, mode="eval")
        result = _safe_eval_ast(parsed, clean_expr)
    except SyntaxError as e:
        raise CalculationError(
            expression=clean_expr,
            reason=f"Syntax error in mathematical expression: {e.msg}",
        )

    # Format cleanly (avoid .0 for clean integers)
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


calculator_raw = StructuredTool.from_function(
    func=calculator_func,
    name="calculator",
    description="Perform safe mathematical calculations (addition, subtraction, multiplication, safe division). Protects against division by zero and unauthorized code injection.",
    args_schema=CalculatorInput,
)
calculator_raw.__class__ = CallableStructuredTool
calculator = calculator_raw


# =====================================================================
# Exported Tool List
# =====================================================================

ALL_TOOLS = [policy_search, read_policy, calculator]
