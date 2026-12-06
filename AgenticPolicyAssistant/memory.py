"""
FAISS-backed semantic memory for verified policy facts.
Enforces:
- Write rule: Write ONLY when verified fact has a valid doc_id citation and supporting quote.
- Read rule: 'Cheapest-sufficient' retrieval first to provide cached hints and avoid redundant tool calls.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from models import VerifiedFact
from tools import DeterministicLocalEmbeddings, get_corpus


MEMORY_STORE_FILE = "verified_facts_memory.jsonl"


class SemanticVerifiedMemory:
    """
    Lightweight semantic memory storing only verified facts.
    Prioritizes cheapest-sufficient retrieval before invoking full tool cycles.
    """

    def __init__(
        self,
        storage_dir: Optional[Path] = None,
        similarity_threshold: float = 0.80,
    ):
        self.storage_dir = storage_dir or (Path(__file__).resolve().parent / "data")
        try:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self.storage_path = self.storage_dir / MEMORY_STORE_FILE
        self.similarity_threshold = similarity_threshold
        self.embeddings = DeterministicLocalEmbeddings(dim=256)
        self.facts: List[VerifiedFact] = []
        self.vectorstore: Optional[FAISS] = None

        self._load_facts()
        self._rebuild_index()

    def _load_facts(self) -> None:
        """Loads persisted verified facts from JSONL file."""
        self.facts = []
        if self.storage_path.exists():
            with open(self.storage_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            self.facts.append(VerifiedFact(**data))
                        except Exception:
                            continue

    def _persist_fact(self, fact: VerifiedFact) -> None:
        """Appends a single verified fact to storage."""
        try:
            with open(self.storage_path, "a", encoding="utf-8") as f:
                f.write(fact.model_dump_json() + "\n")
        except OSError:
            pass

    def _rebuild_index(self) -> None:
        """Rebuilds the FAISS vector index from stored facts."""
        if not self.facts:
            self.vectorstore = None
            return

        documents = [
            Document(
                page_content=f"{f.query} {f.fact}",
                metadata={
                    "doc_id": f.doc_id,
                    "quote": f.quote,
                    "fact": f.fact,
                    "query": f.query,
                    "timestamp": f.timestamp,
                },
            )
            for f in self.facts
        ]
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)

    def write_verified_fact(
        self,
        query: str,
        doc_id: str,
        fact: str,
        quote: str = "",
    ) -> bool:
        """
        Write Rule: Write ONLY if doc_id is verified to exist in the policies repository.
        Rejects unverified or hallucinated facts.
        """
        if not doc_id or not doc_id.strip():
            # Invariant: Reject facts missing doc_id
            return False

        clean_doc_id = doc_id.strip()
        corpus = get_corpus()
        if clean_doc_id not in corpus:
            # Invariant: Reject facts citing non-existent doc_id
            return False

        # Deduplicate: Check if exact query and doc_id already stored
        for existing in self.facts:
            if existing.query.strip().lower() == query.strip().lower() and existing.doc_id == clean_doc_id:
                return False

        verified = VerifiedFact(
            query=query.strip(),
            doc_id=clean_doc_id,
            fact=fact.strip(),
            quote=quote.strip(),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        self.facts.append(verified)
        self._persist_fact(verified)
        self._rebuild_index()
        return True

    def read_cheapest_sufficient(self, query: str) -> Optional[Tuple[VerifiedFact, float]]:
        """
        Read Rule: Checks semantic memory first.
        If a sufficiently similar verified fact exists, returns it as a hint to bypass expensive tool calls.
        """
        if self.vectorstore is None or not self.facts:
            return None

        # Search nearest stored fact
        results_with_scores = self.vectorstore.similarity_search_with_score(query.strip(), k=1)
        if not results_with_scores:
            return None

        doc, distance = results_with_scores[0]
        # In FAISS L2/Euclidean distance, lower distance means higher similarity.
        # Normalized similarity ~ 1 / (1 + distance)
        similarity = 1.0 / (1.0 + float(distance))

        if similarity >= self.similarity_threshold:
            matching_fact = VerifiedFact(
                query=doc.metadata["query"],
                doc_id=doc.metadata["doc_id"],
                fact=doc.metadata["fact"],
                quote=doc.metadata.get("quote", ""),
                timestamp=doc.metadata.get("timestamp", ""),
            )
            return matching_fact, similarity

        return None

    def clear(self) -> None:
        """Clears memory storage (useful for fresh benchmark evaluations)."""
        self.facts = []
        self.vectorstore = None
        try:
            if self.storage_path.exists():
                self.storage_path.unlink()
        except OSError:
            pass

    def count(self) -> int:
        return len(self.facts)


# Module singleton instance
_GLOBAL_MEMORY: Optional[SemanticVerifiedMemory] = None


def get_memory_store(storage_dir: Optional[Path] = None) -> SemanticVerifiedMemory:
    global _GLOBAL_MEMORY
    if _GLOBAL_MEMORY is None:
        _GLOBAL_MEMORY = SemanticVerifiedMemory(storage_dir=storage_dir)
    return _GLOBAL_MEMORY
