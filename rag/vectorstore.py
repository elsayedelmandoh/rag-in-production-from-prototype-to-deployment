"""Chunking, indexes and retrieval strategies (notebooks 01 and 04).

Three retrievers sit behind one interface:

* ``vector``  - FAISS over Gemini embeddings, the baseline from notebook 01
* ``bm25``    - lexical ranking, which wins on exact tokens such as grade names
                and CAS numbers
* ``hybrid``  - weighted reciprocal-rank fusion of the two, the default

Every retriever returns ``(Document, score)`` pairs so the evaluation harness can
score rank quality, not just the final answer.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from rag.models import invoke_text

RRF_K = 60


def chunk_documents(documents: Sequence[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Document]:
    """Split section documents into retrievable chunks, keeping their metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(list(documents))
    # Contextual chunk header: a section body never repeats which product it
    # belongs to, so without this every grade in the corpus looks identical to
    # both retrievers. Measured in docs/results.md: it is what lets a question
    # naming a grade find that grade's section.
    for chunk in chunks:
        header = (
            f"[{chunk.metadata.get('product_name', '?')} | "
            f"Section {chunk.metadata.get('section_number', '?')}: "
            f"{chunk.metadata.get('section_title', '?')}]"
        )
        if not chunk.page_content.startswith(header):
            chunk.page_content = f"{header}\n{chunk.page_content}"
    return chunks


def build_vectorstore(chunks: Sequence[Document], embeddings) -> FAISS:
    return FAISS.from_documents(list(chunks), embeddings)


def save_vectorstore(store: FAISS, path: str | Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))


def load_vectorstore(path: str | Path, embeddings) -> FAISS:
    return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Lexical index over the same chunks as the vector store."""

    def __init__(self, chunks: Sequence[Document]):
        self.chunks = list(chunks)
        self._tokens = [_tokenize(c.page_content) for c in self.chunks]
        self._bm25 = BM25Okapi(self._tokens)

    def search(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        scores = self._bm25.get_scores(_tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


class Retriever:
    """One interface for vector, BM25 and hybrid retrieval."""

    def __init__(
        self,
        kind: str,
        chunks: Sequence[Document],
        vector_store: FAISS,
        k: int = 3,
        bm25_weight: float = 0.3,
        vector_weight: float = 0.7,
    ):
        if kind not in ("vector", "bm25", "hybrid"):
            raise ValueError(f"unknown retriever kind: {kind}")
        self.kind = kind
        self.chunks = list(chunks)
        self.vector_store = vector_store
        self.k = k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self._bm25 = BM25Index(self.chunks) if kind in ("bm25", "hybrid") else None

    # -- internals -------------------------------------------------------- #
    def _vector(self, query: str, k: int) -> list[tuple[Document, float]]:
        pairs = self.vector_store.similarity_search_with_score(query, k=k)
        # FAISS returns L2 distance (lower is better); convert to a similarity.
        return [(doc, 1.0 / (1.0 + float(dist))) for doc, dist in pairs]

    def _bm25_pairs(self, query: str, k: int) -> list[tuple[Document, float]]:
        assert self._bm25 is not None
        return self._bm25.search(query, k=k)

    def search(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        k = k or self.k
        if self.kind == "vector":
            return self._vector(query, k)
        if self.kind == "bm25":
            return self._bm25_pairs(query, k)
        # hybrid: weighted reciprocal-rank fusion
        pool = max(k * 4, 10)
        fused: dict[int, float] = {}
        for weight, pairs in (
            (self.bm25_weight, self._bm25_pairs(query, pool)),
            (self.vector_weight, self._vector(query, pool)),
        ):
            if weight <= 0:
                continue
            for rank, (doc, _score) in enumerate(pairs):
                key = id(doc)
                fused[key] = fused.get(key, 0.0) + weight * (1.0 / (RRF_K + rank + 1))
                self._remember(doc)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(self._by_id[key], score) for key, score in ranked]

    def _remember(self, doc: Document) -> None:
        if not hasattr(self, "_pool"):
            self._pool = {}
            self._by_id = {}
        self._pool[id(doc)] = doc
        self._by_id[id(doc)] = doc

    def invoke(self, query: str) -> list[Document]:
        """LangChain-style entry point used by the graphs."""
        return [doc for doc, _ in self.search(query)]


def create_retriever(
    kind: str,
    chunks: Sequence[Document],
    vector_store: FAISS,
    k: int = 3,
    bm25_weight: float = 0.3,
    vector_weight: float = 0.7,
) -> Retriever:
    return Retriever(kind, chunks, vector_store, k=k, bm25_weight=bm25_weight, vector_weight=vector_weight)


def rerank_results(query: str, docs: Sequence[Document], llm, top_n: int = 3) -> list[tuple[Document, int]]:
    """Re-order candidates by asking the model for a 1-10 relevance score (notebook 04)."""
    scored: list[tuple[Document, int]] = []
    for doc in docs:
        prompt = (
            "Rate the relevance of this document to the query on a scale of 1-10.\n\n"
            f"Query: {query}\n\n"
            f"Document: {doc.page_content[:500]}\n\n"
            "Respond with ONLY a single number from 1 to 10."
        )
        reply = invoke_text(llm, prompt)
        match = re.search(r"\b(10|[1-9])\b", reply)
        scored.append((doc, int(match.group(1)) if match else 5))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_n]
