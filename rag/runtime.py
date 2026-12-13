"""Loading the pieces a run needs: corpus, chunks, embeddings, FAISS index."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag.config import INDEX_DIR, settings
from rag.data_loader import get_documents
from rag.models import get_embeddings
from rag.vectorstore import build_vectorstore, chunk_documents, load_vectorstore, save_vectorstore


@dataclass
class Assets:
    documents: list[Document]
    chunks: list[Document]
    store: FAISS
    embeddings: object
    chunk_size: int
    chunk_overlap: int


def load_assets(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    rebuild: bool = False,
    embed: bool = True,
) -> Assets:
    """Load corpus, chunks and index.

    ``embed=False`` skips the vector store entirely, for measurements that only
    need lexical retrieval and must not spend embedding quota.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    documents = get_documents()
    chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not embed:
        return Assets(documents, chunks, None, None, chunk_size, chunk_overlap)  # type: ignore[arg-type]
    embeddings = get_embeddings()
    path = Path(INDEX_DIR) / f"cs{chunk_size}_ov{chunk_overlap}"
    if path.exists() and not rebuild:
        store = load_vectorstore(path, embeddings)
    else:
        store = build_vectorstore(chunks, embeddings)
        save_vectorstore(store, path)
    return Assets(documents, chunks, store, embeddings, chunk_size, chunk_overlap)
