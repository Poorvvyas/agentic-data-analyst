"""Chroma vector store: dataset and column descriptions plus past useful queries.

The agent searches here first so it picks the right dataset and columns
instead of guessing.
"""
from __future__ import annotations

import hashlib

import chromadb

from src.config import settings

_collection = None


def _col():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=settings.chroma_dir)
        _collection = client.get_or_create_collection("knowledge", metadata={"hnsw:space": "cosine"})
    return _collection


def add_dataset_doc(name: str, description: str, columns: list[dict]) -> None:
    col = _col()
    cols = ", ".join(f"{c['name']} ({c.get('dtype', '?')})" for c in columns)
    col.upsert(
        ids=[f"dataset:{name}"],
        documents=[f"Dataset {name}. {description} Columns: {cols}"],
        metadatas=[{"kind": "dataset", "dataset": name}],
    )
    for c in columns:
        text = f"Column {c['name']} of dataset {name}, type {c.get('dtype', '?')}. {c.get('description', '')}"
        col.upsert(
            ids=[f"column:{name}.{c['name']}"],
            documents=[text],
            metadatas=[{"kind": "column", "dataset": name, "column": c["name"]}],
        )


def add_query_note(question: str, dataset: str, tool: str, code: str) -> None:
    """Remember a query that produced a verified answer, for reuse on similar questions."""
    key = hashlib.sha1(f"{dataset}|{question}".encode()).hexdigest()[:16]
    _col().upsert(
        ids=[f"query:{key}"],
        documents=[question],
        metadatas=[{"kind": "query", "dataset": dataset, "tool": tool, "code": code[:2000]}],
    )


def search(query: str, k: int = 5, kind: str | None = None) -> list[dict]:
    col = _col()
    total = col.count()
    if total == 0:
        return []
    res = col.query(
        query_texts=[query],
        n_results=min(k, total),
        where={"kind": kind} if kind else None,
    )
    out = []
    for i, doc_id in enumerate(res["ids"][0]):
        out.append(
            {
                "id": doc_id,
                "text": res["documents"][0][i],
                "meta": res["metadatas"][0][i],
                "distance": res["distances"][0][i] if res.get("distances") else None,
            }
        )
    return out
