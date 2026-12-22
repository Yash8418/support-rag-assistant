"""In-memory vector store: embeds every chunk once, then ranks chunks by cosine similarity."""
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder, HybridTfidfEmbedder


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        if not chunks:
            raise ValueError("knowledge base is empty")
        self.chunks = chunks
        self.embedder = embedder or HybridTfidfEmbedder()
        # Title and section are included so a question like "API rate limit" matches the heading too.
        texts = [f"{c.doc_title}. {c.section}. {c.text}" for c in chunks]
        self.embedder.fit(texts)
        self.matrix = self.embedder.embed(texts)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        scores = self.matrix @ self.embedder.embed([query])[0]
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]
