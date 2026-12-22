"""Embedding models behind one small interface, so the retriever does not care which is used.

Both classes run fully offline (fast, free, deterministic in tests). HybridTfidfEmbedder is the default.
Swapping in a neural embedding model only means writing another class with fit() and embed().
"""
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    def __init__(self) -> None:
        # Word unigrams + bigrams, and sublinear term frequency so repeated words do not dominate.
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")

    def fit(self, texts: list[str]) -> None:
        self._vectorizer.fit(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._vectorizer.transform(texts).toarray()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)  # unit length, so dot product = cosine


class HybridTfidfEmbedder:
    """Word TF-IDF plus character n-gram TF-IDF.

    Character n-grams (3 to 5 letters inside words) match word variants such as
    "cancel" / "cancellations" or "sync" / "syncing" that plain word matching misses.
    """

    def __init__(self, char_weight: float = 0.5) -> None:
        self.char_weight = char_weight
        self._word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    def fit(self, texts: list[str]) -> None:
        self._word.fit(texts)
        self._char.fit(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        def unit(m: np.ndarray) -> np.ndarray:
            n = np.linalg.norm(m, axis=1, keepdims=True)
            return m / np.where(n == 0, 1, n)

        word = unit(self._word.transform(texts).toarray()) * (1 - self.char_weight) ** 0.5
        char = unit(self._char.transform(texts).toarray()) * self.char_weight ** 0.5
        return np.hstack([word, char])  # still unit length, so dot product = weighted cosine
