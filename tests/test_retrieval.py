import numpy as np
import pytest

from app.chunking import Chunk
from app.embeddings import HybridTfidfEmbedder, TfidfEmbedder
from app.retriever import Retriever


@pytest.mark.parametrize("question, expected", [
    ("What is the API rate limit?", "09-integrations.md#public-rest-api"),
    ("What is the late fee on unpaid invoices?", "06-billing-and-invoices.md#late-payments"),
    ("How long is the password reset link valid?", "10-security-and-data.md#resetting-a-password"),
    ("Will the customer get the deposit back if they cancel?", "03-booking-a-move.md#rescheduling-and-cancellations"),
])
def test_top_hit_is_correct_section(retriever, question, expected):
    assert retriever.search(question, 1)[0].chunk.id == expected


def test_results_are_sorted_by_score(retriever):
    scores = [h.score for h in retriever.search("refund a double charge", 5)]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("embedder", [TfidfEmbedder(), HybridTfidfEmbedder()])
def test_embeddings_are_unit_length(embedder):
    embedder.fit(["storage unit billing", "crew overtime alerts"])
    norms = np.linalg.norm(embedder.embed(["storage billing", "overtime"]), axis=1)
    assert np.allclose(norms, 1.0)


def test_char_ngrams_match_word_variants():
    chunks = [Chunk("a#x", "A", "X", "Cancellations made early get a refund."),
              Chunk("b#y", "B", "Y", "Crew members set availability.")]
    hit = Retriever(chunks, HybridTfidfEmbedder()).search("can I cancel", 1)[0]
    assert hit.chunk.id == "a#x" and hit.score > 0


def test_empty_knowledge_base_is_rejected():
    with pytest.raises(ValueError):
        Retriever([])
