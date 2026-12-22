import os

import pytest

os.environ.pop("ANTHROPIC_API_KEY", None)  # tests always run offline and deterministic

from app.chunking import load_chunks  # noqa: E402
from app.config import settings  # noqa: E402
from app.llm import OfflineLLM  # noqa: E402
from app.rag import RagPipeline  # noqa: E402
from app.retriever import Retriever  # noqa: E402


@pytest.fixture(scope="session")
def chunks():
    return load_chunks(settings.kb_dir)


@pytest.fixture(scope="session")
def retriever(chunks):
    return Retriever(chunks)


@pytest.fixture(scope="session")
def rag(retriever):
    return RagPipeline(retriever, OfflineLLM(), top_k=3, min_score=settings.min_score)
