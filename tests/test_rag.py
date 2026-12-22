from app.rag import REFUSAL, RagPipeline


class FakeLLM:
    """Returns a fixed reply so we can test the guardrails around the LLM."""
    name = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, prompt):
        self.calls += 1
        return self.reply


def test_answer_is_grounded_with_citation(rag):
    result = rag.answer("What is the API rate limit?")
    assert result.grounded
    assert "100 requests per minute" in result.answer
    assert result.citations[0]["id"] == "09-integrations.md#public-rest-api"


def test_off_topic_question_is_refused_without_calling_llm(retriever):
    llm = FakeLLM("Sydney is lovely [1]")
    result = RagPipeline(retriever, llm).answer("What is the weather in Toronto tomorrow?")
    assert result.answer == REFUSAL and not result.grounded
    assert llm.calls == 0


def test_invented_citation_numbers_are_removed(retriever):
    llm = FakeLLM("The limit is 100 requests per minute [1] [7].")
    result = RagPipeline(retriever, llm, top_k=3).answer("What is the API rate limit?")
    assert "[7]" not in result.answer and [c["n"] for c in result.citations] == [1]


def test_answer_without_citation_is_not_grounded(retriever):
    result = RagPipeline(retriever, FakeLLM("Probably 100.")).answer("What is the API rate limit?")
    assert not result.grounded and result.citations == []


def test_llm_refusal_is_not_grounded(retriever):
    result = RagPipeline(retriever, FakeLLM(REFUSAL)).answer("What is the API rate limit?")
    assert not result.grounded
