"""LLM layer. ClaudeLLM calls the Anthropic API; OfflineLLM is a deterministic stand-in.

OfflineLLM lets the whole app, the tests, and CI run without an API key: it answers by
extracting the context sentences that best overlap with the question.
"""
import re
from typing import Protocol

STOP = {"the", "a", "an", "is", "are", "do", "does", "i", "my", "to", "of", "in", "for", "how",
        "what", "can", "and", "or", "it", "on", "be", "we", "our", "you", "with", "should", "work",
        "please", "hi", "get", "will", "there", "this", "that"}


class LLM(Protocol):
    name: str
    def complete(self, system: str, prompt: str) -> str: ...


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


class OfflineLLM:
    """Answers with the 1-2 sentences of the top-ranked section that best match the question."""
    name = "offline-extractive"

    def complete(self, system: str, prompt: str) -> str:
        question = prompt.split("Question:", 1)[-1].strip()
        q_stems = {w[:5] for w in _words(question)}  # 5-letter prefixes: "cancel" ~ "cancellations"
        blocks = re.findall(r"\[(\d+)\][^:]*:\s*(.+)", prompt)
        if not blocks:
            return "I don't know based on the help center."
        n, top_block = blocks[0]  # retrieval already ranked this section first
        sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", top_block) if s.strip()]
        scored = [(len(q_stems & {w[:5] for w in _words(s)}), i) for i, s in enumerate(sentences)]
        best = sorted(i for score, i in sorted(scored, reverse=True)[:2] if score) or [0]
        return " ".join(sentences[i] for i in best) + f" [{n}]"


class ClaudeLLM:
    def __init__(self, api_key: str, model: str) -> None:
        import anthropic  # imported here so offline use does not need the package configured

        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.name = model

    def complete(self, system: str, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model, max_tokens=400, system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()


def make_llm(api_key: str | None, model: str) -> LLM:
    return ClaudeLLM(api_key, model) if api_key else OfflineLLM()
