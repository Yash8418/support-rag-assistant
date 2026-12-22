"""Retrieval-augmented generation: retrieve help-center sections, then answer only from them."""
import re
from dataclasses import dataclass, field

from .llm import LLM
from .retriever import Hit, Retriever

REFUSAL = "I don't know based on the help center."

SYSTEM_PROMPT = (
    "You are a support assistant for BoxRoute, a moving and storage software product. "
    "Answer ONLY using the numbered context sections. Cite every fact with its number, like [1]. "
    f"If the context does not contain the answer, reply exactly: {REFUSAL} "
    "Answer in 1 to 3 short sentences."
)


@dataclass
class Answer:
    answer: str
    grounded: bool
    citations: list[dict] = field(default_factory=list)
    model: str = ""


def build_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n".join(
        f"[{n}] {h.chunk.doc_title} > {h.chunk.section}: {h.chunk.text}" for n, h in enumerate(hits, 1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, top_k: int = 3, min_score: float = 0.12) -> None:
        self.retriever, self.llm, self.top_k, self.min_score = retriever, llm, top_k, min_score

    def answer(self, question: str) -> Answer:
        hits = self.retriever.search(question, self.top_k)
        # Guardrail 1: if nothing in the help center is close enough, do not ask the LLM at all.
        if not hits or hits[0].score < self.min_score:
            return Answer(REFUSAL, grounded=False, model=self.llm.name)

        text = self.llm.complete(SYSTEM_PROMPT, build_prompt(question, hits))
        # Guardrail 2: keep only citations that point at sections we actually provided.
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        text = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in cited else "", text).strip()
        grounded = bool(cited) and REFUSAL not in text
        citations = [
            {"n": n, "id": hits[n - 1].chunk.id, "title": hits[n - 1].chunk.doc_title,
             "section": hits[n - 1].chunk.section, "score": round(hits[n - 1].score, 3)}
            for n in cited
        ]
        return Answer(text, grounded, citations, self.llm.name)
