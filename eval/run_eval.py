"""Measure retrieval and answer quality on a labelled question set.

Metrics
- hit@1 / hit@3: the correct help-center section is ranked first / in the top 3
- MRR: mean reciprocal rank of the correct section
- refusal accuracy: off-topic questions get "I don't know" instead of a made-up answer
- citation accuracy: grounded answers cite the correct section
Run:  python -m eval.run_eval   (add --min-hit3 0.9 to fail when quality drops, as CI does)
"""
import argparse
import json
import sys
from pathlib import Path

from app.chunking import load_chunks
from app.config import settings
from app.llm import make_llm
from app.rag import RagPipeline
from app.retriever import Retriever

QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "eval" / "questions.jsonl"


def evaluate(rag: RagPipeline, rows: list[dict]) -> dict:
    in_scope = [r for r in rows if r["source"]]
    off_topic = [r for r in rows if not r["source"]]
    hit1 = hit3 = rr = cited_ok = grounded = 0
    misses = []
    for row in in_scope:
        ids = [h.chunk.id for h in rag.retriever.search(row["question"], 3)]
        rank = ids.index(row["source"]) + 1 if row["source"] in ids else 0
        hit1 += rank == 1
        hit3 += rank > 0
        rr += 1 / rank if rank else 0
        answer = rag.answer(row["question"])
        grounded += answer.grounded
        cited_ok += any(c["id"] == row["source"] for c in answer.citations)
        if rank != 1:
            misses.append({"question": row["question"], "expected": row["source"], "got": ids})
    refused = sum(not rag.answer(r["question"]).grounded for r in off_topic)
    n = len(in_scope)
    return {
        "questions": len(rows), "in_scope": n, "off_topic": len(off_topic), "model": rag.llm.name,
        "hit@1": round(hit1 / n, 3), "hit@3": round(hit3 / n, 3), "mrr": round(rr / n, 3),
        "grounded_rate": round(grounded / n, 3), "citation_accuracy": round(cited_ok / n, 3),
        "refusal_accuracy": round(refused / len(off_topic), 3) if off_topic else None,
        "misses": misses,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-hit3", type=float, default=0.0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]
    rag = RagPipeline(Retriever(load_chunks(settings.kb_dir)),
                      make_llm(settings.anthropic_api_key, settings.claude_model),
                      settings.top_k, settings.min_score)
    report = evaluate(rag, rows)
    print(json.dumps(report, indent=2))
    return 0 if report["hit@3"] >= args.min_hit3 else 1


if __name__ == "__main__":
    sys.exit(main())
