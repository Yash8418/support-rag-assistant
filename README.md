# Support RAG Assistant

An AI help-desk assistant for a software company. It answers customer questions from the
help center **with citations**, says **"I don't know"** instead of guessing, and runs a
**triage agent** that reads a support ticket, calls tools (help-center search, order lookup),
and drafts a reply or escalates to a human.

It uses **Claude** (Anthropic API) when an API key is set, and a deterministic offline mode
otherwise, so the tests and CI run without any key or cost.

> The knowledge base is for **BoxRoute**, a fictional moving and storage software product
> (11 help articles, 34 sections) written for this project.

## What it does

| Endpoint | What happens |
|---|---|
| `POST /ask` | Retrieves the 3 most relevant help-center sections, asks the LLM to answer only from them, and returns the answer with numbered citations. |
| `POST /triage` | Agent classifies the ticket (category, priority), looks up any order ID like `BR-10421`, searches the help center, then drafts a reply or escalates. |
| `GET /` | Small web page to try both. |
| `GET /health` | Status, model in use, number of indexed sections. |

## How it works

```mermaid
flowchart LR
    Q[Question or ticket] --> R[Retriever<br/>hybrid TF-IDF embeddings<br/>cosine similarity]
    KB[(Help-center Markdown<br/>chunked by section)] --> R
    R -->|top score below 0.12| X["I don't know"<br/>LLM not called]
    R -->|top 3 sections| P[Prompt with numbered context]
    P --> L[Claude or offline LLM]
    L --> G[Citation guardrail<br/>drops citations to sections never provided]
    G --> A[Answer + sources]
```

1. **Chunking:** every `## ` section of every article becomes one chunk with an ID such as `09-integrations.md#public-rest-api`.
2. **Embeddings:** each chunk becomes a vector made of word TF-IDF (unigrams + bigrams) plus character 3- to 5-gram TF-IDF. The character part matches word variants ("cancel" / "cancellations", "sync" / "syncing").
3. **Retrieval:** cosine similarity between the question vector and every chunk; the top 3 go into the prompt.
4. **Guardrails:** if the best score is below `MIN_SCORE` the assistant refuses without calling the LLM, and any citation number that does not point at a provided section is removed. An answer is only marked `grounded` when it cites a real source.
5. **Agent:** with Claude, a tool-calling loop (`search_help_center`, `get_order`, `submit_triage`, max 6 turns); if the model never submits a decision, the ticket fails safe to a human. Offline, the same steps run with simple rules.

The embedder and the LLM are small interfaces (`fit/embed`, `complete`), so either can be swapped, for example for a neural embedding model or another LLM provider.

## Evaluation

`eval/run_eval.py` scores the pipeline on 36 labelled questions (32 answerable, 4 off-topic).
CI fails the build if hit@3 drops below 90%.

| Retriever | hit@1 | hit@3 | MRR | Off-topic refused |
|---|---|---|---|---|
| Word TF-IDF only (first version) | 78.1% | 93.8% | 0.859 | 4 / 4 |
| **Word + character n-gram TF-IDF (current)** | **87.5%** | **96.9%** | **0.917** | **4 / 4** |

- **hit@1 / hit@3:** the correct section is ranked first / in the top 3.
- **MRR:** mean reciprocal rank of the correct section.
- Offline mode cites the correct section for 87.5% of answerable questions.

**Honest caveats:** the set is small and the 0.5 character-n-gram weight was chosen on this
same set, so these numbers are optimistic. TF-IDF still misses pure meaning matches (for example,
"without internet" vs "offline mode"); a neural embedding model is the natural next step.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload          # open http://127.0.0.1:8000
pytest -q                              # 28 tests, all offline
python -m eval.run_eval                # prints the metrics above
```

To use Claude, set an API key before starting the server:

```bash
export ANTHROPIC_API_KEY=your-key
export CLAUDE_MODEL=claude-haiku-5-5   # optional
```

Example:

```bash
curl -s localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the API rate limit?"}'
# {"answer": "The API allows 100 requests per minute per key. ... [1]", "grounded": true,
#  "citations": [{"n": 1, "id": "09-integrations.md#public-rest-api", ...}], ...}
```

## Project layout

```
app/            chunking, embeddings, retriever, llm, rag pipeline, triage agent, FastAPI app
data/kb/        help-center articles (fictional product)
data/orders.json  sample orders for the order-lookup tool
data/eval/      labelled evaluation questions
eval/           evaluation script
tests/          28 pytest tests (chunking, retrieval, guardrails, agent tool loop, API)
```

## Next steps

- Neural embeddings and a vector database for meaning-based search
- LLM-as-judge scoring of answer faithfulness when an API key is available
- Streaming answers and conversation history

Built by Yash Prajapati, with AI-assisted development tools (Claude, GitHub Copilot).
