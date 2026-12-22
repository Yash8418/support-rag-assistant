"""FastAPI app: /ask answers questions with citations, /triage runs the ticket agent."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import TriageAgent
from .chunking import load_chunks
from .config import settings
from .llm import make_llm
from .rag import RagPipeline
from .retriever import Retriever

retriever = Retriever(load_chunks(settings.kb_dir))
llm = make_llm(settings.anthropic_api_key, settings.claude_model)
rag = RagPipeline(retriever, llm, settings.top_k, settings.min_score)
agent = TriageAgent(rag, settings.orders_file,
                    claude_client=getattr(llm, "_client", None), model=settings.claude_model)

app = FastAPI(title="Support RAG Assistant", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class TicketRequest(BaseModel):
    ticket: str = Field(min_length=5, max_length=2000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": llm.name, "chunks": len(retriever.chunks)}


@app.post("/ask")
def ask(body: AskRequest) -> dict:
    return rag.answer(body.question).__dict__


@app.post("/triage")
def triage(body: TicketRequest) -> dict:
    return agent.triage(body.ticket).__dict__


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
