"""Ticket triage agent.

Given a customer ticket, the agent decides which tools to call (search the help center,
look up an order, escalate to a human), then returns a category, a priority, and a drafted reply.
With an API key it uses Claude tool calling; without one it follows the same steps with simple rules.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .rag import REFUSAL, RagPipeline

ORDER_ID = re.compile(r"\bBR-\d{5}\b", re.I)
CATEGORIES = {
    "billing": ["charge", "charged", "invoice", "refund", "payment", "pay", "late fee", "deposit", "subscription"],
    "storage": ["storage", "unit", "move out", "move-out"],
    "scheduling": ["reschedule", "crew", "schedule", "booking", "cancel", "date", "overtime"],
    "technical": ["sync", "app", "phone", "showing", "api", "error", "crash", "quickbooks", "calendar", "email"],
    "account": ["password", "locked", "login", "log in", "sign in", "two-factor", "2fa", "role", "invite"],
}
URGENT = ["charged twice", "double charge", "locked out", "urgent", "asap", "today", "tomorrow", "can't access", "cannot access"]

TOOLS = [
    {"name": "search_help_center", "description": "Search BoxRoute help-center articles. Returns the best matching sections.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "get_order", "description": "Look up a move or storage order by its ID, like BR-10421.",
     "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}},
    {"name": "submit_triage", "description": "Submit the final triage decision. Call this exactly once at the end.",
     "input_schema": {"type": "object", "required": ["category", "priority", "escalate", "reply"], "properties": {
         "category": {"type": "string", "enum": [*CATEGORIES, "other"]},
         "priority": {"type": "string", "enum": ["low", "medium", "high"]},
         "escalate": {"type": "boolean", "description": "True if a human must act (refunds, missing orders, no answer in docs)."},
         "reason": {"type": "string"},
         "reply": {"type": "string", "description": "Short, friendly reply to the customer based only on tool results."}}}},
]

AGENT_SYSTEM = (
    "You triage support tickets for BoxRoute, a moving and storage software product. "
    "Use search_help_center for policy questions and get_order whenever the ticket mentions an order ID. "
    "Never invent policies or order details. Finish by calling submit_triage."
)


@dataclass
class Triage:
    category: str
    priority: str
    escalate: bool
    reason: str
    reply: str
    steps: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)


class TriageAgent:
    def __init__(self, rag: RagPipeline, orders_file: Path, claude_client=None, model: str = "") -> None:
        self.rag = rag
        self.orders = json.loads(Path(orders_file).read_text(encoding="utf-8"))
        self.client, self.model = claude_client, model

    # ---- tools -------------------------------------------------------------------------
    def search_help_center(self, query: str) -> list[dict]:
        hits = self.rag.retriever.search(query, self.rag.top_k)
        return [{"id": h.chunk.id, "section": h.chunk.section, "text": h.chunk.text, "score": round(h.score, 3)}
                for h in hits if h.score >= self.rag.min_score]

    def get_order(self, order_id: str) -> dict:
        order = self.orders.get(order_id.upper())
        return {"order_id": order_id.upper(), **order} if order else {"order_id": order_id.upper(), "error": "not found"}

    # ---- entry point -------------------------------------------------------------------
    def triage(self, ticket: str) -> Triage:
        return self._triage_with_claude(ticket) if self.client else self._triage_offline(ticket)

    def _triage_offline(self, ticket: str) -> Triage:
        text = ticket.lower()
        scores = {c: sum(k in text for k in kws) for c, kws in CATEGORIES.items()}
        category = max(scores, key=scores.get) if max(scores.values()) else "other"
        priority = "high" if any(k in text for k in URGENT) else ("low" if text.startswith(("how", "what", "where", "can")) else "medium")
        steps, parts, escalate, reasons = [], [], False, []

        match = ORDER_ID.search(ticket)
        if match:
            order = self.get_order(match.group(0))
            steps.append({"tool": "get_order", "input": match.group(0), "found": "error" not in order})
            if "error" in order:
                escalate, reasons = True, reasons + ["order ID not found"]
                parts.append(f"I couldn't find order {order['order_id']}, so a team member will look into it.")
            else:
                parts.append(f"Order {order['order_id']} is currently {order['status']}.")

        answer = self.rag.answer(ticket)
        steps.append({"tool": "search_help_center", "input": ticket[:80], "grounded": answer.grounded})
        if answer.grounded:
            parts.append(re.sub(r"\s*\[\d+\]", "", answer.answer))
        else:
            escalate, reasons = True, reasons + ["no matching help-center article"]
        if category == "billing" and priority == "high":
            escalate, reasons = True, reasons + ["urgent billing issue needs an Admin"]

        reply = "Hi, thanks for reaching out. " + " ".join(parts or ["A team member will follow up shortly."])
        return Triage(category, priority, escalate, "; ".join(reasons) or "answered from help center",
                      reply, steps, answer.citations)

    def _triage_with_claude(self, ticket: str, max_turns: int = 6) -> Triage:
        messages = [{"role": "user", "content": f"Ticket:\n{ticket}"}]
        steps: list[dict] = []
        for _ in range(max_turns):
            response = self.client.messages.create(model=self.model, max_tokens=800, system=AGENT_SYSTEM,
                                                   tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                if block.name == "submit_triage":
                    d = block.input
                    return Triage(d["category"], d["priority"], d["escalate"], d.get("reason", ""), d["reply"], steps)
                output = self.search_help_center(**block.input) if block.name == "search_help_center" else self.get_order(**block.input)
                steps.append({"tool": block.name, "input": block.input})
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output)})
            if not results:
                break
            messages.append({"role": "user", "content": results})
        # The model never submitted a decision: fail safe by sending the ticket to a human.
        return Triage("other", "medium", True, "agent did not finish", "A team member will follow up shortly.", steps)
