from types import SimpleNamespace

from app.agent import TriageAgent
from app.config import settings


def make_agent(rag, client=None):
    return TriageAgent(rag, settings.orders_file, claude_client=client, model="test-model")


def test_double_charge_is_urgent_billing_and_escalated(rag):
    result = make_agent(rag).triage("I was charged twice for my move BR-10422, please fix this")
    assert (result.category, result.priority, result.escalate) == ("billing", "high", True)
    assert "completed" in result.reply
    assert [s["tool"] for s in result.steps] == ["get_order", "search_help_center"]


def test_unknown_order_is_escalated(rag):
    result = make_agent(rag).triage("Where is my order BR-99999? The crew never showed up")
    assert result.escalate and "order ID not found" in result.reason


def test_simple_question_is_answered_without_escalation(rag):
    result = make_agent(rag).triage("How long is the password reset link valid?")
    assert result.category == "account" and result.priority == "low" and not result.escalate
    assert "1 hour" in result.reply


class FakeClaude:
    """Plays back scripted tool calls, the way the Anthropic API would return them."""

    def __init__(self, turns):
        self.turns, self.sent = list(turns), []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.sent.append(kwargs["messages"][-1])
        return SimpleNamespace(content=self.turns.pop(0))


def tool(name, **args):
    return SimpleNamespace(type="tool_use", id=f"id-{name}", name=name, input=args)


def test_claude_tool_loop_calls_tools_then_submits(rag):
    client = FakeClaude([
        [tool("get_order", order_id="BR-10437")],
        [tool("submit_triage", category="storage", priority="medium", escalate=False,
              reason="balance question", reply="Your unit has a balance of $145.")],
    ])
    result = make_agent(rag, client).triage("What do I owe on BR-10437?")
    assert result.category == "storage" and not result.escalate
    assert result.steps == [{"tool": "get_order", "input": {"order_id": "BR-10437"}}]
    assert '"balance_due": 145.0' in client.sent[1]["content"][0]["content"]  # tool result went back to Claude


def test_claude_loop_fails_safe_when_model_never_submits(rag):
    client = FakeClaude([[tool("search_help_center", query="x")]] * 6)
    result = make_agent(rag, client).triage("Help with my storage unit")
    assert result.escalate and result.reason == "agent did not finish"
