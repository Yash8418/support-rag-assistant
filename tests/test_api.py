from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] >= 30


def test_ask_returns_answer_and_citations():
    body = client.post("/ask", json={"question": "How often do paid invoices sync to QuickBooks?"}).json()
    assert body["grounded"] and "every hour" in body["answer"]
    assert body["citations"][0]["id"] == "09-integrations.md#quickbooks-online"


def test_ask_rejects_too_short_input():
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_triage_endpoint():
    body = client.post("/triage", json={"ticket": "I'm locked out of my account and need access today"}).json()
    assert body["category"] == "account" and body["priority"] == "high"


def test_index_page_is_served():
    response = client.get("/")
    assert response.status_code == 200 and "Support RAG Assistant" in response.text
