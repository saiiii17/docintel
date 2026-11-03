"""Contract test: the response AgentDesk's search_documents parses must not change shape.

AgentDesk (tools.py) POSTs {"question": ...} to /query and reads
data["answer"] and data.get("cited"). New fields are allowed; those two,
plus the original sources[].index/source/page, must keep name, type and
meaning. The LLM is faked so this runs with no API key.
"""
import pytest
from fastapi.testclient import TestClient


class FakeLLM:
    def complete(self, messages, temperature=0.0):
        return "Risk assessments are performed at planned intervals [1]."

    def stream(self, messages, temperature=0.0):
        yield "ok [1]"


@pytest.fixture(scope="module")
def client():
    import os
    # api.py builds LLMClient at import and the OpenAI SDK refuses to construct
    # without a key (CI has none, by design). The real client is replaced by
    # FakeLLM below before any request, so this value is never sent anywhere.
    os.environ.setdefault("GROQ_API_KEY", "test-placeholder-never-used")
    from docintel import api
    api._llm_client = FakeLLM()
    return TestClient(api.app)


def agentdesk_parse(data: dict) -> str:
    """Verbatim logic from AgentDesk agentdesk/tools.py search_documents."""
    citations = ", ".join(f"[{i}]" for i in data.get("cited", []))
    return f"{data['answer']} (citations: {citations})" if citations else data["answer"]


def test_old_request_shape_still_parses(client):
    r = client.post("/query", json={"question": "How often should risk assessments happen?"})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data["answer"], str)
    assert isinstance(data["cited"], list) and all(isinstance(i, int) for i in data["cited"])
    for s in data["sources"]:
        assert isinstance(s["index"], int) and isinstance(s["source"], str)
        assert s["page"] is None or isinstance(s["page"], int)
    assert agentdesk_parse(data).endswith("(citations: [1])")


def test_health_keeps_existing_fields(client):
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert isinstance(data["indexed_chunks_dense"], int) and isinstance(data["indexed_chunks_sparse"], int)


def test_image_route_rejects_unknown_ids(client):
    assert client.get("/images/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert client.get("/images/not-a-real-figure").status_code == 404
