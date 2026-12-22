"""POST /v1/embeddings: other apps (Brain) get vectors from the installed embedding model."""

import pytest
from fastapi.testclient import TestClient

from app import memory
from app.config import Settings
from app.main import create_app

AUTH = {"Authorization": "Bearer test-key"}


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, api_key="test-key", ollama_url="", static_dir=tmp_path)
    with TestClient(create_app(settings)) as c:
        yield c


def test_embeddings_come_from_the_installed_model(client, monkeypatch):
    async def model(app):
        return "nomic-embed-text:latest"

    async def embed(app, texts, name, dimensions=None):
        assert name == "nomic-embed-text:latest"
        return [[float(len(t)), 1.0] for t in texts]

    monkeypatch.setattr(memory, "embedding_model", model)
    monkeypatch.setattr(memory, "embed", embed)
    r = client.post("/v1/embeddings", headers=AUTH, json={"input": ["hi", "hello"]})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "nomic-embed-text:latest"
    assert [d["embedding"] for d in body["data"]] == [[2.0, 1.0], [5.0, 1.0]]
    one = client.post(
        "/v1/embeddings", headers=AUTH, json={"input": "hey", "model": "nomic-embed-text"}
    )
    assert one.json()["data"][0]["index"] == 0
    other = client.post("/v1/embeddings", headers=AUTH, json={"input": "hey", "model": "mxbai"})
    assert other.status_code == 404


def test_no_embedding_model_is_a_404(client, monkeypatch):
    async def none(app):
        return None

    monkeypatch.setattr(memory, "embedding_model", none)
    r = client.post("/v1/embeddings", headers=AUTH, json={"input": "hi"})
    assert r.status_code == 404 and "No embedding model" in r.json()["detail"]
