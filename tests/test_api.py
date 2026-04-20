"""Tests for FastAPI endpoints."""
import sys
import importlib
import pytest
from fastapi.testclient import TestClient

from memlens.embeddings import Embedder
import numpy as np


class FakeEmbedder(Embedder):
    """Fake embedder for testing with deterministic normalized vectors."""
    
    DIM = 384
    
    def embed(self, text: str) -> np.ndarray:
        """Embed a single text, returns normalized 1D vector."""
        v = np.ones(self.DIM, dtype=np.float32)
        return v / np.linalg.norm(v)
    
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts, returns normalized 2D array."""
        return np.stack([self.embed(t) for t in texts])


def make_client(tmp_path, monkeypatch):
    """Helper to create a TestClient with mocked embedder and temporary store."""
    # Set store path to temp directory BEFORE importing api module
    monkeypatch.setenv("MEMLENS_STORE_PATH", str(tmp_path / "memlens_store"))
    
    # Monkeypatch LocalEmbedder in embeddings module BEFORE importing api
    monkeypatch.setattr(
        "memlens.embeddings.LocalEmbedder",
        FakeEmbedder
    )
    
    # Reload the api module to pick up the new STORE_PATH and embedder
    if "memlens.api" in sys.modules:
        del sys.modules["memlens.api"]
    
    from memlens.api import app
    
    # Also need to monkeypatch LocalEmbedder in the api module's namespace
    monkeypatch.setattr(
        "memlens.api.LocalEmbedder",
        FakeEmbedder
    )
    
    return TestClient(app)


def test_health_check(tmp_path, monkeypatch):
    """Test GET /health endpoint returns 200 with expected response."""
    client = make_client(tmp_path, monkeypatch)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "memlens"}


def test_store_endpoint(tmp_path, monkeypatch):
    """Test POST /store endpoint with StoreRequest returns 200 and StoreResponse."""
    client = make_client(tmp_path, monkeypatch)
    payload = {
        "session_id": "test_session_1",
        "text": "This is a test text. It contains multiple sentences. We will store it and test the API.",
        "metadata": {"source": "test"}
    }
    
    response = client.post("/store", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["session_id"] == "test_session_1"
    assert data["chunks"] > 0
    assert data["original_length"] > 0
    assert data["redacted_length"] > 0


def test_search_empty_state(tmp_path, monkeypatch):
    """Test GET /search endpoint returns 200 even when no sessions exist."""
    client = make_client(tmp_path, monkeypatch)
    response = client.get("/search", params={"query": "test query", "top_k": 5})
    assert response.status_code == 200
    
    data = response.json()
    assert data["query"] == "test query"
    assert data["results"] == []
    assert data["count"] == 0


def test_audit_endpoint(tmp_path, monkeypatch):
    """Test GET /audit endpoint returns 200 with audit log."""
    client = make_client(tmp_path, monkeypatch)
    response = client.get("/audit")
    assert response.status_code == 200
    
    data = response.json()
    assert "count" in data
    assert "entries" in data
    assert isinstance(data["count"], int)
    assert isinstance(data["entries"], list)
