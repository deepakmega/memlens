import numpy as np
import pytest

from memlens.embeddings import Embedder
from memlens.store import MemoryStore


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


@pytest.fixture
def fake_embedder():
    """Pytest fixture that returns a FakeEmbedder instance."""
    return FakeEmbedder()


@pytest.fixture
def tmp_store(tmp_path):
    """Pytest fixture that creates a MemoryStore for testing."""
    return MemoryStore(repo_path=str(tmp_path / "memlens_store"))
