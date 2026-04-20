import numpy as np
import pytest

from memlens.adapters import LocalAdapter, FAISSAdapter, AnnoyAdapter


class TestLocalAdapter:
    """Tests for LocalAdapter LLM adapter."""

    def test_complete_returns_first_100_chars_with_suffix(self):
        """Test that complete() returns first 100 chars of prompt + suffix."""
        adapter = LocalAdapter()
        prompt = "This is a test prompt " * 10  # Create a longer prompt
        result = adapter.complete(prompt)
        
        expected = prompt[:100] + " [generated locally]"
        assert result == expected

    def test_complete_with_short_prompt(self):
        """Test complete() with a prompt shorter than 100 chars."""
        adapter = LocalAdapter()
        short_prompt = "Short prompt"
        result = adapter.complete(short_prompt)
        
        expected = short_prompt + " [generated locally]"
        assert result == expected

    def test_complete_with_exactly_100_chars(self):
        """Test complete() with a prompt exactly 100 chars long."""
        adapter = LocalAdapter()
        prompt = "a" * 100
        result = adapter.complete(prompt)
        
        expected = prompt + " [generated locally]"
        assert result == expected


class TestFAISSAdapter:
    """Tests for FAISSAdapter vector database."""

    def test_add_and_search_with_vectors(self, fake_embedder):
        """Test adding vectors and searching in FAISS."""
        adapter = FAISSAdapter()
        
        # Create some test vectors using the fake embedder
        texts = ["hello world", "hello there", "goodbye world"]
        vectors = [fake_embedder.embed(text) for text in texts]
        ids = ["doc1", "doc2", "doc3"]
        
        # Add vectors to adapter
        adapter.add(vectors, ids)
        
        # Search with a query vector
        query_vector = fake_embedder.embed("hello")
        results = adapter.search(query_vector, top_k=2)
        
        # Should return top_k results as (id, distance) tuples
        assert len(results) == 2
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        assert all(isinstance(r[0], str) and isinstance(r[1], float) for r in results)
        # First result should be one of the documents
        assert results[0][0] in ids

    def test_search_empty_index(self):
        """Test searching on an empty FAISS index."""
        adapter = FAISSAdapter()
        query_vector = np.ones(384, dtype=np.float32)
        results = adapter.search(query_vector, top_k=5)
        
        assert results == []

    def test_add_multiple_batches(self, fake_embedder):
        """Test adding vectors in multiple batches."""
        adapter = FAISSAdapter()
        
        # First batch
        vectors1 = [fake_embedder.embed(f"text{i}") for i in range(3)]
        ids1 = [f"id{i}" for i in range(3)]
        adapter.add(vectors1, ids1)
        
        # Second batch
        vectors2 = [fake_embedder.embed(f"text{i}") for i in range(3, 5)]
        ids2 = [f"id{i}" for i in range(3, 5)]
        adapter.add(vectors2, ids2)
        
        # Search should find vectors from both batches
        query_vector = fake_embedder.embed("test")
        results = adapter.search(query_vector, top_k=5)
        
        assert len(results) == 5
        result_ids = [r[0] for r in results]
        assert all(vid in result_ids for vid in ids1 + ids2)


class TestAnnoyAdapter:
    """Tests for AnnoyAdapter vector database."""

    def test_add_and_search_with_vectors(self, fake_embedder):
        """Test adding vectors and searching in Annoy."""
        adapter = AnnoyAdapter(384)
        
        # Create some test vectors using the fake embedder
        texts = ["hello world", "hello there", "goodbye world"]
        vectors = [fake_embedder.embed(text) for text in texts]
        ids = ["doc1", "doc2", "doc3"]
        
        # Add vectors to adapter
        adapter.add(vectors, ids)
        
        # Search with a query vector
        query_vector = fake_embedder.embed("hello")
        results = adapter.search(query_vector, top_k=2)
        
        # Should return top_k results as (id, distance) tuples
        assert len(results) >= 1
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        assert all(isinstance(r[0], str) and isinstance(r[1], float) for r in results)
        # All returned results should be from the documents we added
        result_ids = [r[0] for r in results]
        assert all(vid in ids for vid in result_ids)

    def test_search_empty_index(self):
        """Test searching on an empty Annoy index."""
        adapter = AnnoyAdapter(384)
        query_vector = np.ones(384, dtype=np.float32)
        results = adapter.search(query_vector, top_k=5)
        
        assert results == []

    def test_add_multiple_batches(self, fake_embedder):
        """Test adding vectors in multiple batches."""
        adapter = AnnoyAdapter(384)
        
        # First batch
        vectors1 = [fake_embedder.embed(f"text{i}") for i in range(3)]
        ids1 = [f"id{i}" for i in range(3)]
        adapter.add(vectors1, ids1)
        
        # Second batch
        vectors2 = [fake_embedder.embed(f"text{i}") for i in range(3, 5)]
        ids2 = [f"id{i}" for i in range(3, 5)]
        adapter.add(vectors2, ids2)
        
        # Search should find vectors from both batches
        query_vector = fake_embedder.embed("test")
        results = adapter.search(query_vector, top_k=5)
        
        # Should return at least 1 result since we have vectors
        assert len(results) >= 1
        # All results should be from the documents we added
        result_ids = [r[0] for r in results]
        assert all(vid in ids1 + ids2 for vid in result_ids)

    def test_search_with_top_k_larger_than_index(self, fake_embedder):
        """Test search when top_k is larger than number of vectors."""
        adapter = AnnoyAdapter(384)
        
        # Add only 2 vectors
        vectors = [fake_embedder.embed(f"text{i}") for i in range(2)]
        ids = [f"id{i}" for i in range(2)]
        adapter.add(vectors, ids)
        
        # Search with top_k=5
        query_vector = fake_embedder.embed("test")
        results = adapter.search(query_vector, top_k=5)
        
        # Should return at most 2 results
        assert len(results) <= 2
