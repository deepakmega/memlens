import pytest
from memlens.search import MemoryIndex, SearchResult


def test_build_and_query(fake_embedder):
    """Test building an index with chunks and vectors, then querying it."""
    chunks = [
        "This is the first chunk about Python programming",
        "This is the second chunk about machine learning",
        "This is the third chunk about neural networks",
    ]
    
    vectors = [fake_embedder.embed(chunk) for chunk in chunks]
    
    index = MemoryIndex(dimension=fake_embedder.DIM)
    index.build(chunks, vectors, session_id="test_session")
    
    query_vector = fake_embedder.embed("Python programming")
    results = index.query(query_vector, top_k=2)
    
    assert len(results) == 2
    assert all(isinstance(r, SearchResult) for r in results)
    assert all(hasattr(r, 'chunk') for r in results)
    assert all(hasattr(r, 'score') for r in results)
    assert all(hasattr(r, 'session_id') for r in results)
    assert all(hasattr(r, 'offset') for r in results)
    assert all(r.session_id == "test_session" for r in results)


def test_query_before_build(fake_embedder):
    """Test that ValueError is raised when querying before building."""
    index = MemoryIndex(dimension=fake_embedder.DIM)
    query_vector = fake_embedder.embed("some query")
    
    with pytest.raises(ValueError, match="Index not built"):
        index.query(query_vector)


def test_save_and_load_index(tmp_path, fake_embedder):
    """Test saving and loading an index preserves query results."""
    chunks = [
        "This is the first chunk about Python programming",
        "This is the second chunk about machine learning",
        "This is the third chunk about neural networks",
        "This is the fourth chunk about deep learning",
    ]
    
    vectors = [fake_embedder.embed(chunk) for chunk in chunks]
    query_vector = fake_embedder.embed("machine learning")
    
    index1 = MemoryIndex(dimension=fake_embedder.DIM)
    index1.build(chunks, vectors, session_id="test_session")
    results1 = index1.query(query_vector, top_k=3)
    
    save_path = str(tmp_path / "test_index")
    index1.save_index(save_path)
    
    index2 = MemoryIndex(dimension=fake_embedder.DIM)
    index2.load_index(save_path)
    results2 = index2.query(query_vector, top_k=3)
    
    assert len(results1) == len(results2)
    for r1, r2 in zip(results1, results2):
        assert r1.chunk == r2.chunk
        assert r1.score == r2.score
        assert r1.session_id == r2.session_id
        assert r1.offset == r2.offset
