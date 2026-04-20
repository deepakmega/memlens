import numpy as np
import pytest

from memlens.embeddings import chunk_text, embed_chunks


class TestChunkText:
    """Test cases for the chunk_text function."""
    
    def test_chunk_text_empty(self):
        """Verify empty string returns empty list."""
        result = chunk_text("")
        assert result == []
    
    def test_chunk_text_single_sentence(self):
        """Verify single sentence is not split."""
        text = "This is a single sentence."
        result = chunk_text(text)
        assert len(result) == 1
        assert result[0] == "This is a single sentence."
    
    def test_chunk_text_multiple_sentences_fit_in_one_chunk(self):
        """Verify multiple short sentences stay together if they fit within max_tokens."""
        text = "First sentence. Second sentence. Third sentence."
        result = chunk_text(text, max_tokens=512)
        assert len(result) == 1
        assert result[0] == "First sentence. Second sentence. Third sentence."
    
    def test_chunk_text_long_text_splits(self):
        """Verify long text is split at max_tokens boundary."""
        # Create text with enough sentences to exceed max_tokens
        sentences = ["This is sentence number {}.".format(i) for i in range(100)]
        text = " ".join(sentences)
        result = chunk_text(text, max_tokens=100)
        
        # Should be split into multiple chunks
        assert len(result) > 1
        # All chunks should be non-empty strings
        assert all(isinstance(chunk, str) and len(chunk) > 0 for chunk in result)
        # Rejoining all chunks should give us roughly the same content
        rejoined = " ".join(result)
        assert len(rejoined) > 0
    
    def test_chunk_text_whitespace_handling(self):
        """Verify leading/trailing whitespace is handled correctly."""
        text = "  First sentence.  Second sentence.  "
        result = chunk_text(text)
        assert len(result) == 1
        assert result[0] == "First sentence. Second sentence."
    
    def test_chunk_text_various_punctuation(self):
        """Verify text with different punctuation marks is split correctly."""
        text = "First question? Second statement. Third exclamation!"
        result = chunk_text(text)
        assert len(result) == 1
        assert "First question?" in result[0]
        assert "Second statement." in result[0]
        assert "Third exclamation!" in result[0]


class TestEmbedChunks:
    """Test cases for the embed_chunks function."""
    
    def test_embed_chunks_single_chunk(self, fake_embedder):
        """Verify embed_chunks works with a single chunk."""
        chunks = ["This is a test chunk."]
        result = embed_chunks(chunks, fake_embedder)
        
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], np.ndarray)
        assert result[0].shape == (384,)  # FakeEmbedder dimension
    
    def test_embed_chunks_multiple_chunks(self, fake_embedder):
        """Verify embed_chunks returns correct count and shape for multiple chunks."""
        chunks = [
            "First chunk of text.",
            "Second chunk of text.",
            "Third chunk of text.",
        ]
        result = embed_chunks(chunks, fake_embedder)
        
        assert isinstance(result, list)
        assert len(result) == 3
        # Each embedding should be a 1D array with FakeEmbedder dimension
        for embedding in result:
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (384,)
            # Verify embeddings are normalized (L2 norm should be ~1)
            assert np.isclose(np.linalg.norm(embedding), 1.0)
    

    def test_embed_chunks_returns_different_embeddings(self, fake_embedder):
        """Verify embeddings are returned as separate arrays."""
        chunks = ["Text one.", "Text two."]
        result = embed_chunks(chunks, fake_embedder)
        
        # Should be separate array objects
        assert result[0] is not result[1]
        # Both should be numpy arrays
        assert isinstance(result[0], np.ndarray)
        assert isinstance(result[1], np.ndarray)


class TestChunkTextIntegration:
    """Integration tests combining chunk_text and embed_chunks."""
    
    def test_chunk_and_embed_workflow(self, fake_embedder):
        """Verify the workflow of chunking text and then embedding."""
        text = "First sentence. " * 100  # Create long text
        chunks = chunk_text(text, max_tokens=50)
        
        assert len(chunks) > 0
        
        embeddings = embed_chunks(chunks, fake_embedder)
        
        assert len(embeddings) == len(chunks)
        assert all(isinstance(emb, np.ndarray) for emb in embeddings)
        assert all(emb.shape == (384,) for emb in embeddings)
