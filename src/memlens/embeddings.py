import re
from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np


def chunk_text(text: str, max_tokens: int = 512) -> list[str]:
    """
    Split text into sentences and group them into chunks respecting max_tokens limit.
    
    Uses rough token estimation: word_count * 1.3
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    current_chunk = []
    current_token_count = 0
    
    for sentence in sentences:
        sentence_tokens = int(len(sentence.split()) * 1.3)
        
        if current_token_count + sentence_tokens > max_tokens and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_token_count = sentence_tokens
        else:
            current_chunk.append(sentence)
            current_token_count += sentence_tokens
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks


class Embedder(ABC):
    """Abstract base class for text embedding."""
    
    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """Embed a single text, returns 1D vector."""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts, returns 2D array (N × dims)."""
        pass


class LocalEmbedder(Embedder):
    """Embedder using sentence-transformers library."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize with a sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("sentence-transformers package is required for LocalEmbedder")
        
        self.model = SentenceTransformer(model_name)
    
    def embed(self, text: str) -> np.ndarray:
        """Embed a single text, returns normalized 1D vector."""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding / np.linalg.norm(embedding)
    
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts, returns normalized 2D array."""
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / norms


class OpenAIEmbedder(Embedder):
    """Embedder using OpenAI API."""
    
    def __init__(self, api_key: str):
        """Initialize with OpenAI API key."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package is required for OpenAIEmbedder")
        
        self.client = OpenAI(api_key=api_key)
    
    def embed(self, text: str) -> np.ndarray:
        """Embed a single text using OpenAI API, returns normalized 1D vector."""
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        embedding = np.array(response.data[0].embedding)
        return embedding / np.linalg.norm(embedding)
    
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts in batches, returns normalized 2D array."""
        embeddings = []
        batch_size = 100
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=batch
            )
            for data in response.data:
                embeddings.append(np.array(data.embedding))
        
        embeddings = np.array(embeddings)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / norms


def embed_chunks(chunks: list[str], embedder: Embedder) -> list[np.ndarray]:
    """Embed a list of text chunks, returns list of 1D vectors."""
    batch_embeddings = embedder.embed_batch(chunks)
    return [batch_embeddings[i] for i in range(len(chunks))]
