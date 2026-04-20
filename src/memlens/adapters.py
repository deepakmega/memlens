import abc
from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np


class LLMAdapter(ABC):
    """Abstract base class for LLM adapters."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Generate text completion for the given prompt."""
        pass


class OpenAIAdapter(LLMAdapter):
    """Adapter for OpenAI's API."""

    def __init__(self, api_key: str):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)

    def complete(self, prompt: str) -> str:
        """Call OpenAI's chat completion API."""
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo", messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content


class AnthropicAdapter(LLMAdapter):
    """Adapter for Anthropic's Claude API."""

    def __init__(self, api_key: str):
        from anthropic import Anthropic

        self.client = Anthropic(api_key=api_key)

    def complete(self, prompt: str) -> str:
        """Call Anthropic's message creation API."""
        response = self.client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text


class LocalAdapter(LLMAdapter):
    """Local heuristic mock adapter for testing without API calls."""

    def complete(self, prompt: str) -> str:
        """Generate a simple mock response from the first 100 chars of the prompt."""
        return prompt[:100] + " [generated locally]"


class VectorDBAdapter(ABC):
    """Abstract base class for vector database adapters."""

    @abstractmethod
    def add(self, vectors: List[np.ndarray], ids: List[str]) -> None:
        """Add vectors to the database."""
        pass

    @abstractmethod
    def search(
        self, query_vector: np.ndarray, top_k: int
    ) -> List[Tuple[str, float]]:
        """Search for similar vectors and return top_k results as (id, distance) tuples."""
        pass


class FAISSAdapter(VectorDBAdapter):
    """Adapter for Facebook's FAISS library."""

    def __init__(self):
        import faiss

        self.faiss = faiss
        self.index = None
        self.id_map = {}
        self.vectors = []
        self.vector_dim = None

    def add(self, vectors: List[np.ndarray], ids: List[str]) -> None:
        """Add vectors to the FAISS index."""
        for vector, vector_id in zip(vectors, ids):
            vector_array = np.array(vector, dtype=np.float32)

            if self.vector_dim is None:
                self.vector_dim = len(vector_array)
                self.index = self.faiss.IndexFlatIP(self.vector_dim)

            self.vectors.append(vector_array)
            self.id_map[len(self.vectors) - 1] = vector_id

        if self.vectors:
            vectors_array = np.array(self.vectors, dtype=np.float32)
            self.index.reset()
            self.index.add(vectors_array)

    def search(
        self, query_vector: np.ndarray, top_k: int
    ) -> List[Tuple[str, float]]:
        """Search for similar vectors in the FAISS index."""
        if self.index is None or self.index.ntotal == 0:
            return []

        query_array = np.array([query_vector], dtype=np.float32)
        distances, indices = self.index.search(query_array, top_k)

        results = []
        for distance, index in zip(distances[0], indices[0]):
            if index >= 0:
                vector_id = self.id_map.get(index)
                if vector_id:
                    results.append((vector_id, float(distance)))

        return results


class AnnoyAdapter(VectorDBAdapter):
    """Adapter for Spotify's Annoy library."""

    def __init__(self, dimension: int):
        from annoy import AnnoyIndex

        self.dimension = dimension
        self.index = AnnoyIndex(dimension, metric="angular")
        self.id_map = {}
        self.vector_count = 0
        self.needs_rebuild = False

    def add(self, vectors: List[np.ndarray], ids: List[str]) -> None:
        """Add vectors to the Annoy index."""
        for vector, vector_id in zip(vectors, ids):
            vector_array = np.array(vector, dtype=np.float32)
            self.index.add_item(self.vector_count, vector_array)
            self.id_map[self.vector_count] = vector_id
            self.vector_count += 1

        self.needs_rebuild = True

    def search(
        self, query_vector: np.ndarray, top_k: int
    ) -> List[Tuple[str, float]]:
        """Search for similar vectors in the Annoy index."""
        if self.vector_count == 0:
            return []

        if self.needs_rebuild:
            self.index.build(10)
            self.needs_rebuild = False

        query_array = np.array(query_vector, dtype=np.float32)
        indices, distances = self.index.get_nns_by_vector(
            query_array, top_k, include_distances=True
        )

        results = []
        for index, distance in zip(indices, distances):
            vector_id = self.id_map.get(index)
            if vector_id:
                results.append((vector_id, float(distance)))

        return results
