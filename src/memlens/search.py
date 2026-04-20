from dataclasses import dataclass
from pathlib import Path
import pickle
import numpy as np
import faiss


@dataclass
class SearchResult:
    chunk: str
    score: float
    session_id: str
    offset: int


class MemoryIndex:
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self._index: faiss.Index | None = None
        self._chunks: list[str] = []
        self._metadata: dict = {
            "session_ids": [],
            "offsets": []
        }

    def build(self, chunks: list[str], vectors: list[np.ndarray], session_id: str = "default") -> None:
        vectors_array = np.ascontiguousarray(np.array(vectors, dtype=np.float32))
        self._index = faiss.IndexFlatIP(self.dimension)
        self._index.add(vectors_array)
        self._chunks = chunks
        self._metadata = {
            "session_ids": [session_id] * len(chunks),
            "offsets": list(range(len(chunks)))
        }

    def query(self, query_vector: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if self._index is None:
            raise ValueError("Index not built. Call build() first.")

        query_vector = np.ascontiguousarray(query_vector.reshape(1, -1).astype(np.float32))
        scores, indices = self._index.search(query_vector, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                results.append(SearchResult(
                    chunk=self._chunks[idx],
                    score=float(score),
                    session_id=self._metadata["session_ids"][idx],
                    offset=self._metadata["offsets"][idx]
                ))
        return results

    def save_index(self, path: str) -> None:
        path_obj = Path(path)
        path_obj.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(path_obj / "index.faiss"))

        with open(path_obj / "chunks.pkl", "wb") as f:
            pickle.dump(self._chunks, f)

        with open(path_obj / "metadata.pkl", "wb") as f:
            pickle.dump(self._metadata, f)

    def load_index(self, path: str) -> None:
        path_obj = Path(path)

        self._index = faiss.read_index(str(path_obj / "index.faiss"))

        with open(path_obj / "chunks.pkl", "rb") as f:
            self._chunks = pickle.load(f)

        with open(path_obj / "metadata.pkl", "rb") as f:
            self._metadata = pickle.load(f)
