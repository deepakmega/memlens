import os
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .store import MemoryStore
from .embeddings import LocalEmbedder, chunk_text, embed_chunks
from .search import MemoryIndex
from .policy import redact_pii, AuditLog

app = FastAPI(title="memlens API", version="0.1.0")

# Default store path
STORE_PATH = os.getenv("MEMLENS_STORE_PATH", "~/.memlens")


class StoreRequest(BaseModel):
    session_id: str
    text: str
    metadata: dict = {}


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class StoreResponse(BaseModel):
    session_id: str
    chunks: int
    original_length: int
    redacted_length: int


class SearchResultItem(BaseModel):
    chunk: str
    score: float
    session_id: str
    offset: int


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]
    count: int


@app.post("/store", response_model=StoreResponse)
def store_session(request: StoreRequest) -> StoreResponse:
    """Store a new session with PII redaction, chunking, and embedding."""
    try:
        store_instance = MemoryStore(STORE_PATH)
        audit_log = AuditLog(str(Path(STORE_PATH).expanduser() / "audit.jsonl"))
        embedder = LocalEmbedder()
        index = MemoryIndex()

        # Redact PII
        redacted_text = redact_pii(request.text)

        # Chunk and embed
        chunks = chunk_text(redacted_text)
        vectors = embed_chunks(chunks, embedder)

        # Save to git store
        store_instance.save_session(request.session_id, redacted_text, request.metadata)

        # Build and save index
        index.build(chunks, vectors, request.session_id)
        index_path = Path(STORE_PATH).expanduser() / "indices" / request.session_id
        index.save_index(str(index_path))

        # Record audit log
        audit_log.record(
            "store_api",
            request.session_id,
            {
                "original_length": len(request.text),
                "redacted_length": len(redacted_text),
                "chunks": len(chunks),
            },
        )

        return StoreResponse(
            session_id=request.session_id,
            chunks=len(chunks),
            original_length=len(request.text),
            redacted_length=len(redacted_text),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error storing session: {str(e)}")


@app.get("/search", response_model=SearchResponse)
def search_sessions(query: str, top_k: int = 5) -> SearchResponse:
    """Search stored memories for relevant chunks."""
    try:
        store_instance = MemoryStore(STORE_PATH)
        embedder = LocalEmbedder()

        # Get all sessions
        sessions = store_instance.list_sessions()
        if not sessions:
            return SearchResponse(query=query, results=[], count=0)

        # Load all indices and search
        all_results = []
        for session_id in sessions:
            index_path = Path(STORE_PATH).expanduser() / "indices" / session_id
            if index_path.exists():
                try:
                    index = MemoryIndex()
                    index.load_index(str(index_path))
                    query_vector = embedder.embed(query)
                    results = index.query(query_vector, top_k)
                    all_results.extend(results)
                except Exception:
                    continue

        # Sort by score and limit to top_k
        all_results.sort(key=lambda r: r.score, reverse=True)
        all_results = all_results[:top_k]

        # Convert to response format
        result_items = [
            SearchResultItem(
                chunk=result.chunk,
                score=result.score,
                session_id=result.session_id,
                offset=result.offset,
            )
            for result in all_results
        ]

        return SearchResponse(query=query, results=result_items, count=len(result_items))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error searching: {str(e)}")


@app.get("/health")
def health_check() -> dict:
    """Health check endpoint."""
    return {"status": "ok", "service": "memlens"}


@app.get("/audit")
def get_audit_log() -> dict:
    """Get the audit log."""
    try:
        audit_log = AuditLog(
            str(Path(STORE_PATH).expanduser() / "audit.jsonl")
        )
        entries = audit_log.load_log()
        return {"count": len(entries), "entries": entries}
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error loading audit log: {str(e)}"
        )
