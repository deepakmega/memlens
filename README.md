# memlens

**Git-native LLM memory manager: store, search, and audit your conversation history with semantic search and automatic PII redaction.**

[![PyPI](https://img.shields.io/badge/PyPI-v0.1.0-blue)](https://pypi.org/project/memlens) [![Python 3.11+](https://img.shields.io/badge/Python-3.11+-green)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

<!-- Demo GIF/screenshot placeholder — add demo or screenshot here -->

## Why memlens?

- **Forget context leakage** — Store LLM conversations safely in git with automatic PII redaction (emails, phone numbers, SSNs, credit cards, API keys)
- **Search like a human** — Semantic search across all your sessions using FAISS or Annoy vector indices; find relevant memories by meaning, not keywords
- **Audit everything** — Complete audit trail of all store/search/diff operations with timestamps and details

## Install

**Base installation** (uses OpenAI or Anthropic embeddings):
```bash
pip install memlens
```

**With local embeddings** (run `all-MiniLM-L6-v2` locally, no API key needed):
```bash
pip install "memlens[embeddings]"
```

## Quickstart

Initialize your memory store and run five core commands:

```bash
# Initialize store at ~/.memlens
mkdir -p ~/.memlens && cd ~/.memlens && git init

# Store a conversation
memlens store \
  --session-id chat-001 \
  --text "User: What's your favorite framework? Assistant: FastAPI for APIs."

# Search across all sessions
memlens search "What framework do you recommend?"

# Compare two snapshots
memlens diff --from HEAD~1 --to HEAD

# View the audit log
memlens audit

# Launch the REST API
memlens serve --host 127.0.0.1 --port 8000
```

## Features

✨ **Git-versioned storage** — All memories stored as JSON snapshots with full commit history  
🔐 **PII auto-redaction** — Removes emails, phone numbers, SSNs, credit cards, API keys  
🔍 **Semantic search** — FAISS vector indices for fast similarity matching  
🌐 **REST API** — FastAPI endpoints for `POST /store`, `GET /search`, `GET /health`, `GET /audit`  
🔌 **Multi-backend embeddings** — OpenAI, Anthropic, or local `sentence-transformers`  
📦 **Vector DB support** — FAISS (default) or Annoy for large-scale indexing  
📋 **Complete audit log** — JSONL-based audit trail with timestamps and metadata  

## Examples

### CLI

```bash
# Store a multi-turn conversation
memlens store \
  --session-id user-jane-session-42 \
  --text "Jane: explain RAG. Assistant: Retrieval-augmented generation combines..." \
  --metadata '{"user": "jane@example.com", "timestamp": "2025-01-15T10:30:00Z"}'

# Search with custom result limit
memlens search "How do I use embeddings?" --top-k 10
```

### REST API

```bash
# Start the server
memlens serve --port 8000 &

# Store via curl
curl -X POST http://127.0.0.1:8000/store \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "api-session-001",
    "text": "User asked about deployment. I explained Docker.",
    "metadata": {"source": "api"}
  }'

# Search via curl
curl "http://127.0.0.1:8000/search?query=How+do+I+deploy+my+app&top_k=5"

# Health check
curl http://127.0.0.1:8000/health

# Audit log
curl http://127.0.0.1:8000/audit
```

## Roadmap

- [ ] **Cloud sync** — Optionally push memory stores to cloud storage (S3, GCS)
- [ ] **Web UI** — Interactive dashboard to search and visualize memories
- [ ] **RAG integration** — Direct LLM context injection for RAG pipelines
- [ ] **Plugin hooks** — Custom PII redaction rules and chunking strategies

## Contributing

We welcome contributions! Here's how to get started:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Install dev dependencies: `pip install -e ".[dev]"`
4. Run tests: `pytest tests/`
5. Submit a pull request

## License

MIT License — see [LICENSE](LICENSE) for details.