import os
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .store import MemoryStore
from .embeddings import LocalEmbedder, chunk_text, embed_chunks
from .search import MemoryIndex
from .policy import redact_pii, AuditLog

app = typer.Typer(help="memlens - Git-native memory manager with semantic search")
console = Console()

# Default store path
STORE_PATH = os.getenv("MEMLENS_STORE_PATH", "~/.memlens")


@app.command()
def store(
    session_id: str = typer.Option(..., "--session-id", help="Unique session identifier"),
    text: str = typer.Option(..., "--text", help="Session text content"),
    metadata: str = typer.Option("{}", "--metadata", help="JSON metadata"),
) -> None:
    """Store a new session with PII redaction, chunking, and embedding."""
    try:
        store_instance = MemoryStore(STORE_PATH)
        audit_log = AuditLog(str(Path(STORE_PATH).expanduser() / "audit.jsonl"))
        embedder = LocalEmbedder()
        index = MemoryIndex()

        # Parse metadata
        try:
            meta = json.loads(metadata)
        except json.JSONDecodeError:
            meta = {}

        # Redact PII
        redacted_text = redact_pii(text)

        # Chunk and embed
        chunks = chunk_text(redacted_text)
        vectors = embed_chunks(chunks, embedder)

        # Save to git store
        store_instance.save_session(session_id, redacted_text, meta)

        # Build and save index
        index.build(chunks, vectors, session_id)
        index_path = Path(STORE_PATH).expanduser() / "indices" / session_id
        index.save_index(str(index_path))

        # Record audit log
        audit_log.record(
            "store",
            session_id,
            {
                "original_length": len(text),
                "redacted_length": len(redacted_text),
                "chunks": len(chunks),
            },
        )

        console.print(f"[green]✓[/green] Stored session: {session_id}")
        console.print(f"  Chunks: {len(chunks)}")
        console.print(f"  Original length: {len(text)}")
        console.print(f"  Redacted length: {len(redacted_text)}")

    except Exception as e:
        console.print(f"[red]✗ Error storing session:[/red] {e}", style="bold red")
        raise typer.Exit(1)


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(5, "--top-k", help="Number of results to return"),
) -> None:
    """Search stored memories for relevant chunks."""
    try:
        store_instance = MemoryStore(STORE_PATH)
        embedder = LocalEmbedder()

        # Get all sessions
        sessions = store_instance.list_sessions()
        if not sessions:
            console.print("[yellow]No sessions found[/yellow]")
            return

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

        if not all_results:
            console.print("[yellow]No results found[/yellow]")
            return

        # Display results in rich table
        table = Table(title="Search Results")
        table.add_column("Score", style="cyan")
        table.add_column("Session", style="magenta")
        table.add_column("Chunk", style="green")

        for result in all_results:
            # Truncate chunk for display
            chunk_display = (
                result.chunk[:60] + "..."
                if len(result.chunk) > 60
                else result.chunk
            )
            table.add_row(
                f"{result.score:.4f}",
                result.session_id,
                chunk_display,
            )

        console.print(table)

    except Exception as e:
        console.print(
            f"[red]✗ Error searching:[/red] {e}",
            style="bold red",
        )
        raise typer.Exit(1)


@app.command()
def diff(
    ref_a: str = typer.Option("HEAD~1", "--from", help="First git reference"),
    ref_b: str = typer.Option("HEAD", "--to", help="Second git reference"),
) -> None:
    """Show git diff between two snapshots."""
    try:
        store_instance = MemoryStore(STORE_PATH)
        diff_output = store_instance.diff(ref_a, ref_b)

        if diff_output:
            console.print(diff_output)
        else:
            console.print("[yellow]No differences found[/yellow]")

    except ValueError as e:
        console.print(f"[red]✗ Error:[/red] {e}", style="bold red")
        raise typer.Exit(1)
    except Exception as e:
        console.print(
            f"[red]✗ Error showing diff:[/red] {e}",
            style="bold red",
        )
        raise typer.Exit(1)


@app.command()
def audit() -> None:
    """Print the audit log as a rich table."""
    try:
        audit_log = AuditLog(str(Path(STORE_PATH).expanduser() / "audit.jsonl"))
        entries = audit_log.load_log()

        if not entries:
            console.print("[yellow]Audit log is empty[/yellow]")
            return

        # Display in rich table
        table = Table(title="Audit Log")
        table.add_column("Timestamp", style="cyan")
        table.add_column("Event", style="magenta")
        table.add_column("Session ID", style="green")
        table.add_column("Details", style="yellow")

        for entry in entries:
            details = json.dumps(entry.get("details", {}), indent=0) if entry.get(
                "details"
            ) else ""
            # Truncate details
            details_display = (
                details[:40] + "..." if len(details) > 40 else details
            )
            table.add_row(
                entry.get("timestamp", ""),
                entry.get("event", ""),
                entry.get("session_id", ""),
                details_display,
            )

        console.print(table)

    except Exception as e:
        console.print(
            f"[red]✗ Error loading audit log:[/red] {e}",
            style="bold red",
        )
        raise typer.Exit(1)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Server host"),
    port: int = typer.Option(8000, "--port", help="Server port"),
) -> None:
    """Launch FastAPI server for REST API."""
    try:
        import uvicorn

        from .api import app as fastapi_app

        console.print(
            f"[cyan]Starting memlens API server on {host}:{port}[/cyan]"
        )
        uvicorn.run(fastapi_app, host=host, port=port)
    except ImportError:
        console.print(
            "[red]uvicorn is required to run the server[/red]",
            style="bold red",
        )
        raise typer.Exit(1)
    except Exception as e:
        console.print(
            f"[red]✗ Error starting server:[/red] {e}",
            style="bold red",
        )
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
