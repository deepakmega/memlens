import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from git import Repo

logger = logging.getLogger(__name__)


class MemoryStore:
    """Git-native memory store for session management."""

    def __init__(self, repo_path: str = "~/.memlens") -> None:
        """
        Initialize the MemoryStore.

        Args:
            repo_path: Path to the git repository (supports ~ expansion)
        """
        self.repo_path = Path(repo_path).expanduser()
        self.memories_dir = self.repo_path / "memories"
        self._init_repo()

    def _init_repo(self) -> None:
        """Initialize git repository if it doesn't exist."""
        if not self.repo_path.exists():
            self.repo_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created repository directory: {self.repo_path}")

        if not (self.repo_path / ".git").exists():
            self.repo = Repo.init(self.repo_path)
            logger.info(f"Initialized git repository at: {self.repo_path}")
        else:
            self.repo = Repo(self.repo_path)
            logger.info(f"Opened existing git repository at: {self.repo_path}")

        self.memories_dir.mkdir(parents=True, exist_ok=True)

    def save_session(
        self, id: str, text: str, metadata: Optional[dict] = None
    ) -> None:
        """
        Save a session to the memory store.

        Args:
            id: Session identifier
            text: Session text content
            metadata: Optional metadata dictionary
        """
        if metadata is None:
            metadata = {}

        session_data = {
            "text": text,
            "metadata": metadata,
            "timestamp": datetime.utcnow().isoformat(),
        }

        session_file = self.memories_dir / f"{id}.json"
        with open(session_file, "w") as f:
            json.dump(session_data, f, indent=2)

        logger.info(f"Saved session: {id}")

        # Stage and commit using relative path
        relative_path = session_file.relative_to(self.repo_path)
        self.repo.index.add([str(relative_path)])
        self.repo.index.commit(f"Store session {id}")
        logger.info(f"Committed session: {id}")

    def load_session(self, id: str) -> dict:
        """
        Load a session from the memory store.

        Args:
            id: Session identifier

        Returns:
            Session data dictionary

        Raises:
            FileNotFoundError: If session not found
        """
        session_file = self.memories_dir / f"{id}.json"

        if not session_file.exists():
            raise FileNotFoundError(f"Session not found: {id}")

        with open(session_file, "r") as f:
            session_data = json.load(f)

        logger.info(f"Loaded session: {id}")
        return session_data

    def list_sessions(self) -> list[str]:
        """
        List all available session IDs.

        Returns:
            List of session identifiers
        """
        if not self.memories_dir.exists():
            return []

        session_ids = [
            f.stem for f in self.memories_dir.glob("*.json")
        ]
        logger.info(f"Listed {len(session_ids)} sessions")
        return sorted(session_ids)

    def diff(self, ref_a: str, ref_b: str) -> str:
        """
        Get unified diff between two git references.

        Args:
            ref_a: First git reference (commit, branch, tag)
            ref_b: Second git reference

        Returns:
            Unified diff string

        Raises:
            ValueError: If references don't exist
        """
        try:
            # Validate that both refs exist
            self.repo.commit(ref_a)
            self.repo.commit(ref_b)

            # Get the diff
            diff = self.repo.git.diff(ref_a, ref_b, unified=3)
            logger.info(f"Generated diff between {ref_a} and {ref_b}")
            return diff
        except Exception as e:
            raise ValueError(f"Invalid git references: {ref_a}, {ref_b}") from e
