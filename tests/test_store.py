import json
import pytest
from pathlib import Path

from memlens.store import MemoryStore


class TestMemoryStore:
    """Tests for the MemoryStore class."""

    def test_save_and_load_session(self, tmp_store):
        """Save a session, then load it and verify the content matches."""
        session_id = "test_session_1"
        session_text = "This is a test session with some content."
        
        # Save the session
        tmp_store.save_session(session_id, session_text)
        
        # Load the session
        loaded = tmp_store.load_session(session_id)
        
        # Verify content
        assert loaded["text"] == session_text
        assert "timestamp" in loaded
        assert isinstance(loaded["metadata"], dict)
        assert loaded["metadata"] == {}

    def test_list_sessions(self, tmp_store):
        """Save multiple sessions and verify list_sessions returns all of them."""
        session_ids = ["session_a", "session_b", "session_c"]
        
        # Save multiple sessions
        for session_id in session_ids:
            tmp_store.save_session(session_id, f"Content for {session_id}")
        
        # List sessions
        listed = tmp_store.list_sessions()
        
        # Verify all sessions are listed and sorted
        assert set(listed) == set(session_ids)
        assert listed == sorted(session_ids)
        assert len(listed) == 3

    def test_load_nonexistent_session(self, tmp_store):
        """Verify FileNotFoundError is raised when loading a session that doesn't exist."""
        with pytest.raises(FileNotFoundError) as excinfo:
            tmp_store.load_session("nonexistent_session")
        
        assert "nonexistent_session" in str(excinfo.value)

    def test_save_with_metadata(self, tmp_store):
        """Save session with metadata and verify it's preserved."""
        session_id = "session_with_meta"
        session_text = "Content with metadata"
        metadata = {
            "user": "test_user",
            "tags": ["important", "review"],
            "priority": 5
        }
        
        # Save with metadata
        tmp_store.save_session(session_id, session_text, metadata=metadata)
        
        # Load and verify
        loaded = tmp_store.load_session(session_id)
        
        assert loaded["text"] == session_text
        assert loaded["metadata"] == metadata
        assert loaded["metadata"]["user"] == "test_user"
        assert loaded["metadata"]["tags"] == ["important", "review"]
        assert loaded["metadata"]["priority"] == 5

    def test_diff(self, tmp_store):
        """Create two commits (save two sessions) and verify diff returns a non-empty diff string."""
        # Save first session
        tmp_store.save_session("session_1", "Initial content for session 1")
        first_commit = tmp_store.repo.head.commit.hexsha
        
        # Save second session
        tmp_store.save_session("session_2", "Content for session 2")
        second_commit = tmp_store.repo.head.commit.hexsha
        
        # Get diff between commits
        diff = tmp_store.diff(first_commit, second_commit)
        
        # Verify diff is non-empty and contains expected content
        assert isinstance(diff, str)
        assert len(diff) > 0
        assert "session_2" in diff

    def test_diff_with_commit_refs(self, tmp_store):
        """Test diff using HEAD~1 and HEAD references."""
        # Save first session
        tmp_store.save_session("first", "First content")
        
        # Save second session
        tmp_store.save_session("second", "Second content")
        
        # Get diff using HEAD references
        diff = tmp_store.diff("HEAD~1", "HEAD")
        
        # Verify diff
        assert isinstance(diff, str)
        assert len(diff) > 0

    def test_diff_invalid_refs_raises_error(self, tmp_store):
        """Verify ValueError is raised for invalid git references."""
        tmp_store.save_session("session_1", "Some content")
        
        with pytest.raises(ValueError) as excinfo:
            tmp_store.diff("invalid_ref_a", "invalid_ref_b")
        
        assert "Invalid git references" in str(excinfo.value)

    def test_empty_list_sessions(self, tmp_path):
        """Test list_sessions returns empty list for new repository."""
        store = MemoryStore(repo_path=str(tmp_path / "empty_store"))
        
        listed = store.list_sessions()
        
        assert listed == []

    def test_session_file_is_json(self, tmp_store):
        """Verify saved session is valid JSON file."""
        session_id = "json_test"
        metadata = {"key": "value"}
        
        tmp_store.save_session(session_id, "Test content", metadata=metadata)
        
        # Read the file directly and verify it's valid JSON
        session_file = tmp_store.memories_dir / f"{session_id}.json"
        assert session_file.exists()
        
        with open(session_file, "r") as f:
            content = json.load(f)
        
        assert "text" in content
        assert "metadata" in content
        assert "timestamp" in content

    def test_multiple_saves_to_same_session(self, tmp_store):
        """Test that saving to the same session ID overwrites the previous version."""
        session_id = "overwrite_test"
        
        # Save first version
        tmp_store.save_session(session_id, "Version 1")
        loaded_v1 = tmp_store.load_session(session_id)
        
        # Save second version (overwrite)
        tmp_store.save_session(session_id, "Version 2")
        loaded_v2 = tmp_store.load_session(session_id)
        
        # Verify the content changed
        assert loaded_v1["text"] == "Version 1"
        assert loaded_v2["text"] == "Version 2"
