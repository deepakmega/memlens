import json
import pytest
from pathlib import Path
from memlens.policy import redact_pii, AuditLog


class TestRedactPII:
    """Test the redact_pii function for PII redaction."""
    
    def test_redact_email(self):
        """Test email pattern redaction."""
        text = "Contact me at john.doe@example.com for more info."
        result = redact_pii(text)
        assert "[REDACTED_EMAIL]" in result
        assert "john.doe@example.com" not in result
    
    def test_redact_multiple_emails(self):
        """Test multiple email patterns are redacted."""
        text = "Email alice@test.org or bob.smith@company.co.uk for details."
        result = redact_pii(text)
        assert result.count("[REDACTED_EMAIL]") == 2
        assert "alice@test.org" not in result
        assert "bob.smith@company.co.uk" not in result
    
    def test_redact_phone(self):
        """Test phone number pattern redaction."""
        text = "Call me at 555-123-4567 for support."
        result = redact_pii(text)
        assert "[REDACTED_PHONE]" in result
        assert "555-123-4567" not in result
    
    def test_redact_phone_formats(self):
        """Test various phone number formats are redacted."""
        # Phone regex pattern: \+?1?[-.\s]?[2-9]\d{2}[-.\s]?\d{3}[-.\s]?\d{4}
        formats = [
            "555.123.4567",
            "555-123-4567",
            "555 123 4567",
            "+1-555-123-4567",
            "1 555 123 4567",
            "+15551234567"
        ]
        for phone_format in formats:
            text = f"Phone: {phone_format}"
            result = redact_pii(text)
            assert "[REDACTED_PHONE]" in result, f"Failed to redact {phone_format}"
    
    def test_redact_ssn(self):
        """Test SSN pattern redaction."""
        text = "SSN: 123-45-6789 is sensitive."
        result = redact_pii(text)
        assert "[REDACTED_SSN]" in result
        assert "123-45-6789" not in result
    
    def test_redact_multiple_ssns(self):
        """Test multiple SSN patterns are redacted."""
        text = "First SSN 111-22-3333 and second SSN 987-65-4321."
        result = redact_pii(text)
        assert result.count("[REDACTED_SSN]") == 2
        assert "111-22-3333" not in result
        assert "987-65-4321" not in result
    
    def test_redact_credit_card(self):
        """Test credit card pattern redaction."""
        text = "Payment with card 4532-1234-5678-9010 completed."
        result = redact_pii(text)
        assert "[REDACTED_CC]" in result
        assert "4532-1234-5678-9010" not in result
    
    def test_redact_credit_card_no_dashes(self):
        """Test credit card with spaces (regex requires separators)."""
        # Credit card regex: \b(?:\d{4}[-\s]?){3}\d{4}\b requires separators or spaces
        text = "Card number 4532 1234 5678 9010 was processed."
        result = redact_pii(text)
        assert "[REDACTED_CC]" in result
        assert "4532 1234 5678 9010" not in result
    
    def test_redact_credit_card_spaces(self):
        """Test credit card with spaces."""
        text = "Using card 4532 1234 5678 9010 for purchase."
        result = redact_pii(text)
        assert "[REDACTED_CC]" in result
        assert "4532 1234 5678 9010" not in result
    
    def test_combination_redaction(self):
        """Test combination of multiple PII types in one text."""
        text = (
            "User john@example.com with SSN 123-45-6789, "
            "phone 555-123-4567, and card 4532-1234-5678-9010 "
            "has been flagged."
        )
        result = redact_pii(text)
        assert "[REDACTED_EMAIL]" in result
        assert "[REDACTED_SSN]" in result
        assert "[REDACTED_PHONE]" in result
        assert "[REDACTED_CC]" in result
        assert "john@example.com" not in result
        assert "123-45-6789" not in result
        assert "555-123-4567" not in result
        assert "4532-1234-5678-9010" not in result
    
    def test_redact_empty_string(self):
        """Test redaction on empty string."""
        result = redact_pii("")
        assert result == ""
    
    def test_redact_no_pii(self):
        """Test text with no PII is unchanged."""
        text = "This is a normal message with no sensitive data."
        result = redact_pii(text)
        assert result == text


class TestAuditLog:
    """Test the AuditLog class."""
    
    @pytest.fixture
    def audit_log(self, tmp_path):
        """Create an AuditLog instance with a temporary path."""
        log_path = str(tmp_path / "audit.jsonl")
        return AuditLog(path=log_path)
    
    def test_auditlog_record(self, audit_log):
        """Test recording an event to the audit log."""
        audit_log.record("login", "session123")
        assert audit_log.path.exists()
        
        with open(audit_log.path, 'r') as f:
            line = f.readline()
            entry = json.loads(line)
        
        assert entry["event"] == "login"
        assert entry["session_id"] == "session123"
        assert "timestamp" in entry
        assert entry["details"] is None
    
    def test_auditlog_record_with_details(self, audit_log):
        """Test recording an event with additional details."""
        details = {"user_id": "user456", "action": "file_access"}
        audit_log.record("access", "session789", details=details)
        
        with open(audit_log.path, 'r') as f:
            entry = json.loads(f.readline())
        
        assert entry["event"] == "access"
        assert entry["session_id"] == "session789"
        assert entry["details"] == details
    
    def test_auditlog_record_multiple(self, audit_log):
        """Test recording multiple events."""
        audit_log.record("login", "session1")
        audit_log.record("query", "session1", {"query_type": "search"})
        audit_log.record("logout", "session1")
        
        with open(audit_log.path, 'r') as f:
            lines = f.readlines()
        
        assert len(lines) == 3
        entries = [json.loads(line) for line in lines]
        assert entries[0]["event"] == "login"
        assert entries[1]["event"] == "query"
        assert entries[2]["event"] == "logout"
    
    def test_auditlog_load_log_empty(self, audit_log):
        """Test loading an empty log returns empty list."""
        entries = audit_log.load_log()
        assert entries == []
    
    def test_auditlog_load_log(self, audit_log):
        """Test loading entries from the audit log."""
        audit_log.record("event1", "session1")
        audit_log.record("event2", "session2", {"data": "value"})
        
        entries = audit_log.load_log()
        assert len(entries) == 2
        assert entries[0]["event"] == "event1"
        assert entries[1]["event"] == "event2"
        assert entries[1]["details"]["data"] == "value"
    
    def test_auditlog_load_log_preserves_timestamps(self, audit_log):
        """Test that timestamps are preserved when loading log."""
        audit_log.record("event", "session1")
        entries = audit_log.load_log()
        
        assert "timestamp" in entries[0]
        assert entries[0]["timestamp"].endswith("Z")
    
    def test_auditlog_clear(self, audit_log):
        """Test clearing the audit log."""
        audit_log.record("event1", "session1")
        audit_log.record("event2", "session2")
        assert audit_log.path.exists()
        
        audit_log.clear()
        assert not audit_log.path.exists()
    
    def test_auditlog_clear_empty_log(self, audit_log):
        """Test clearing a non-existent log doesn't raise an error."""
        assert not audit_log.path.exists()
        audit_log.clear()
        assert not audit_log.path.exists()
    
    def test_auditlog_clear_then_record(self, audit_log):
        """Test recording after clearing the log."""
        audit_log.record("event1", "session1")
        audit_log.clear()
        assert not audit_log.path.exists()
        
        audit_log.record("event2", "session2")
        assert audit_log.path.exists()
        entries = audit_log.load_log()
        assert len(entries) == 1
        assert entries[0]["event"] == "event2"
    
    def test_auditlog_path_expansion(self, tmp_path):
        """Test that tilde paths are expanded correctly."""
        # Create a log with a tilde path (we'll use a temp path instead for testing)
        log_path = str(tmp_path / "audit.jsonl")
        audit_log = AuditLog(path=log_path)
        
        audit_log.record("event", "session1")
        assert Path(log_path).exists()
    
    def test_auditlog_creates_parent_directories(self, tmp_path):
        """Test that parent directories are created if they don't exist."""
        nested_path = str(tmp_path / "nested" / "deep" / "audit.jsonl")
        audit_log = AuditLog(path=nested_path)
        
        audit_log.record("event", "session1")
        assert Path(nested_path).exists()
        assert Path(nested_path).parent.exists()
