import json
import re
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


def redact_pii(text: str) -> str:
    """Redact personally identifiable information from text."""
    text = re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', '[REDACTED_EMAIL]', text)
    text = re.sub(r'\+?1?[-.\s]?[2-9]\d{2}[-.\s]?\d{3}[-.\s]?\d{4}', '[REDACTED_PHONE]', text)
    text = re.sub(r'\d{3}-\d{2}-\d{4}', '[REDACTED_SSN]', text)
    text = re.sub(r'\b(?:\d{4}[-\s]?){3}\d{4}\b', '[REDACTED_CC]', text)
    return text


class AuditLog:
    def __init__(self, path: str = "~/.memlens/audit.jsonl") -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
    
    def record(self, event: str, session_id: str, details: Optional[dict] = None) -> None:
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "event": event,
            "session_id": session_id,
            "details": details
        }
        with open(self.path, 'a') as f:
            f.write(json.dumps(entry) + '\n')
    
    def load_log(self) -> list[dict]:
        if not self.path.exists():
            return []
        
        entries = []
        with open(self.path, 'r') as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))
        return entries
    
    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
