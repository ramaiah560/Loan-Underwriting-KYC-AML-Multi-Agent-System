"""Test setup: repo root on sys.path, offline LLM mode, test JWT secret."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("LLM_MODE", "offline")   # tests never call a real LLM
os.environ.setdefault("JWT_SECRET", "test-secret-that-is-at-least-32-bytes-long")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{Path(tempfile.gettempdir()) / 'loan_agent_test_audit.db'}")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
