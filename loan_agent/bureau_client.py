"""Credit bureau access over A2A.

BUREAU_URL set   -> real HTTP call to the separate bureau service (docker compose).
BUREAU_URL unset -> the same A2A protocol, served in-process (tests, quick demos).
"""
from __future__ import annotations

from functools import lru_cache

from agentkit.a2a import A2AClient
from agentkit.config import env


@lru_cache(maxsize=1)
def _client() -> A2AClient:
    url = env("BUREAU_URL")
    if url:
        return A2AClient(url)
    from fastapi.testclient import TestClient

    from credit_bureau.app import app

    return A2AClient("", http=TestClient(app))


def bureau_lookup(pan: str, name: str) -> dict:
    client = _client()
    task = client.send(text=f"credit report for {name}", data={"pan": pan})
    state = task["status"]["state"]
    if state != "completed":
        raise RuntimeError(f"bureau task ended in state {state}")
    return A2AClient.artifact_data(task)
