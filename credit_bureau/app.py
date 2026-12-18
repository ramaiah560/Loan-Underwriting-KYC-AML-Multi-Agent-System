"""Credit bureau agent: a separate service the underwriting system reaches over A2A.

Run on its own:  uvicorn credit_bureau.app:app --port 8100
Agent Card:      GET http://localhost:8100/.well-known/agent.json
"""
from __future__ import annotations

import hashlib

from agentkit.a2a import AgentCard, AgentSkill, InputRequired, build_a2a_router
from agentkit.api import create_app
from agentkit.config import env
from loan_agent.data import BUREAU_RECORDS

CARD = AgentCard(
    name="credit-bureau-agent",
    description="Returns a synthetic credit report (score, active loans, defaults, enquiries) for a PAN.",
    url=env("BUREAU_PUBLIC_URL", "http://localhost:8100"),
    skills=[
        AgentSkill(
            id="credit_report",
            name="Credit report",
            description="Credit report for an individual identified by PAN",
            tags=["credit", "bureau", "banking"],
            examples=["credit report for PAN ABCPK1234M"],
        )
    ],
)


def _synthetic(pan: str) -> dict:
    h = int(hashlib.sha256(pan.encode()).hexdigest(), 16)
    return {"score": 600 + h % 250, "active_loans": h % 4, "defaults_24m": int(h % 10 == 0), "enquiries_6m": h % 5}


def handle(text: str, data: dict, history: list[dict]) -> dict:
    pan = (data.get("pan") or "").upper()
    if not pan:
        raise InputRequired("Provide the applicant PAN to pull a credit report.")
    record = BUREAU_RECORDS.get(pan) or _synthetic(pan)
    return {"pan": pan, **record, "source": "synthetic-bureau"}


app = create_app("Credit Bureau Agent", "A2A server returning synthetic credit reports")
app.include_router(build_a2a_router(CARD, handle))
