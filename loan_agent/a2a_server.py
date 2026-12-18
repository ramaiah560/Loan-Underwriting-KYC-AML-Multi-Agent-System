"""Expose the underwriting agent over A2A (for the Enterprise Agent Hub or any A2A client).

    uvicorn loan_agent.a2a_server:app --port 9001
    curl localhost:9001/.well-known/agent.json
"""
from __future__ import annotations

from agentkit.a2a import AgentCard, AgentSkill, InputRequired, build_a2a_router
from agentkit.api import create_app
from agentkit.config import env

from .data import SAMPLE_APPLICATIONS
from .graph import LoanService

CARD = AgentCard(
    name="banking-agent",
    description="Loan underwriting with KYC, credit risk and AML checks",
    url=env("PUBLIC_URL", "http://localhost:9001"),
    skills=[AgentSkill(id="banking", name="Loan underwriting", description="Assess a loan application: KYC, credit, AML, decision",
                       tags=["loan", "credit", "kyc", "aml", "bank", "application", "underwriting"],
                       examples=["Assess loan application APP-1003"])],
)
service = LoanService()


def handle(text: str, data: dict, history: list) -> dict:
    sample = data.get("sample_id") or next((s for s in SAMPLE_APPLICATIONS if s in text.upper()), None)
    if not sample and not data.get("application"):
        raise InputRequired(f"Which application? Send data.sample_id (one of {list(SAMPLE_APPLICATIONS)}) or data.application.")
    out = service.submit(data.get("application") or SAMPLE_APPLICATIONS[sample], application_id=sample)
    # only derived facts leave the service: no names, PANs or contact data
    return {"application_id": out["application_id"], "status": out["status"], "outcome": out["decision"]["outcome"],
            "explanation": out["decision"]["explanation"]}


app = create_app("banking-agent (A2A)")
app.include_router(build_a2a_router(CARD, handle))
