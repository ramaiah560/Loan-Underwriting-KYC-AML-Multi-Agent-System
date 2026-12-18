"""REST API. Roles: applicant (own case only), officer (review + actions), auditor (read-only)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, ValidationError

from agentkit.api import create_app
from agentkit.security import Principal, require_roles

from .audit import get_events, verify_chain
from .data import SAMPLE_APPLICATIONS
from .graph import LoanService
from .ocr import extract_text
from .tools import LEDGER, SAR_FILINGS

app = create_app("Loan Underwriting Agent", "Multi-agent KYC / credit / AML underwriting with HITL approval")
service = LoanService()


class Applicant(BaseModel):
    customer_id: str
    name: str
    monthly_income: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    tenure_months: int = Field(gt=0, le=360)
    existing_emi: float = Field(ge=0)
    years_employed: float = Field(ge=0)
    purpose: str = Field(max_length=500)


class Application(BaseModel):
    applicant: Applicant
    documents: dict[str, str]
    transactions: list[dict] = []


class OfficerReview(BaseModel):
    approved: bool
    final_outcome: Literal["approve", "reject", "refer"] | None = None
    file_sar: bool = False
    note: str = ""


def _check_owner(app_id: str, p: Principal) -> None:
    if app_id not in service.index:
        raise HTTPException(404, "application not found")
    if "applicant" in p.roles and not ({"officer", "auditor"} & p.roles):
        if service.index[app_id]["customer_id"] != p.sub:
            raise HTTPException(403, "applicants can only see their own application")


@app.post("/applications")
def submit(body: Application, p: Principal = Depends(require_roles("applicant", "officer"))) -> dict:
    if "applicant" in p.roles and "officer" not in p.roles and body.applicant.customer_id != p.sub:
        raise HTTPException(403, "applicants can only apply for themselves")
    return service.submit(body.model_dump())


@app.post("/applications/upload")
async def upload_application(
    id_proof: UploadFile = File(...),
    bank_statement: UploadFile = File(...),
    applicant: str = Form(...),
    transactions: str = Form("[]"),
    p: Principal = Depends(require_roles("applicant", "officer")),
) -> dict:
    try:
        applicant_obj = Applicant.model_validate_json(applicant)
    except ValidationError as exc:
        raise HTTPException(422, f"invalid applicant json: {exc.errors()}") from exc
    try:
        txns = json.loads(transactions)
        if not isinstance(txns, list):
            raise ValueError("transactions must be a JSON array")
    except ValueError as exc:
        raise HTTPException(422, f"invalid transactions json: {exc}") from exc

    if "applicant" in p.roles and "officer" not in p.roles and applicant_obj.customer_id != p.sub:
        raise HTTPException(403, "applicants can only apply for themselves")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        id_path = tmp_dir / f"id_proof{Path(id_proof.filename or 'id_proof.txt').suffix or '.txt'}"
        bank_path = tmp_dir / f"bank_statement{Path(bank_statement.filename or 'bank_statement.txt').suffix or '.txt'}"
        id_path.write_bytes(await id_proof.read())
        bank_path.write_bytes(await bank_statement.read())
        documents = {
            "id_proof": extract_text(str(id_path)),
            "bank_statement": extract_text(str(bank_path)),
        }

    return service.submit({"applicant": applicant_obj.model_dump(), "documents": documents, "transactions": txns})


@app.post("/applications/sample/{sample_id}")
def submit_sample(sample_id: str, p: Principal = Depends(require_roles("officer"))) -> dict:
    if sample_id not in SAMPLE_APPLICATIONS:
        raise HTTPException(404, f"samples: {list(SAMPLE_APPLICATIONS)}")
    return service.submit(SAMPLE_APPLICATIONS[sample_id], application_id=sample_id)


@app.get("/applications/{app_id}")
def get_application(app_id: str, p: Principal = Depends(require_roles("applicant", "officer", "auditor"))) -> dict:
    _check_owner(app_id, p)
    view = service.view(app_id)
    if "applicant" in p.roles and not ({"officer", "auditor"} & p.roles):
        return {"application_id": app_id, "status": view["status"], "outcome": (view["decision"] or {}).get("outcome")}
    return view


@app.get("/approvals")
def approvals(p: Principal = Depends(require_roles("officer"))) -> list[dict]:
    return service.pending()


@app.post("/approvals/{app_id}")
def review(app_id: str, body: OfficerReview, p: Principal = Depends(require_roles("officer"))) -> dict:
    if app_id not in service.index:
        raise HTTPException(404, "application not found")
    try:
        return service.review(app_id, {**body.model_dump(), "officer_id": p.sub})
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/audit")
def audit(p: Principal = Depends(require_roles("auditor", "officer"))) -> dict:
    return {
        "applications": {a: get_events(a) for a in service.index},
        "ledger": LEDGER,
        "sar_filings": SAR_FILINGS,
        "chain_valid": verify_chain(),
    }


@app.get("/audit/{application_id}")
def audit_application(application_id: str, p: Principal = Depends(require_roles("auditor", "officer"))) -> dict:
    events = get_events(application_id)
    if not events and application_id not in service.index:
        raise HTTPException(404, "application not found")
    return {"application_id": application_id, "events": events, "chain_valid": verify_chain()}
