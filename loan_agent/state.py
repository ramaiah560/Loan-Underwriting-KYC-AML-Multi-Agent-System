from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class LoanState(TypedDict, total=False):
    application_id: str
    applicant: dict
    documents: dict[str, str]          # raw documents: stay inside the trusted boundary
    transactions: list[dict]
    redacted_documents: dict[str, str]  # safe to send to an external LLM
    pii_found: dict
    kyc: dict
    credit: dict
    aml: dict
    compliance: dict
    decision: dict
    officer: dict
    # parallel branches append to these, so they need reducers
    actions: Annotated[list[dict], operator.add]
