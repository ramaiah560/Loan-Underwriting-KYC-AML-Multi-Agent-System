"""Side-effecting tools. All are idempotent and role-gated.

The ledgers are in memory for the starter; swap for real core-banking / regulator
APIs. Because the registry stores results by idempotency key, a retried graph
step can never pay a loan twice or file the same report twice.
"""
from __future__ import annotations

import time

from pydantic import BaseModel, Field

from agentkit.tools import IdempotencyStore, ToolRegistry

registry = ToolRegistry(idempotency=IdempotencyStore(), backoff_s=0.1)
LEDGER: list[dict] = []
SAR_FILINGS: list[dict] = []
NOTIFICATIONS: list[dict] = []


class DisburseArgs(BaseModel):
    application_id: str
    customer_id: str
    amount: float = Field(gt=0)


class SarArgs(BaseModel):
    application_id: str
    customer_id: str
    flags: list[str]
    narrative: str


class NotifyArgs(BaseModel):
    customer_id: str
    message: str


@registry.tool("Disburse an approved loan to the customer's account", idempotent=True, roles={"officer", "system"}, tags={"payment"})
def disburse_loan(args: DisburseArgs) -> dict:
    entry = {"txn_id": f"DSB-{len(LEDGER) + 1:05d}", **args.model_dump(), "ts": time.time()}
    LEDGER.append(entry)
    return entry


@registry.tool("File a suspicious transaction report with the regulator", idempotent=True, roles={"officer"}, tags={"aml", "report"})
def file_sar(args: SarArgs) -> dict:
    entry = {"sar_id": f"SAR-{len(SAR_FILINGS) + 1:05d}", **args.model_dump(), "ts": time.time()}
    SAR_FILINGS.append(entry)
    return entry


@registry.tool("Send a notification to the applicant", idempotent=True, roles={"officer", "system"}, tags={"notify"})
def notify_applicant(args: NotifyArgs) -> dict:
    entry = {**args.model_dump(), "ts": time.time()}
    NOTIFICATIONS.append(entry)
    return entry
