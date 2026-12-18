"""LangGraph wiring plus a small service layer used by the API.

    intake -> [kyc | credit | aml] (parallel) -> compliance -> decide -> || HITL || -> execute

`interrupt_before=["execute"]` pauses every run before any side effect. The run
resumes only when an officer posts a review.
"""
from __future__ import annotations

import uuid

from langgraph.graph import END, START, StateGraph

from agentkit.checkpoint import get_checkpointer
from agentkit.observability import start_run, traced

from .agents import aml_agent, compliance_agent, credit_risk_agent, decision_agent, intake, kyc_agent
from .audit import get_events, record_event
from .state import LoanState
from .tools import registry


@traced("execute_actions")
def execute(state: LoanState) -> dict:
    officer, decision, app = state.get("officer") or {}, state["decision"], state["applicant"]
    app_id = state["application_id"]
    officer_id = officer.get("officer_id") or "officer"
    final = officer.get("final_outcome") or decision["outcome"]
    actions = []
    roles = {"officer"}

    if officer.get("approved") and final == "approve":
        r = registry.call("disburse_loan", {"application_id": app_id, "customer_id": app["customer_id"], "amount": app["loan_amount"]},
                          roles=roles, idempotency_key=app_id)
        actions.append({"action": "disburse_loan", "ok": r.ok, "output": r.output, "replayed": r.replayed})
        record_event(app_id, officer_id, "tool:disburse_loan", {"ok": r.ok, "replayed": r.replayed, "output": r.output})
        msg = "Your loan has been approved and disbursed."
    elif final == "refer":
        msg = "Your application needs additional verification. Our team will contact you."
    else:
        msg = "We are unable to approve your application at this time."

    if officer.get("file_sar") and "file_sar" in decision["recommended_actions"]:
        r = registry.call("file_sar", {"application_id": app_id, "customer_id": app["customer_id"],
                                       "flags": state["aml"]["flags"], "narrative": "; ".join(state["aml"]["evidence"])},
                          roles=roles, idempotency_key=app_id)
        actions.append({"action": "file_sar", "ok": r.ok, "output": r.output, "replayed": r.replayed})
        record_event(app_id, officer_id, "tool:file_sar", {"ok": r.ok, "replayed": r.replayed, "output": r.output})

    r = registry.call("notify_applicant", {"customer_id": app["customer_id"], "message": msg}, roles=roles, idempotency_key=app_id)
    actions.append({"action": "notify_applicant", "ok": r.ok, "replayed": r.replayed})
    record_event(app_id, officer_id, "tool:notify_applicant", {"ok": r.ok, "replayed": r.replayed, "output": r.output})
    return {"actions": actions}


def build_graph(checkpointer=None):
    g = StateGraph(LoanState)
    g.add_node("intake", intake)
    g.add_node("kyc", kyc_agent)
    g.add_node("credit", credit_risk_agent)
    g.add_node("aml", aml_agent)
    g.add_node("compliance", compliance_agent)
    g.add_node("decide", decision_agent)
    g.add_node("execute", execute)
    g.add_edge(START, "intake")
    for branch in ("kyc", "credit", "aml"):
        g.add_edge("intake", branch)           # fan-out: run in parallel
    g.add_edge(["kyc", "credit", "aml"], "compliance")  # join: waits for all three
    g.add_edge("compliance", "decide")
    g.add_edge("decide", "execute")
    g.add_edge("execute", END)
    return g.compile(checkpointer=checkpointer or get_checkpointer(), interrupt_before=["execute"])


class LoanService:
    def __init__(self, graph=None):
        self.graph = graph or build_graph()
        self.index: dict[str, dict] = {}  # application_id -> {thread_id, customer_id}

    def _cfg(self, app_id: str) -> dict:
        return {"configurable": {"thread_id": self.index[app_id]["thread_id"]}}

    def submit(self, application: dict, application_id: str | None = None) -> dict:
        app_id = application_id or f"APP-{uuid.uuid4().hex[:6].upper()}"
        self.index[app_id] = {"thread_id": uuid.uuid4().hex, "customer_id": application["applicant"]["customer_id"]}
        record_event(
            app_id,
            application["applicant"]["customer_id"],
            "submit",
            {
                "customer_id": application["applicant"]["customer_id"],
                "loan_amount": application["applicant"]["loan_amount"],
                "tenure_months": application["applicant"]["tenure_months"],
            },
        )
        with start_run(app_id) as run:
            self.graph.invoke({"application_id": app_id, **application}, self._cfg(app_id))
        out = self.view(app_id)
        out["trace"] = run.summary()
        return out

    def status(self, app_id: str) -> str:
        snap = self.graph.get_state(self._cfg(app_id))
        return "awaiting_approval" if snap.next == ("execute",) else "closed"

    def view(self, app_id: str) -> dict:
        v = self.graph.get_state(self._cfg(app_id)).values
        return {
            "application_id": app_id, "status": self.status(app_id), "decision": v.get("decision"),
            "kyc": v.get("kyc"), "credit": v.get("credit"), "aml": v.get("aml"),
            "compliance": v.get("compliance"), "actions": v.get("actions", []), "audit": get_events(app_id),
        }

    def pending(self) -> list[dict]:
        return [self.view(a) for a in self.index if self.status(a) == "awaiting_approval"]

    def review(self, app_id: str, officer: dict) -> dict:
        if self.status(app_id) != "awaiting_approval":
            raise ValueError(f"{app_id} is not awaiting approval")
        record_event(
            app_id,
            officer.get("officer_id", "officer"),
            "officer_review",
            {
                "approved": officer.get("approved"),
                "final_outcome": officer.get("final_outcome"),
                "file_sar": officer.get("file_sar", False),
                "note": officer.get("note", ""),
            },
        )
        cfg = self._cfg(app_id)
        self.graph.update_state(cfg, {"officer": officer})
        with start_run(app_id):
            self.graph.invoke(None, cfg)
        return self.view(app_id)
