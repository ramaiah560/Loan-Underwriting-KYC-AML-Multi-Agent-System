"""The specialist agents. Each is a LangGraph node: (state) -> partial state update.

Rule-based checks make the decisions (auditable, deterministic). The LLM is
used only to explain them, and it only ever sees redacted text.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from datetime import date, datetime
from pathlib import Path

from agentkit.config import env
from agentkit.llm import get_llm
from agentkit.observability import traced
from agentkit.rag import HybridRetriever
from agentkit.security import check_input, redact_pii

from .audit import record_event
from .bureau_client import bureau_lookup
from .data import POLICIES
from .state import LoanState

PAN_RE = re.compile(r"PAN:\s*([A-Z0-9]+)")
HIGH_RISK_COUNTRIES = {"KP", "IR", "MM"}  # FATF call-for-action list; keep updated
CASH_THRESHOLD = 50000
ANNUAL_RATE = 0.12
CREDIT_FEATURES = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "emp_length_num",
    "inq_last_6mths",
    "delinq_2yrs",
    "term_months",
]
AML_FEATURES = [
    "amount_zscore",
    "cash_in_out_ratio",
    "transfers_24h",
    "balance_drain_ratio",
]
_policy_index = HybridRetriever(POLICIES)

FLAG_QUERIES = {
    "name_mismatch": "applicant name mismatch identity proof bank statement",
    "id_expired": "identity documents expired valid date",
    "invalid_pan": "PAN format letters digits",
    "missing_address": "identity documents address",
    "dti_exceeded": "debt-to-income monthly obligations EMI income",
    "low_bureau_score": "minimum bureau score eligible",
    "recent_default": "default last 24 months",
    "structuring": "cash deposits structured below reporting threshold",
    "high_risk_jurisdiction": "transfers FATF high-risk jurisdictions",
    "rapid_movement": "large credits followed quickly outward transfers layering",
    "anomaly_score_high": "anomalous transaction velocity cash-in out balance drain peer activity AML review",
}


def _field(text: str, label: str) -> str | None:
    m = re.search(rf"{label}:\s*(.+)", text)
    return m.group(1).strip() if m else None


def emi(principal: float, months: int, annual_rate: float = ANNUAL_RATE) -> float:
    r = annual_rate / 12
    return principal * r * (1 + r) ** months / ((1 + r) ** months - 1)


@traced("intake")
def intake(state: LoanState) -> dict:
    redacted, found = {}, {}
    for name, text in state["documents"].items():
        res = redact_pii(text)
        redacted[name] = res.text
        for k, v in res.found.items():
            found[k] = found.get(k, 0) + v
    guard = check_input(state["applicant"].get("purpose", ""), max_chars=500)
    record_event(
        state["application_id"],
        "intake",
        "intake_result",
        {"pii_found": found, "guardrail_allowed": guard.allowed, "reasons": guard.reasons},
    )
    return {"redacted_documents": redacted, "pii_found": found}


@traced("kyc_agent")
def kyc_agent(state: LoanState) -> dict:
    """Runs on raw documents locally: identity data never leaves the bank."""
    docs, app = state["documents"], state["applicant"]
    idp, bank = docs.get("id_proof", ""), docs.get("bank_statement", "")
    issues, checks = [], {}

    pan = (PAN_RE.search(idp).group(1) if PAN_RE.search(idp) else "")
    checks["pan_format"] = bool(re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", pan))
    if not checks["pan_format"]:
        issues.append("invalid_pan")

    names = {app["name"].lower(), (_field(idp, "Name") or "").lower(), (_field(bank, "Account holder") or "").lower()}
    checks["name_consistent"] = len(names) == 1
    if not checks["name_consistent"]:
        issues.append("name_mismatch")

    checks["address_present"] = bool(_field(idp, "Address"))
    if not checks["address_present"]:
        issues.append("missing_address")

    valid_till = _field(idp, "Valid till")
    try:
        checks["id_valid"] = datetime.strptime(valid_till or "", "%Y-%m-%d").date() >= date.today()
    except ValueError:
        checks["id_valid"] = False
    if not checks["id_valid"]:
        issues.append("id_expired")

    status = "pass" if not issues else "fail"
    kyc = {"status": status, "pan": pan, "checks": checks, "issues": issues}
    record_event(state["application_id"], "kyc_agent", "kyc_result", {"status": status, "checks": checks, "issues": issues})
    return {"kyc": kyc}


def _top_shap_factors(model, X, row_vals: list[float], features: list[str], top_k: int = 3) -> list[dict]:
    import numpy as np

    contribs = None
    try:
        import shap

        if "XGB" in type(model).__name__ or "Tree" in type(model).__name__ or "Forest" in type(model).__name__:
            vals = shap.TreeExplainer(model).shap_values(X)
        else:
            vals = shap.Explainer(model, np.asarray([row_vals], dtype=float))(X).values
        if isinstance(vals, list):
            vals = vals[1] if len(vals) > 1 else vals[0]
        arr = np.asarray(vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
        contribs = arr[0]
    except Exception:
        if hasattr(model, "coef_"):
            contribs = np.asarray(model.coef_[0], dtype=float) * np.asarray(row_vals, dtype=float)
        elif hasattr(model, "feature_importances_"):
            contribs = np.asarray(model.feature_importances_, dtype=float) * np.asarray(row_vals, dtype=float)
        else:
            contribs = np.zeros(len(features), dtype=float)

    ranked = sorted(zip(features, contribs), key=lambda kv: abs(float(kv[1])), reverse=True)[:top_k]
    return [{"feature": f, "contribution": round(float(v), 4)} for f, v in ranked]


def _score_with_credit_model(app: dict, report: dict, dti: float) -> tuple[float, list[dict]] | None:
    if env("CREDIT_MODEL") != "xgboost":
        return None
    default_path = Path(__file__).resolve().parents[1] / "ml" / "credit_model.joblib"
    model_path = Path(env("CREDIT_MODEL_PATH") or default_path)
    if not model_path.exists():
        return None

    import joblib
    import numpy as np

    bundle = joblib.load(model_path)
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    features = bundle.get("features", CREDIT_FEATURES) if isinstance(bundle, dict) else CREDIT_FEATURES
    feature_map = {
        "loan_amnt": float(app["loan_amount"]),
        "annual_inc": float(app["monthly_income"]) * 12.0,
        "dti": float(dti),
        "fico_range_low": float(report["score"]),
        "emp_length_num": float(app["years_employed"]),
        "inq_last_6mths": float(report["enquiries_6m"]),
        "delinq_2yrs": float(report["defaults_24m"]),
        "term_months": float(app["tenure_months"]),
    }
    row_vals = [feature_map[f] for f in features]
    X = np.asarray([row_vals], dtype=float)
    if hasattr(model, "feature_names_in_"):
        try:
            import pandas as pd

            X = pd.DataFrame([row_vals], columns=features)
        except ImportError:
            pass
    pd_val = float(model.predict_proba(X)[0][1])
    factors = _top_shap_factors(model, X, row_vals, list(features), top_k=3)
    return pd_val, factors


@traced("credit_risk_agent")
def credit_risk_agent(state: LoanState) -> dict:
    app = state["applicant"]
    pan_m = PAN_RE.search(state["documents"].get("id_proof", ""))
    report = bureau_lookup(pan_m.group(1) if pan_m else "UNKNOWN", app["name"])  # A2A call
    new_emi = emi(app["loan_amount"], app["tenure_months"])
    dti = (app["existing_emi"] + new_emi) / app["monthly_income"]

    ml_res = _score_with_credit_model(app, report, dti)
    if ml_res is not None:
        pd_val, factors = ml_res
    else:
        z = (
            -4.0
            + 3.5 * max(0.0, dti - 0.3)
            + (750 - report["score"]) / 60
            + 1.2 * report["defaults_24m"]
            + 0.15 * report["enquiries_6m"]
            - 0.1 * min(app["years_employed"], 10)
        )
        pd_val = 1 / (1 + math.exp(-z))
        factors = []

    band = "low" if pd_val < 0.08 else "medium" if pd_val < 0.2 else "high"
    flags = []
    if dti > 0.5:
        flags.append("dti_exceeded")
    if report["score"] < 650:
        flags.append("low_bureau_score")
    if report["defaults_24m"] > 0:
        flags.append("recent_default")
    credit = {
        "bureau": report, "new_emi": round(new_emi, 2), "dti": round(dti, 3),
        "probability_of_default": round(pd_val, 4), "risk_band": band, "flags": flags,
    }
    if factors:
        credit["factors"] = factors
    record_event(state["application_id"], "credit_risk_agent", "credit_result", credit)
    return {"credit": credit}


def compute_account_features(txns: list[dict]) -> dict[str, float]:
    """Compute account-level AML features for anomaly detection."""
    if not txns:
        return {f: 0.0 for f in AML_FEATURES}
    amounts = [float(t.get("amount", 0.0)) for t in txns]
    if len(amounts) >= 2:
        mean_amt = statistics.mean(amounts)
        std_amt = statistics.pstdev(amounts)
        amount_zscore = max((abs(a - mean_amt) / std_amt) for a in amounts) if std_amt > 0 else 0.0
    else:
        amount_zscore = 0.0

    cash_in = sum(float(t.get("amount", 0.0)) for t in txns if t.get("channel") == "cash" and t.get("type") == "credit")
    cash_out = sum(float(t.get("amount", 0.0)) for t in txns if t.get("channel") == "cash" and t.get("type") == "debit")
    cash_in_out_ratio = cash_in / (cash_out + 1.0)

    debit_dates = sorted(date.fromisoformat(t["date"]) for t in txns if t.get("type") == "debit" and t.get("date"))
    transfers_24h = 0
    left = 0
    for right, d in enumerate(debit_dates):
        while (d - debit_dates[left]).days > 1:
            left += 1
        transfers_24h = max(transfers_24h, right - left + 1)

    total_credits = sum(float(t.get("amount", 0.0)) for t in txns if t.get("type") == "credit")
    max_debit = max((float(t.get("amount", 0.0)) for t in txns if t.get("type") == "debit"), default=0.0)
    balance_drain_ratio = max_debit / max(total_credits, 1.0)
    return {
        "amount_zscore": float(amount_zscore),
        "cash_in_out_ratio": float(cash_in_out_ratio),
        "transfers_24h": float(transfers_24h),
        "balance_drain_ratio": float(balance_drain_ratio),
    }


def _score_with_aml_model(txns: list[dict]) -> tuple[float, float] | None:
    if env("AML_MODEL") != "iforest" or not txns:
        return None
    default_path = Path(__file__).resolve().parents[1] / "ml" / "aml_model.joblib"
    model_path = Path(env("AML_MODEL_PATH") or default_path)
    if not model_path.exists():
        return None

    import joblib
    import numpy as np

    bundle = joblib.load(model_path)
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    features = bundle.get("features", AML_FEATURES) if isinstance(bundle, dict) else AML_FEATURES
    threshold = float(bundle.get("threshold", 0.5)) if isinstance(bundle, dict) else 0.5
    feat_map = compute_account_features(txns)
    X = np.asarray([[feat_map[f] for f in features]], dtype=float)
    score = float(-model.score_samples(X)[0])
    return score, threshold


@traced("aml_agent")
def aml_agent(state: LoanState) -> dict:
    txns = state.get("transactions", [])
    flags, evidence = [], []
    near_threshold = [t for t in txns if t["channel"] == "cash" and t["type"] == "credit" and 0.9 * CASH_THRESHOLD <= t["amount"] < CASH_THRESHOLD]
    if len(near_threshold) >= 3:
        flags.append("structuring")
        evidence.append(f"{len(near_threshold)} cash deposits between 45,000 and 49,999")
    risky = [t for t in txns if t.get("country") in HIGH_RISK_COUNTRIES]
    if risky:
        flags.append("high_risk_jurisdiction")
        evidence.append(f"{len(risky)} transfer(s) involving {sorted({t['country'] for t in risky})}")
    credits = [t["amount"] for t in txns if t["type"] == "credit"]
    if credits:
        med = statistics.median(credits)
        for c in [t for t in txns if t["type"] == "credit" and t["amount"] > 5 * med]:
            out = [d for d in txns if d["type"] == "debit" and d["amount"] >= 0.9 * c["amount"]
                   and 0 <= (date.fromisoformat(d["date"]) - date.fromisoformat(c["date"])).days <= 2]
            if out:
                flags.append("rapid_movement")
                evidence.append(f"credit of {c['amount']} moved out within 2 days")
                break

    aml_ml = _score_with_aml_model(txns)
    if aml_ml is not None:
        score, threshold = aml_ml
        if score >= threshold:
            flags.append("anomaly_score_high")
            evidence.append(f"anomaly score {score:.3f} in top 1% (threshold {threshold:.3f})")

    risk = "high" if len(flags) >= 2 else "medium" if flags else "low"
    aml = {"risk": risk, "flags": flags, "evidence": evidence}
    record_event(state["application_id"], "aml_agent", "aml_result", aml)
    return {"aml": aml}


@traced("compliance_agent")
def compliance_agent(state: LoanState) -> dict:
    """Ground every flag in a policy clause (RAG) so the decision is explainable."""
    flags = state["kyc"]["issues"] + state["credit"]["flags"] + state["aml"]["flags"]
    citations = []
    for flag in flags:
        hits = _policy_index.search(FLAG_QUERIES.get(flag, flag), k=1)
        if hits:
            citations.append({"flag": flag, "policy_id": hits[0].doc.id, "text": hits[0].doc.text})
    compliance = {"flags": flags, "citations": citations}
    record_event(
        state["application_id"],
        "compliance_agent",
        "compliance_result",
        {"flags": flags, "policy_ids": [c["policy_id"] for c in citations]},
    )
    return {"compliance": compliance}


@traced("decision_agent")
def decision_agent(state: LoanState) -> dict:
    kyc, credit, aml = state["kyc"], state["credit"], state["aml"]
    reasons, actions = [], []
    if aml["risk"] == "high":
        outcome = "refer"
        reasons.append("high AML risk: " + ", ".join(aml["flags"]))
        actions.append("file_sar")
    elif kyc["status"] == "fail":
        outcome = "refer"
        reasons.append("KYC issues: " + ", ".join(kyc["issues"]))
        actions.append("request_documents")
    elif credit["risk_band"] == "high" or credit["flags"]:
        outcome = "reject"
        reasons.append(f"credit risk {credit['risk_band']} (PD {credit['probability_of_default']:.1%}); flags: {', '.join(credit['flags']) or 'none'}")
    else:
        outcome = "approve"
        reasons.append(f"credit risk {credit['risk_band']} (PD {credit['probability_of_default']:.1%}), DTI {credit['dti']:.0%}, KYC passed, AML {aml['risk']}")
        actions.append("disburse_loan")

    facts = {  # no names, PANs or contact data: only derived facts
        "application_id": state["application_id"], "outcome": outcome, "reasons": reasons,
        "policies": [c["policy_id"] for c in state["compliance"]["citations"]],
    }
    template = f"Recommendation: {outcome.upper()}. " + " ".join(r[0].upper() + r[1:] + "." for r in reasons)
    if facts["policies"]:
        template += " Relevant policy clauses: " + ", ".join(facts["policies"]) + "."
    explanation = get_llm().chat(
        [("system", "You assist a credit officer. Explain the recommendation in at most 3 sentences using only these facts. Cite policy ids."),
         ("user", json.dumps(facts))],
        fallback=lambda: template,
    )
    decision = {"outcome": outcome, "reasons": reasons, "recommended_actions": actions, "explanation": explanation}
    record_event(
        state["application_id"],
        "decision_agent",
        "decision_result",
        {"outcome": outcome, "reasons": reasons, "recommended_actions": actions},
    )
    return {"decision": decision}
