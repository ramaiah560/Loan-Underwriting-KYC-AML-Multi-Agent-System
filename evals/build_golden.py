"""Generate a 200-case synthetic golden evaluation set with known outcomes.

    python evals/build_golden.py

Writes:
  - evals/golden_apps.json  (application payloads keyed by id)
  - evals/golden.jsonl      (labels: id, expected, must_contain)
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from credit_bureau.app import _synthetic  # noqa: E402
from loan_agent.agents import HIGH_RISK_COUNTRIES, emi  # noqa: E402
from loan_agent.data import BUREAU_RECORDS, SAMPLE_APPLICATIONS, _normal_txns  # noqa: E402

FIRST_NAMES = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Ananya", "Vikram", "Neha", "Siddharth", "Isha"]
LAST_NAMES = ["Sharma", "Patel", "Iyer", "Verma", "Nair", "Reddy", "Gupta", "Bose", "Kulkarni", "Joshi"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Chennai", "Pune", "Hyderabad", "Kolkata", "Kochi"]
PURPOSES = ["home renovation", "education", "medical expenses", "car purchase", "business expansion", "debt consolidation"]


def _mine_pans() -> dict[str, list[str]]:
    """Find synthetic PANs bucketed by credit_bureau._synthetic output."""
    buckets: dict[str, list[str]] = {"prime": [], "low_score": [], "default": []}
    i = 0
    while min(len(v) for v in buckets.values()) < 80:
        a = chr(65 + (i // (26 * 26)) % 26)
        b = chr(65 + (i // 26) % 26)
        c = chr(65 + i % 26)
        pan = f"SYN{a}{b}{i % 10000:04d}{c}"
        i += 1
        if pan in BUREAU_RECORDS:
            continue
        rec = _synthetic(pan)
        if rec["defaults_24m"] > 0:
            buckets["default"].append(pan)
        elif rec["score"] < 650:
            buckets["low_score"].append(pan)
        elif rec["score"] >= 740 and rec["enquiries_6m"] <= 2:
            buckets["prime"].append(pan)
    return buckets


def _expected_outcome(app: dict, docs: dict, txns: list[dict], bureau: dict) -> tuple[str, list[str]]:
    """Compute exact expected outcome and flags from the deterministic rules."""
    kyc_flags: list[str] = []
    idp, bank = docs["id_proof"], docs["bank_statement"]
    pan_line = next((ln for ln in idp.splitlines() if ln.startswith("PAN:")), "")
    pan = pan_line.split(":", 1)[1].strip() if ":" in pan_line else ""
    if len(pan) != 10 or not (pan[:5].isalpha() and pan[5:9].isdigit() and pan[9].isalpha()):
        kyc_flags.append("invalid_pan")
    id_name = next((ln.split(":", 1)[1].strip() for ln in idp.splitlines() if ln.startswith("Name:")), "")
    bank_name = next((ln.split(":", 1)[1].strip() for ln in bank.splitlines() if ln.startswith("Account holder:")), "")
    if len({app["name"].lower(), id_name.lower(), bank_name.lower()}) != 1:
        kyc_flags.append("name_mismatch")
    if not any(ln.startswith("Address:") for ln in idp.splitlines()):
        kyc_flags.append("missing_address")
    valid_till = next((ln.split(":", 1)[1].strip() for ln in idp.splitlines() if ln.startswith("Valid till:")), "")
    if not valid_till or valid_till < "2026-01-01":
        kyc_flags.append("id_expired")

    new_emi = emi(app["loan_amount"], app["tenure_months"])
    dti = (app["existing_emi"] + new_emi) / app["monthly_income"]
    z = (
        -4.0
        + 3.5 * max(0.0, dti - 0.3)
        + (750 - bureau["score"]) / 60
        + 1.2 * bureau["defaults_24m"]
        + 0.15 * bureau["enquiries_6m"]
        - 0.1 * min(app["years_employed"], 10)
    )
    pd = 1 / (1 + math.exp(-z))
    band = "low" if pd < 0.08 else "medium" if pd < 0.2 else "high"
    credit_flags: list[str] = []
    if dti > 0.5:
        credit_flags.append("dti_exceeded")
    if bureau["score"] < 650:
        credit_flags.append("low_bureau_score")
    if bureau["defaults_24m"] > 0:
        credit_flags.append("recent_default")

    aml_flags: list[str] = []
    near = [t for t in txns if t["channel"] == "cash" and t["type"] == "credit" and 45000 <= t["amount"] < 50000]
    if len(near) >= 3:
        aml_flags.append("structuring")
    if any(t.get("country") in HIGH_RISK_COUNTRIES for t in txns):
        aml_flags.append("high_risk_jurisdiction")
    import statistics
    from datetime import date

    credits = [t["amount"] for t in txns if t["type"] == "credit"]
    if credits:
        med = statistics.median(credits)
        for c in [t for t in txns if t["type"] == "credit" and t["amount"] > 5 * med]:
            out = [
                d for d in txns
                if d["type"] == "debit" and d["amount"] >= 0.9 * c["amount"]
                and 0 <= (date.fromisoformat(d["date"]) - date.fromisoformat(c["date"])).days <= 2
            ]
            if out:
                aml_flags.append("rapid_movement")
                break

    if len(aml_flags) >= 2:
        outcome = "refer"
    elif kyc_flags:
        outcome = "refer"
    elif band == "high" or credit_flags:
        outcome = "reject"
    else:
        outcome = "approve"
    return outcome, kyc_flags + credit_flags + aml_flags


def build_golden(n: int = 200, seed: int = 42) -> tuple[dict[str, dict], list[dict]]:
    rng = random.Random(seed)
    pans = _mine_pans()
    apps: dict[str, dict] = {}
    cases: list[dict] = []

    # Include the 4 canonical sample cases first
    sample_expected = {
        "APP-1001": ("approve", []),
        "APP-1002": ("reject", ["dti_exceeded", "low_bureau_score", "recent_default"]),
        "APP-1003": ("refer", ["structuring", "high_risk_jurisdiction"]),
        "APP-1004": ("refer", ["name_mismatch", "id_expired"]),
    }
    for app_id, payload in SAMPLE_APPLICATIONS.items():
        apps[app_id] = payload
        exp, must = sample_expected[app_id]
        cases.append({"id": app_id, "expected": exp, "must_contain": must})

    # Generate remaining 196 balanced cases across approve, reject, refer-kyc, refer-aml
    scenarios = (
        ["approve"] * 68
        + ["reject_dti", "reject_score", "reject_default", "reject_combo"] * 15
        + ["refer_kyc_name", "refer_kyc_expired", "refer_kyc_pan", "refer_kyc_addr"] * 9
        + ["refer_aml_struct_hr", "refer_aml_rapid_hr", "refer_aml_all"] * 10
        + ["approve"] * 2
    )
    scenarios = scenarios[: n - len(SAMPLE_APPLICATIONS)]
    rng.shuffle(scenarios)

    for idx, kind in enumerate(scenarios, start=len(SAMPLE_APPLICATIONS) + 1):
        app_id = f"GOLD-{idx:04d}"
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        city = rng.choice(CITIES)
        purpose = rng.choice(PURPOSES)
        income = rng.choice([80000, 100000, 120000, 150000, 200000])
        tenure = rng.choice([36, 48, 60])
        years_emp = rng.randint(2, 12)
        existing_emi = rng.choice([0, 5000, 10000])
        loan_amount = rng.choice([300000, 500000, 700000])
        pan = rng.choice(pans["prime"])
        valid_till = "2031-06-30"
        bank_name = name
        address_line = f"Address: {rng.randint(1, 99)} Main Road, {city}\n"
        txns = _normal_txns(income)

        if kind == "approve":
            loan_amount = int(income * 4)  # comfortable DTI (~10-15%)
        elif kind == "reject_dti":
            income = 40000
            loan_amount = 1800000
            tenure = 36
            existing_emi = 15000
            txns = _normal_txns(income)
        elif kind == "reject_score":
            pan = rng.choice(pans["low_score"])
        elif kind == "reject_default":
            pan = rng.choice(pans["default"])
        elif kind == "reject_combo":
            income = 45000
            loan_amount = 1600000
            tenure = 36
            pan = rng.choice(pans["low_score"])
            txns = _normal_txns(income)
        elif kind == "refer_kyc_name":
            bank_name = f"{name.split()[0]} Alias"
        elif kind == "refer_kyc_expired":
            valid_till = "2022-04-01"
        elif kind == "refer_kyc_pan":
            pan = "BADPAN123"
        elif kind == "refer_kyc_addr":
            address_line = ""
        elif kind == "refer_aml_struct_hr":
            txns = txns + [
                {"date": "2026-11-05", "amount": 48500, "type": "credit", "channel": "cash", "country": "IN"},
                {"date": "2026-11-08", "amount": 49000, "type": "credit", "channel": "cash", "country": "IN"},
                {"date": "2026-11-12", "amount": 47500, "type": "credit", "channel": "cash", "country": "IN"},
                {"date": "2026-11-18", "amount": 150000, "type": "debit", "channel": "swift", "country": rng.choice(sorted(HIGH_RISK_COUNTRIES))},
            ]
        elif kind == "refer_aml_rapid_hr":
            big_amt = income * 12
            txns = txns + [
                {"date": "2026-11-15", "amount": big_amt, "type": "credit", "channel": "neft", "country": "IN"},
                {"date": "2026-11-16", "amount": int(big_amt * 0.95), "type": "debit", "channel": "swift", "country": rng.choice(sorted(HIGH_RISK_COUNTRIES))},
            ]
        elif kind == "refer_aml_all":
            big_amt = income * 12
            txns = txns + [
                {"date": "2026-11-04", "amount": 49000, "type": "credit", "channel": "cash", "country": "IN"},
                {"date": "2026-11-06", "amount": 48000, "type": "credit", "channel": "cash", "country": "IN"},
                {"date": "2026-11-09", "amount": 47000, "type": "credit", "channel": "cash", "country": "IN"},
                {"date": "2026-11-15", "amount": big_amt, "type": "credit", "channel": "neft", "country": "IN"},
                {"date": "2026-11-16", "amount": int(big_amt * 0.95), "type": "debit", "channel": "swift", "country": "IR"},
            ]

        applicant = {
            "customer_id": f"CUST-{idx:04d}",
            "name": name,
            "monthly_income": income,
            "loan_amount": loan_amount,
            "tenure_months": tenure,
            "existing_emi": existing_emi,
            "years_employed": years_emp,
            "purpose": purpose,
        }
        documents = {
            "id_proof": f"Name: {name}\nPAN: {pan}\nDOB: 1991-03-14\n{address_line}Valid till: {valid_till}",
            "bank_statement": f"Account holder: {bank_name}\nEmail: user{idx}@example.com\nPhone: 98765{idx:05d}\nMonthly salary credit {income}",
        }
        bureau = BUREAU_RECORDS.get(pan) or _synthetic(pan)
        exp, must = _expected_outcome(applicant, documents, txns, bureau)
        apps[app_id] = {"applicant": applicant, "documents": documents, "transactions": txns}
        cases.append({"id": app_id, "expected": exp, "must_contain": must})

    return apps, cases


if __name__ == "__main__":
    evals_dir = Path(__file__).parent
    apps, cases = build_golden(200)
    (evals_dir / "golden_apps.json").write_text(json.dumps(apps, indent=2), encoding="utf-8")
    (evals_dir / "golden.jsonl").write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} golden applications to {evals_dir}")
