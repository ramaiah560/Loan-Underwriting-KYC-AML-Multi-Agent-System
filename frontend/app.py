"""Streamlit officer review console for Loan Underwriting Agent.

Run:
    make ui   # or: streamlit run frontend/app.py
"""
from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_URL = os.getenv("LOAN_API_URL", "http://localhost:8001")


def login_officer(api_url: str, username: str, client: Any = None) -> str:
    """Authenticate as an officer via /auth/token and return the bearer token."""
    http = client or httpx
    resp = http.post(f"{api_url.rstrip('/')}/auth/token", json={"username": username, "roles": ["officer"]})
    resp.raise_for_status()
    return resp.json()["access_token"]


def fetch_pending(api_url: str, token: str, client: Any = None) -> list[dict]:
    """Fetch all applications awaiting officer approval."""
    http = client or httpx
    resp = http.get(f"{api_url.rstrip('/')}/approvals", headers={"Authorization": f"Bearer {token}"})
    resp.raise_for_status()
    return resp.json()


def submit_sample_case(api_url: str, token: str, sample_id: str, client: Any = None) -> dict:
    """Submit one of the built-in sample applications for quick demoing."""
    http = client or httpx
    resp = http.post(
        f"{api_url.rstrip('/')}/applications/sample/{sample_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    resp.raise_for_status()
    return resp.json()


def post_review(
    api_url: str,
    token: str,
    app_id: str,
    *,
    approved: bool,
    final_outcome: str,
    file_sar: bool = False,
    note: str = "",
    client: Any = None,
) -> dict:
    """Submit an officer review decision to POST /approvals/{app_id}."""
    http = client or httpx
    resp = http.post(
        f"{api_url.rstrip('/')}/approvals/{app_id}",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "approved": approved,
            "final_outcome": final_outcome,
            "file_sar": file_sar,
            "note": note,
        },
    )
    resp.raise_for_status()
    return resp.json()


def render_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="Loan Officer Console", layout="wide")
    st.title("Loan Underwriting — Officer Console")

    with st.sidebar:
        st.header("Officer Login")
        api_url = st.text_input("API URL", value=DEFAULT_API_URL)
        username = st.text_input("Officer ID", value="off-1")
        if st.button("Login as Officer", type="primary"):
            try:
                st.session_state["token"] = login_officer(api_url, username)
                st.session_state["officer_id"] = username
                st.success(f"Signed in as {username}")
            except Exception as exc:
                st.error(f"Login failed: {exc}")

        token = st.session_state.get("token")
        if token:
            st.divider()
            st.subheader("Quick Demo")
            sample_id = st.selectbox("Submit sample", ["APP-1001", "APP-1002", "APP-1003", "APP-1004"])
            if st.button("Submit Sample"):
                try:
                    submit_sample_case(api_url, token, sample_id)
                    st.success(f"Submitted {sample_id}")
                except Exception as exc:
                    st.error(f"Submit failed: {exc}")

    token = st.session_state.get("token")
    if not token:
        st.info("Sign in from the sidebar to review pending applications.")
        return

    try:
        pending = fetch_pending(api_url, token)
    except Exception as exc:
        st.error(f"Could not fetch pending approvals: {exc}")
        return

    if not pending:
        st.info("No applications awaiting approval. Submit a sample from the sidebar or via POST /applications.")
        return

    app_ids = [item["application_id"] for item in pending]
    selected_id = st.selectbox("Pending Approvals", app_ids)
    case = next(item for item in pending if item["application_id"] == selected_id)

    decision = case.get("decision") or {}
    kyc = case.get("kyc") or {}
    credit = case.get("credit") or {}
    aml = case.get("aml") or {}
    compliance = case.get("compliance") or {}

    st.subheader(f"Application {selected_id} — Recommended: {str(decision.get('outcome', '')).upper()}")
    st.write(decision.get("explanation", ""))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**KYC Checks**")
        st.write(f"Status: `{kyc.get('status')}`")
        st.json(kyc.get("checks", {}))
        if kyc.get("issues"):
            st.warning(f"Issues: {', '.join(kyc['issues'])}")
    with col2:
        st.markdown("**Credit Factors**")
        st.write(f"Risk band: `{credit.get('risk_band')}` | PD: `{credit.get('probability_of_default')}` | DTI: `{credit.get('dti')}`")
        st.json(credit.get("bureau", {}))
        if credit.get("factors"):
            st.markdown("Top model factors:")
            st.json(credit["factors"])
        if credit.get("flags"):
            st.warning(f"Flags: {', '.join(credit['flags'])}")
    with col3:
        st.markdown("**AML Evidence**")
        st.write(f"Risk: `{aml.get('risk')}`")
        for ev in aml.get("evidence", []):
            st.write(f"- {ev}")
        if aml.get("flags"):
            st.warning(f"Flags: {', '.join(aml['flags'])}")

    st.markdown("**Policy Citations**")
    citations = compliance.get("citations", [])
    if citations:
        for c in citations:
            st.write(f"- **{c['policy_id']}** (`{c['flag']}`): {c['text']}")
    else:
        st.write("No policy flags raised.")

    st.divider()
    st.subheader("Officer Decision")
    file_sar = st.checkbox("File SAR", value="file_sar" in decision.get("recommended_actions", []))
    note = st.text_input("Review Note", value="")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Approve", type="primary"):
            res = post_review(api_url, token, selected_id, approved=True, final_outcome="approve", file_sar=file_sar, note=note)
            st.success(f"Approved {selected_id}: {res.get('actions')}")
    with b2:
        if st.button("Reject"):
            res = post_review(api_url, token, selected_id, approved=False, final_outcome="reject", file_sar=file_sar, note=note)
            st.warning(f"Rejected {selected_id}: {res.get('actions')}")
    with b3:
        if st.button("Refer"):
            res = post_review(api_url, token, selected_id, approved=True, final_outcome="refer", file_sar=file_sar, note=note)
            st.info(f"Referred {selected_id}: {res.get('actions')}")


if __name__ == "__main__":
    render_app()
