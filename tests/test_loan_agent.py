import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentkit.security import create_token
from loan_agent.data import SAMPLE_APPLICATIONS
from loan_agent.graph import LoanService
from loan_agent.tools import LEDGER, registry


def test_outcomes_for_sample_applications():
    svc = LoanService()
    expected = {"APP-1001": "approve", "APP-1002": "reject", "APP-1003": "refer", "APP-1004": "refer"}
    for app_id, outcome in expected.items():
        out = svc.submit(SAMPLE_APPLICATIONS[app_id], application_id=app_id)
        assert out["status"] == "awaiting_approval", app_id  # HITL: nothing executes yet
        assert out["decision"]["outcome"] == outcome, (app_id, out["decision"])
        assert out["actions"] == []
    aml = svc.view("APP-1003")["aml"]
    assert {"structuring", "high_risk_jurisdiction"} <= set(aml["flags"])
    assert "file_sar" in svc.view("APP-1003")["decision"]["recommended_actions"]
    assert svc.view("APP-1004")["kyc"]["status"] == "fail"


def test_pii_is_redacted_before_llm():
    svc = LoanService()
    svc.submit(SAMPLE_APPLICATIONS["APP-1001"], application_id="APP-1001")
    v = svc.graph.get_state(svc._cfg("APP-1001")).values
    joined = " ".join(v["redacted_documents"].values())
    assert "ABCPK1234M" not in joined and "ravi.k@example.com" not in joined and "9876543210" not in joined


def test_hitl_approval_disburses_exactly_once():
    svc = LoanService()
    svc.submit(SAMPLE_APPLICATIONS["APP-1001"], application_id="APP-1001")
    before = len(LEDGER)
    out = svc.review("APP-1001", {"approved": True, "officer_id": "off-1"})
    assert out["status"] == "closed"
    assert len(LEDGER) == before + 1
    # a retry of the same side effect replays the stored result instead of paying again
    retry = registry.call("disburse_loan", {"application_id": "APP-1001", "customer_id": "CUST-1", "amount": 800000},
                          roles={"officer"}, idempotency_key="APP-1001")
    assert retry.replayed and len(LEDGER) == before + 1


def test_api_rbac():
    from loan_agent.api import app

    c = TestClient(app)
    officer = {"Authorization": f"Bearer {create_token('off-1', ['officer'])}"}
    other = {"Authorization": f"Bearer {create_token('CUST-9', ['applicant'])}"}
    owner = {"Authorization": f"Bearer {create_token('CUST-2', ['applicant'])}"}
    assert c.post("/applications/sample/APP-1002", headers=officer).json()["decision"]["outcome"] == "reject"
    assert c.get("/applications/APP-1002", headers=other).status_code == 403
    assert c.get("/applications/APP-1002", headers=owner).json()["outcome"] == "reject"
    assert c.get("/approvals", headers=owner).status_code == 403
    r = c.post("/approvals/APP-1002", json={"approved": True, "final_outcome": "reject"}, headers=officer)
    assert r.status_code == 200 and r.json()["status"] == "closed"
    assert c.post("/approvals/APP-1002", json={"approved": True}, headers=officer).status_code == 409


def test_bureau_a2a_input_required():
    from agentkit.a2a import A2AClient
    from credit_bureau.app import app

    client = A2AClient("", http=TestClient(app))
    assert client.card().skills[0].id == "credit_report"
    task = client.send("credit report please")
    assert task["status"]["state"] == "input-required"
    task = client.send(data={"pan": "ABCPK1234M"}, task_id=task["id"])
    assert A2AClient.artifact_data(task)["score"] == 790


def _make_text_pdf(text: str) -> bytes:
    """Build a minimal valid single-page PDF containing the given lines of text."""
    lines = text.splitlines()
    ops = ["BT", "/F1 12 Tf", "50 750 Td"]
    for idx, line in enumerate(lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            ops.append("0 -16 Td")
        ops.append(f"({escaped}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    return bytes(out)


def test_credit_model_override_with_tiny_logreg(tmp_path, monkeypatch):
    joblib = pytest.importorskip("joblib")
    sklearn_lm = pytest.importorskip("sklearn.linear_model")
    np = pytest.importorskip("numpy")

    from loan_agent.agents import CREDIT_FEATURES

    X = np.array([
        [200000, 1800000, 0.10, 800, 8, 0, 0, 60],
        [300000, 1500000, 0.15, 780, 6, 1, 0, 48],
        [1500000, 480000, 0.70, 590, 1, 5, 2, 36],
        [1200000, 600000, 0.60, 610, 1, 4, 1, 36],
    ], dtype=float)
    y = np.array([0, 0, 1, 1])
    clf = sklearn_lm.LogisticRegression(max_iter=500).fit(X, y)
    model_path = tmp_path / "credit_model.joblib"
    joblib.dump({"model": clf, "features": CREDIT_FEATURES}, model_path)

    monkeypatch.setenv("CREDIT_MODEL", "xgboost")
    monkeypatch.setenv("CREDIT_MODEL_PATH", str(model_path))
    out = LoanService().submit(SAMPLE_APPLICATIONS["APP-1001"], application_id="APP-ML-1")
    credit = out["credit"]
    assert "factors" in credit and len(credit["factors"]) == 3
    assert all("feature" in f and "contribution" in f for f in credit["factors"])
    assert credit["risk_band"] in {"low", "medium", "high"}
    assert out["decision"]["outcome"] == "approve"


def test_ocr_pdf_and_upload_endpoint(tmp_path):
    pytest.importorskip("pypdf")
    from loan_agent.api import app
    from loan_agent.ocr import extract_text

    sample = SAMPLE_APPLICATIONS["APP-1001"]
    pdf_bytes = _make_text_pdf(sample["documents"]["id_proof"])
    pdf_path = tmp_path / "id_proof.pdf"
    pdf_path.write_bytes(pdf_bytes)

    extracted = extract_text(str(pdf_path))
    assert "Ravi Kumar" in extracted and "ABCPK1234M" in extracted

    client = TestClient(app)
    owner_headers = {"Authorization": f"Bearer {create_token('CUST-1', ['applicant'])}"}
    other_headers = {"Authorization": f"Bearer {create_token('CUST-9', ['applicant'])}"}
    files = {
        "id_proof": ("id_proof.pdf", pdf_bytes, "application/pdf"),
        "bank_statement": ("bank.txt", sample["documents"]["bank_statement"].encode("utf-8"), "text/plain"),
    }
    data = {
        "applicant": json.dumps(sample["applicant"]),
        "transactions": json.dumps(sample["transactions"]),
    }

    forbidden = client.post("/applications/upload", files=files, data=data, headers=other_headers)
    assert forbidden.status_code == 403

    resp = client.post("/applications/upload", files=files, data=data, headers=owner_headers)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["kyc"]["status"] == "pass"
    assert body["decision"]["outcome"] == "approve"


def test_aml_iforest_flag_and_citation(tmp_path, monkeypatch):
    joblib = pytest.importorskip("joblib")
    sklearn_ens = pytest.importorskip("sklearn.ensemble")
    np = pytest.importorskip("numpy")

    from loan_agent.agents import AML_FEATURES, compute_account_features

    normal_feat = compute_account_features(SAMPLE_APPLICATIONS["APP-1001"]["transactions"])
    normal_vec = [normal_feat[f] for f in AML_FEATURES]
    rng = np.random.default_rng(42)
    X_train = np.array([
        [max(0.0, v + float(rng.normal(0.0, 0.2))) for v in normal_vec]
        for _ in range(30)
    ], dtype=float)
    iso = sklearn_ens.IsolationForest(contamination=0.05, random_state=42).fit(X_train)
    normal_score = float(-iso.score_samples([normal_vec])[0])
    anomalous_feat = compute_account_features(SAMPLE_APPLICATIONS["APP-1003"]["transactions"])
    anomalous_score = float(-iso.score_samples([[anomalous_feat[f] for f in AML_FEATURES]])[0])
    assert anomalous_score > normal_score
    threshold = (normal_score + anomalous_score) / 2.0

    model_path = tmp_path / "aml_model.joblib"
    joblib.dump({"model": iso, "features": AML_FEATURES, "threshold": threshold}, model_path)

    monkeypatch.setenv("AML_MODEL", "iforest")
    monkeypatch.setenv("AML_MODEL_PATH", str(model_path))

    svc = LoanService()
    clean_out = svc.submit(SAMPLE_APPLICATIONS["APP-1001"], application_id="APP-AML-CLEAN")
    assert "anomaly_score_high" not in clean_out["aml"]["flags"]

    flagged_out = svc.submit(SAMPLE_APPLICATIONS["APP-1003"], application_id="APP-AML-FLAG")
    assert "anomaly_score_high" in flagged_out["aml"]["flags"]
    assert any("anomaly score" in ev for ev in flagged_out["aml"]["evidence"])
    assert any(c["policy_id"] == "AML-04" for c in flagged_out["compliance"]["citations"])


def test_durable_audit_log_and_tamper_detection(tmp_path, monkeypatch):
    from sqlalchemy import text

    from loan_agent.api import app
    from loan_agent.audit import get_engine, get_events, verify_chain

    db_url = f"sqlite:///{tmp_path / 'audit.db'}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    svc = LoanService()
    svc.submit(SAMPLE_APPLICATIONS["APP-1001"], application_id="APP-AUD-1")
    svc.review("APP-AUD-1", {"approved": True, "officer_id": "off-1"})

    events = get_events("APP-AUD-1")
    event_names = [e["event"] for e in events]
    assert "submit" in event_names
    for expected_evt in ("intake_result", "kyc_result", "credit_result", "aml_result", "compliance_result", "decision_result", "officer_review", "tool:disburse_loan", "tool:notify_applicant"):
        assert expected_evt in event_names
    assert verify_chain() is True

    client = TestClient(app)
    auditor = {"Authorization": f"Bearer {create_token('aud-1', ['auditor'])}"}
    applicant = {"Authorization": f"Bearer {create_token('CUST-1', ['applicant'])}"}
    assert client.get("/audit/APP-AUD-1", headers=applicant).status_code == 403
    res = client.get("/audit/APP-AUD-1", headers=auditor)
    assert res.status_code == 200 and res.json()["chain_valid"] is True and len(res.json()["events"]) == len(events)

    # Tamper with one row's payload directly in SQLite -> chain verification must fail
    engine = get_engine(db_url)
    with engine.begin() as conn:
        conn.execute(text("UPDATE audit_events SET payload_json = '{\"tampered\": true}' WHERE id = 1"))
    assert verify_chain() is False


def test_golden_set_and_confusion_matrix():
    from evals.run_evals import _confusion_markdown

    evals_dir = Path(__file__).resolve().parents[1] / "evals"
    cases = [json.loads(ln) for ln in (evals_dir / "golden.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    apps = json.loads((evals_dir / "golden_apps.json").read_text(encoding="utf-8"))
    assert len(cases) == 200 and len(apps) == 200
    md = _confusion_markdown(cases[:3], {c["id"]: c["expected"] for c in cases[:3]})
    assert "Confusion Matrix" in md and "approve" in md and "reject" in md and "refer" in md


def test_frontend_api_helpers():
    from frontend.app import fetch_pending, login_officer, post_review, submit_sample_case
    from loan_agent.api import app

    client = TestClient(app)
    token = login_officer("", "off-ui", client=client)
    assert isinstance(token, str) and len(token) > 10

    submitted = submit_sample_case("", token, "APP-1001", client=client)
    assert submitted["status"] == "awaiting_approval"

    pending = fetch_pending("", token, client=client)
    assert any(p["application_id"] == "APP-1001" for p in pending)

    reviewed = post_review("", token, "APP-1001", approved=True, final_outcome="approve", file_sar=False, note="ok", client=client)
    assert reviewed["status"] == "closed"
