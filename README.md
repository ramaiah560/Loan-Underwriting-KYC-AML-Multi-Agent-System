# Loan Underwriting & KYC/AML Agent

> Part of an Agentic AI portfolio. Shared building blocks live in `agentkit/` (vendored here, so this repo stands alone). Every agent runs **without API keys** in offline mode; add a free Groq / Gemini key or a local Ollama model to switch on the LLM.

A multi-agent system that checks a loan application the way a bank's back office does. It verifies identity (KYC), scores credit risk, screens transactions for money laundering (AML) and grounds every flag in a policy clause. **Nothing irreversible happens until a loan officer approves.**

```mermaid
flowchart TB
    A[Application + documents] --> I[Intake<br/>PII redaction, guardrails]
    I --> K[KYC agent]
    I --> C[Credit risk agent]
    I --> M[AML agent]
    C <-->|A2A| B[Credit bureau agent<br/>separate service]
    K & C & M --> P[Compliance agent<br/>policy RAG + citations]
    P --> D[Decision agent]
    D --> H{{HITL: officer review}}
    H --> X[Idempotent actions<br/>disburse / SAR / notify]
```

## What it demonstrates

| Roadmap item | Where |
| --- | --- |
| Parallel nodes, fan-out / join, reducers | `loan_agent/graph.py`, `state.py` |
| HITL with `interrupt_before` + resume | `graph.py` (`LoanService.review`) |
| A2A: Agent Card, discovery, task lifecycle, `input-required` | `credit_bureau/app.py`, `bureau_client.py` |
| Idempotent tool execution, retries, RBAC on tools | `loan_agent/tools.py`, `agentkit/tools.py` |
| PII redaction before any LLM call | `agents.intake` (LLM sees only redacted facts) |
| JWT + RBAC (applicant / officer / auditor) | `loan_agent/api.py` |
| Policy RAG with citations | `agents.compliance_agent` |
| Golden-set evals (200 cases + confusion matrix) as a CI gate | `evals/build_golden.py`, `evals/run_evals.py` |
| Durable hash-chained audit log (SQLAlchemy + tamper verification) | `loan_agent/audit.py`, `api.py` (`GET /audit/{application_id}`) |
| PDF/image KYC OCR + multipart upload | `loan_agent/ocr.py`, `api.py` (`POST /applications/upload`) |
| Optional ML scoring (XGBoost + SHAP PD, IsolationForest AML) | `ml/train_credit_model.py`, `ml/aml_detector.py`, `agents.py` |
| Officer review console (Streamlit UI) | `frontend/app.py` (`make ui`) |

## Run it

```bash
pip install -r requirements.txt
uvicorn loan_agent.api:app --reload --port 8001        # bureau runs in-process
# or the full stack (separate bureau service, Redis, Postgres checkpoints):
docker compose up --build
# optional officer console UI (pip install streamlit):
make ui                                                # streamlit run frontend/app.py
```

Works with no API keys: decisions are rule-based, and explanations fall back to a template. Add `GROQ_API_KEY` or `GEMINI_API_KEY` to `.env` (copy `.env.example`), or set `OLLAMA_ENABLED=1`, to get LLM-written explanations.

### Optional: Officer UI screenshot

1. Start the API (`make run`) and the Streamlit console (`make ui`, opens on `http://localhost:8501`).
2. In the sidebar, click **Login as Officer**, then **Submit Sample** (`APP-1003` or `APP-1001`).
3. Select the pending application to inspect KYC checks, credit factors, AML evidence, and policy citations, then click **Approve**, **Reject**, or **Refer** (with optional **File SAR**) and capture a screenshot of the reviewed decision panel.

### Optional: Scanned KYC OCR (`OCR_ENABLED=1`)

Text PDFs are read locally with `pypdf`. To enable OCR for scanned PDFs or images (`pytesseract` + `pdf2image`), install the Python extras and the Tesseract binary:

```bash
pip install pytesseract pdf2image pillow
# Ubuntu/Debian: sudo apt-get install -y tesseract-ocr poppler-utils
# macOS:         brew install tesseract poppler
# Windows:       winget install UB-Mannheim.TesseractOCR
```

## Try the API

```bash
TOKEN=$(curl -s -X POST localhost:8001/auth/token -H 'content-type: application/json' \
  -d '{"username":"off-1","roles":["officer"]}' | jq -r .access_token)
H="Authorization: Bearer $TOKEN"

curl -s -X POST localhost:8001/applications/sample/APP-1003 -H "$H" | jq .decision   # AML case -> refer
curl -s localhost:8001/approvals -H "$H" | jq '.[].application_id'
curl -s -X POST localhost:8001/approvals/APP-1003 -H "$H" -H 'content-type: application/json' \
  -d '{"approved": true, "final_outcome": "refer", "file_sar": true}' | jq .actions
curl -s localhost:8001/audit -H "$H" | jq .sar_filings
```

Sample cases: `APP-1001` approve · `APP-1002` reject (DTI, low score, default) · `APP-1003` refer (structuring + high-risk country) · `APP-1004` refer (name mismatch + expired ID).

## Expose as an A2A agent

```bash
uvicorn loan_agent.a2a_server:app --port 9001
curl localhost:9001/.well-known/agent.json     # Agent Card
```

The `enterprise-agent-hub` repo discovers this agent at `http://localhost:9001` (its `agents.local.yaml`).

## Tests and evals

```bash
pytest
python evals/build_golden.py                         # generates 200 synthetic golden cases
python evals/run_evals.py                          # decision accuracy + flag recall + confusion matrix, fails under 0.9
```

Baseline offline eval scores on the 200-case golden set (`evals/golden.jsonl`): `decision_accuracy = 1.000`, `flag_recall = 1.000` (`approve`: 71, `reject`: 61, `refer`: 68).

Trained optional ML models saved under `ml/`:
- `ml/credit_model.joblib` (Lending Club `accepted_2007_to_2018Q4.csv`, `XGBClassifier` + SHAP top-3 factors): `test AUC = 0.6875` (`CREDIT_MODEL=xgboost`).
- `ml/aml_model.joblib` (PaySim `PS_20174392719_1491204439457_log.csv`, `IsolationForest` on 6,353,307 accounts): top-1% `precision = 0.0241`, `recall = 0.1874`, `threshold = 0.6960` (`AML_MODEL=iforest`).

## Next steps to extend

- Re-tune or calibrate the Lending Club PD model (`ml/train_credit_model.py`, set `CREDIT_MODEL=xgboost`) with additional features.
- Tune the PaySim IsolationForest contamination/features (`ml/aml_detector.py`, set `AML_MODEL=iforest`).
- Install Tesseract + `OCR_ENABLED=1` for scanned PDF/image KYC documents.
- Replace the in-memory `LoanService.index` with Postgres persistence alongside `audit_events`.

All data is synthetic. Policy text is illustrative, not real regulator wording.

## Repo layout

```text
loan_agent/        the agent (graph, tools, OCR, durable audit log, API, A2A server)
frontend/          Streamlit officer review console
ml/                optional Lending Club PD + PaySim IsolationForest trainers
agentkit/           shared library: LLM router, tools, security, memory, RAG, A2A, tracing, evals
tests/              pytest (offline, no keys needed)
Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml, .env.example
```
