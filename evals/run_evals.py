"""Decision accuracy + flag recall on the golden set. Exits non-zero under threshold (CI gate).

    python evals/run_evals.py
Loads evals/golden_apps.json when present (falling back to SAMPLE_APPLICATIONS).
"""
import json
import pathlib
import sys
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root on the path

from agentkit.evals import contains_all, exact, load_jsonl, run_eval  # noqa: E402
from loan_agent.data import SAMPLE_APPLICATIONS  # noqa: E402
from loan_agent.graph import LoanService  # noqa: E402

LABELS = ("approve", "reject", "refer")
svc = LoanService()


def _load_apps(evals_dir: Path) -> dict[str, dict]:
    apps = dict(SAMPLE_APPLICATIONS)
    golden_apps = evals_dir / "golden_apps.json"
    if golden_apps.exists():
        apps.update(json.loads(golden_apps.read_text(encoding="utf-8")))
    return apps


def _confusion_markdown(cases: list[dict], predictions: dict[str, str]) -> str:
    counts = {exp: {pred: 0 for pred in LABELS} for exp in LABELS}
    for case in cases:
        exp = case["expected"]
        pred = predictions.get(case["id"], "error")
        if exp in counts and pred in counts[exp]:
            counts[exp][pred] += 1
    lines = [
        "### Confusion Matrix (rows=expected, cols=predicted)",
        "",
        "| expected \\ predicted | " + " | ".join(LABELS) + " |",
        "| --- | " + " | ".join("---" for _ in LABELS) + " |",
    ]
    for exp in LABELS:
        row = " | ".join(str(counts[exp][pred]) for pred in LABELS)
        lines.append(f"| {exp} | {row} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    evals_dir = Path(__file__).parent
    apps = _load_apps(evals_dir)
    cases = load_jsonl(evals_dir / "golden.jsonl")
    predictions: dict[str, str] = {}

    def run(case: dict) -> dict:
        out = svc.submit(apps[case["id"]], application_id=case["id"])
        outcome = out["decision"]["outcome"]
        predictions[case["id"]] = outcome
        return {"outcome": outcome, "flags": " ".join(out["compliance"]["flags"])}

    report = run_eval(
        "loan-underwriting",
        cases,
        run,
        {
            "decision_accuracy": exact(key="outcome"),
            "flag_recall": contains_all(key="flags"),
        },
    )
    print(report.to_markdown())
    print(_confusion_markdown(cases, predictions))
    sys.exit(0 if report.passed({"decision_accuracy": 0.9, "flag_recall": 0.9}) else 1)
