"""Run the fixed list of test questions against the agent and report accuracy.

Usage:  python scripts/run_eval.py [--questions tests/eval_questions.json] [--limit N]
Needs the sample data generated and registered first (see README).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent.graph import Analyst  # noqa: E402


def _numbers(text: str) -> list[float]:
    out = []
    for tok in re.findall(r"-?\d[\d,]*\.?\d*", text):
        try:
            out.append(float(tok.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def is_correct(answer: str, q: dict) -> bool:
    kind, expected = q["type"], q["expected"]
    if kind == "contains":
        options = expected if isinstance(expected, list) else [expected]
        return any(str(o).lower() in answer.lower() for o in options)
    if kind == "number":
        tol = q.get("tolerance", 0.01)  # relative
        return any(abs(n - expected) <= abs(expected) * tol for n in _numbers(answer))
    raise ValueError(f"Unknown check type '{kind}'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "tests" / "eval_questions.json"))
    ap.add_argument("--out", default=str(ROOT / "tests" / "eval_results.json"))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    if args.limit:
        questions = questions[: args.limit]
    analyst = Analyst()

    results, correct = [], 0
    for q in questions:
        t0 = time.time()
        res = analyst.ask(q["question"], dataset=q["dataset"], auto_approve=False)
        # Evaluation never approves writes: an approval request counts as a failure.
        answer = res.get("answer", "") if res["status"] != "awaiting_approval" else ""
        ok = res["status"] == "complete" and is_correct(answer, q)
        correct += ok
        results.append({"id": q["id"], "question": q["question"], "expected": q["expected"], "correct": ok,
                        "status": res["status"], "steps": res.get("steps"), "retries": res.get("retries"),
                        "seconds": round(time.time() - t0, 1), "answer": answer})
        print(f"[{'PASS' if ok else 'FAIL'}] {q['id']:>2}  {q['question']}")

    accuracy = correct / len(questions) if questions else 0.0
    print(f"\nAccuracy: {correct}/{len(questions)} = {accuracy:.0%}")
    Path(args.out).write_text(json.dumps({"accuracy": accuracy, "results": results}, indent=2))
    print(f"Details written to {args.out}")


if __name__ == "__main__":
    main()
