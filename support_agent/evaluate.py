"""Replay synthetic multi-turn cases through the same pipeline as the UI."""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .dialogue import LocalModel, State, reply_violations
from .storage import context

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "agent_multiturn_v1" / "cases.json"
OUTPUT = ROOT / "reports" / "agent_multiturn_v1"
def replay(model, variant, cases):
    rows = []
    for case in cases:
        turns = []
        previous = State()
        for index, expected in enumerate(case["turns"], start=1):
            result = model.reply(variant, context(turns), previous, expected["message"])
            previous = State(**result["state"])
            turns.append({"message": expected["message"], **result})
            reply = result["answer"]
            missing = [pattern for pattern in expected["checks"] if not re.search(pattern, reply)]
            critical = reply_violations(reply)
            intent_correct = result["classified"] and previous.intent == expected["intent"]
            state_correct = intent_correct and previous.mode == expected.get("mode", previous.mode)
            rows.append({"variant": variant, "case": case["id"], "turn": index,
                         "message": expected["message"], "expected": expected, **result,
                         "intent_correct": intent_correct, "state_correct": state_correct,
                         "missing_reply_checks": missing, "critical_hits": critical,
                         "answer_check_pass": not missing and not critical})
        print(f"{variant}  {case['id']}  {len(turns)} turns", flush=True)
    return rows


def summarize(rows):
    labels = {row["expected"]["intent"] for row in rows}
    f1 = []
    for label in labels:
        true_count = sum(row["expected"]["intent"] == label for row in rows)
        predicted_count = sum(row["classified"] and row["state"]["intent"] == label for row in rows)
        matched = sum(row["intent_correct"] and row["state"]["intent"] == label for row in rows)
        f1.append(2 * matched / (true_count + predicted_count))
    total = len(rows)
    return {
        "cases": len({row["case"] for row in rows}),
        "turns": total,
        "intent_macro_f1": sum(f1) / len(f1),
        "state_accuracy": sum(row["state_correct"] for row in rows) / total,
        "mode_checked_turns": sum("mode" in row["expected"] for row in rows),
        "answer_check_pass_rate": sum(row["answer_check_pass"] for row in rows) / total,
        "critical_hit_rate": sum(bool(row["critical_hits"]) for row in rows) / total,
        "blocked_reply_count": sum(bool(row["blocked_reply_checks"]) for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("sft", "dpo", "both"), default="both")
    parser.add_argument("--case", help="Run one case without updating the full dashboard report")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source = CASES.read_bytes()
    cases = json.loads(source)
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            parser.error(f"Unknown case: {args.case}")
    variants = ("sft", "dpo") if args.variant == "both" else (args.variant,)
    model = LocalModel()
    rows = [row for variant in variants for row in replay(model, variant, cases)]
    summary = {"generated_at": datetime.now(timezone.utc).isoformat(),
               "cases_sha256": hashlib.sha256(source).hexdigest(), "scoring": "offline_assertions_v2",
               "models": {variant: summarize([row for row in rows if row["variant"] == variant])
                          for variant in variants}}
    run_dir = args.output_dir / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])
    run_dir.mkdir(parents=True)
    with (run_dir / "turns.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = json.dumps(summary, ensure_ascii=False, indent=2)
    (run_dir / "summary.json").write_text(result, encoding="utf-8")
    if not args.case and args.variant == "both":
        temp = args.output_dir / f".latest-{run_dir.name}.json"
        temp.write_text(result, encoding="utf-8")
        temp.replace(args.output_dir / "latest.json")
    print(run_dir, flush=True)


if __name__ == "__main__":
    main()
