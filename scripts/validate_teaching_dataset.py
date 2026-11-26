from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}, line {line_no}: expected object")
            rows.append(row)
    return rows


def validate_messages(row: dict[str, Any], label: str, errors: list[str]) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        errors.append(f"{label}: messages is not a list")
        return
    roles = [message.get("role") for message in messages if isinstance(message, dict)]
    if roles != ["system", "user", "assistant"]:
        errors.append(f"{label}: invalid roles {roles}")
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or not str(message.get("content", "")).strip():
            errors.append(f"{label}: empty message {index}")


def source_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {str(row.get("metadata", {}).get("source_id", "")) for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the teaching ecommerce SFT/DPO dataset.")
    parser.add_argument("dataset_dir", type=Path)
    args = parser.parse_args()
    base = args.dataset_dir
    errors: list[str] = []

    sop_path = base / "sop" / "simulated_ecommerce_sop_v1.json"
    sop = json.loads(sop_path.read_text(encoding="utf-8"))
    sop_scenarios = {str(row["scenario"]) for row in sop.get("sops", [])}
    if sop.get("authority") != "teaching_simulation" or sop.get("production_use") is not False:
        errors.append("SOP must be explicitly marked as non-production teaching simulation")

    sft = {name: load_jsonl(base / "sft" / f"{name}.jsonl") for name in ("all", "train", "val", "test")}
    for split_name, rows in sft.items():
        ids = source_ids(rows)
        if "" in ids or len(ids) != len(rows):
            errors.append(f"sft/{split_name}: missing or duplicate source_id")
        prompts = [str(row.get("messages", [{}, {}])[1].get("content", "")) for row in rows]
        if len(set(prompts)) != len(prompts):
            errors.append(f"sft/{split_name}: duplicate user prompt")
        for index, row in enumerate(rows, 1):
            validate_messages(row, f"sft/{split_name}:{index}", errors)

    split_ids = {name: source_ids(sft[name]) for name in ("train", "val", "test")}
    if split_ids["train"] | split_ids["val"] | split_ids["test"] != source_ids(sft["all"]):
        errors.append("SFT split union does not match all.jsonl")
    if any(
        split_ids[left] & split_ids[right]
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        errors.append("SFT source_id leakage across splits")

    split_scenarios: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        split_scenarios[split_name] = {
            str(row.get("metadata", {}).get("scenario", "")) for row in sft[split_name]
        }
        if split_scenarios[split_name] != sop_scenarios:
            errors.append(f"sft/{split_name}: scenario coverage differs from SOP")

    preference = {
        name: load_jsonl(base / "preference" / f"{name}.jsonl")
        for name in ("all", "train", "val", "test")
    }
    for split_name, rows in preference.items():
        ids = source_ids(rows)
        if "" in ids or len(ids) != len(rows):
            errors.append(f"preference/{split_name}: missing or duplicate source_id")
        for index, row in enumerate(rows, 1):
            validate_messages(row, f"preference/{split_name}:{index}", errors)
            chosen = str(row.get("messages", [{}, {}, {}])[-1].get("content", "")).strip()
            rejected = str(row.get("rejected_response", "")).strip()
            if not rejected or chosen == rejected:
                errors.append(f"preference/{split_name}:{index}: invalid preference pair")

    pref_split_ids = {name: source_ids(preference[name]) for name in ("train", "val", "test")}
    if pref_split_ids["train"] | pref_split_ids["val"] | pref_split_ids["test"] != source_ids(preference["all"]):
        errors.append("Preference split union does not match all.jsonl")
    for split_name in ("train", "val", "test"):
        if not pref_split_ids[split_name] <= split_ids[split_name]:
            errors.append(f"preference/{split_name}: contains IDs outside matching SFT split")

    expected_counts = {"all": 1000, "train": 800, "val": 100, "test": 100}
    actual_counts = {name: len(rows) for name, rows in sft.items()}
    if actual_counts != expected_counts:
        errors.append(f"unexpected SFT counts: {actual_counts}")

    scenario_counts = Counter(row["metadata"]["scenario"] for row in sft["all"])
    result = {
        "validation": "FAILED" if errors else "OK",
        "sop_scenarios": len(sop_scenarios),
        "sft_counts": actual_counts,
        "preference_counts": {name: len(rows) for name, rows in preference.items()},
        "scenario_min": min(scenario_counts.values()),
        "scenario_max": max(scenario_counts.values()),
        "errors": errors,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
