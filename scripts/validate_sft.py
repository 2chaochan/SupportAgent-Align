from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


ALLOWED_ROLES = {"system", "user", "assistant", "tool", "tool_call", "tool_response"}


def validate(path: Path) -> None:
    errors: list[str] = []
    role_counts: Counter[str] = Counter()
    records = 0
    unique_prompts: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            records += 1
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_no}: invalid JSON: {exc}")
                continue

            messages = item.get("messages")
            if not isinstance(messages, list) or not messages:
                errors.append(f"line {line_no}: messages must be a non-empty list")
                continue

            for idx, message in enumerate(messages):
                if not isinstance(message, dict):
                    errors.append(f"line {line_no}, message {idx}: must be an object")
                    continue
                role = message.get("role")
                content = message.get("content")
                role_counts[str(role)] += 1
                if role not in ALLOWED_ROLES:
                    errors.append(f"line {line_no}, message {idx}: unsupported role {role!r}")
                if not isinstance(content, str) or not content.strip():
                    errors.append(f"line {line_no}, message {idx}: content must be non-empty text")

            if messages[-1].get("role") != "assistant":
                errors.append(f"line {line_no}: SFT record must end with assistant")

            prompts = [m.get("content", "") for m in messages if m.get("role") == "user"]
            if not prompts:
                errors.append(f"line {line_no}: missing user message")
            elif prompts[-1] in unique_prompts:
                errors.append(f"line {line_no}: duplicate final user prompt")
            else:
                unique_prompts.add(prompts[-1])

    print(f"file={path}")
    print(f"records={records}")
    print(f"unique_final_prompts={len(unique_prompts)}")
    print(f"role_counts={dict(role_counts)}")

    if records < 20:
        errors.append(f"expected at least 20 records, found {records}")
    if errors:
        print("validation=FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("validation=OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    validate(parser.parse_args().path)

