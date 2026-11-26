"""Independently verify canonical JSONL against every original JDDC record."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import zipfile
from zoneinfo import ZoneInfo


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical_dir", nargs="?", type=Path,
                        default=project/"data/processed/jddc_v1/canonical")
    args = parser.parse_args()
    folder = args.canonical_dir
    report = json.loads((folder/"normalization_report.json").read_text(encoding="utf-8"))
    data_path = folder/"dialogues.jsonl"
    assert file_hash(data_path) == report["output"]["sha256"], "Canonical file hash mismatch"
    expected = {}
    expected_ids = set()
    sources = {s["source_id"]: s for s in report["sources"]}
    for source_id, source in sources.items():
        assert file_hash(source["archive_path"]) == source["archive_sha256"], "Archive changed"
        archive = None
        if source["input_type"] == "zip_member":
            archive = zipfile.ZipFile(source["input_path"])
            stream = archive.open(source["member"])
        else:
            stream = Path(source["input_path"]).open("rb")
        h = hashlib.sha256()
        try:
            for number, raw in enumerate(stream, 1):
                h.update(raw)
                text = raw.decode("utf-8-sig" if number == 1 else "utf-8").rstrip("\r\n")
                fields = text.split("\t")
                if not text or fields[0] == "session_id":
                    continue
                if len(fields) < 7 or fields[2] not in {"0", "1"}:
                    raise AssertionError("Unexpected rejected record: independently audit quarantine")
                expected[(source_id, number)] = hashlib.sha256(text.encode("utf-8")).hexdigest()
                expected_ids.add(source_id+":"+fields[0])
        finally:
            stream.close()
            if archive:
                archive.close()
        assert h.hexdigest() == source["member_or_file_sha256"], "Source member/file changed"
    counts = Counter()
    dispositions = Counter()
    seen_ids = set()
    with data_path.open(encoding="utf-8") as handle:
        for text in handle:
            dialogue = json.loads(text)
            source_id = dialogue["source_id"]
            source = sources[source_id]
            assert dialogue["dialogue_id"] == source_id+":"+dialogue["session_id"]
            assert dialogue["dialogue_id"] not in seen_ids
            seen_ids.add(dialogue["dialogue_id"])
            assert dialogue["source_file"] == source["input_path"]
            assert dialogue["source_member"] == source["member"]
            assert dialogue["metadata"]["stage"] == "canonical_only"
            records = dialogue["source_records"]
            messages = dialogue["messages"]
            assert [r["line"] for r in records] == sorted(r["line"] for r in records)
            retained = [[] for _ in messages]
            mapped = [[] for _ in messages]
            by_line = {}
            previous = None
            for record in records:
                assert record["role"] == {"0":"user", "1":"assistant"}[record["raw_role"]]
                original = "\t".join([dialogue["session_id"], record["user_id"], record["raw_role"],
                                      record["is_transfer"], record["is_repeat"], record["auxiliary_field"],
                                      record["raw_content"]])
                original_hash = hashlib.sha256(original.encode("utf-8")).hexdigest()
                assert original_hash == record["raw_line_sha256"]
                assert original_hash == expected.pop((source_id, record["line"]))
                disposition = record["disposition"]
                dispositions[disposition] += 1
                counts["source_records"] += 1
                if disposition == "empty_after_cleanup":
                    assert record["message_index"] is None and not record["normalized_content"]
                else:
                    index = record["message_index"]
                    assert 0 <= index < len(messages)
                    assert record["role"] == messages[index]["role"]
                    mapped[index].append(record["line"])
                    if disposition == "retained":
                        assert record["normalized_content"]
                        retained[index].append(record)
                    else:
                        assert disposition == "adjacent_exact_duplicate"
                        assert previous is not None and previous["raw_content"] == record["raw_content"]
                        assert previous["role"] == record["role"]
                        anchor = by_line[record["duplicate_of_line"]]
                        assert anchor["raw_content"] == record["raw_content"]
                        assert anchor["role"] == record["role"] and anchor["message_index"] == index
                by_line[record["line"]] = record
                previous = record
            for index, message in enumerate(messages):
                assert message["content"].strip()
                if index:
                    assert message["role"] != messages[index-1]["role"]
                assert message["source_lines"] == mapped[index]
                assert message["retained_source_lines"] == [r["line"] for r in retained[index]]
                assert message["content"] == "\n".join(r["normalized_content"] for r in retained[index])
            assert len(records) == dialogue["metadata"]["source_record_count"]
            assert len(messages) == dialogue["metadata"]["message_count"]
            assert len(set(dialogue["identity_placeholder_map"].values())) == len(dialogue["identity_placeholder_map"])
            counts["dialogues"] += 1
            counts["messages"] += len(messages)
    assert not expected, "Original records missing from canonical data"
    assert seen_ids == expected_ids, "Sessions lost or invented"
    assert counts["dialogues"] == report["totals"]["dialogues"]
    assert counts["source_records"] == report["totals"]["input_records"]
    assert counts["messages"] == report["totals"]["output_messages"]
    for disposition, key in [("retained","retained_records"), ("empty_after_cleanup","empty_records"),
                             ("adjacent_exact_duplicate","adjacent_exact_duplicates")]:
        assert dispositions[disposition] == report["totals"].get(key,0)
    validation = {"validation":"OK", "checked_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                  "counts":dict(counts), "dispositions":dict(dispositions), "checks":[
                      "all source archives and raw input file/member hashes unchanged",
                      "canonical file checksum matches normalization report",
                      "each original record reconstructed byte-for-byte after excluding line endings",
                      "all valid source lines covered exactly once and all sessions retained",
                      "explicit role mapping and source-local dialogue identity",
                      "duplicate disposition only for immediately adjacent exact raw text",
                      "message content equals ordered retained source segments joined by newline",
                      "complete message-to-line mapping and stable distinct identity aliases"],
                  "business_quality_evaluation":False}
    (folder/"validation_report.json").write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(validation,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
