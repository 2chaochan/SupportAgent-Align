"""Build lossless-auditable canonical JDDC dialogues; no training examples."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import zipfile
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parents[1]
VERSION = "jddc_canonical_v1"
EMOTICON = re.compile(r"#E-[A-Za-z](?:[0-9]*\[(?:数字x|数字)\]|[0-9]+)")
ID_TOKEN = re.compile(
    r"\[(?P<bracket>(?:ORDERID|USERID|SKUID|SKU)_\d+)\]"
    r"|(?<![A-Za-z0-9_])(?P<bare>(?:ORDERID|USERID|SKUID|SKU)_\d+)(?![A-Za-z0-9_])")
BRACKET = re.compile(r"\[[^\[\]\r\n]{1,90}\]")
GENERIC = {
    "[数字x]": "[数字]", "[金额x]": "[金额]", "[日期x]": "[日期]",
    "[时间x]": "[时间]", "[姓名x]": "[姓名]", "[站点x]": "[站点]",
    "[地址x]": "[地址]", "[电话x]": "[电话]", "[订单x]": "[订单号]",
    "[链接x]": "[链接]", "[组织机构x]": "[机构]", "[身份证号x]": "[身份证号]",
    "[邮箱x]": "[邮箱]",
}
GENERIC_PATTERN = re.compile("|".join(re.escape(s) for s in GENERIC))
ID_TYPES = {"ORDERID": "订单号", "USERID": "用户ID", "SKUID": "商品ID", "SKU": "商品ID"}
EMPTY_MARKERS = {"", "null", "nan", "none"}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_content(raw, id_map, id_counters):
    text = unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))
    operations = []
    if text != raw:
        operations.append("nfc_or_newline_normalization")
    without_invisible = text.replace("\ufeff", "").replace("\u200b", "")
    if text != without_invisible:
        operations.append("remove_bom_or_zero_width_space")
    text = without_invisible
    if text.strip().casefold() in EMPTY_MARKERS:
        return "", {"operations": operations + ["empty_marker"], "removed_emoticons": [],
                    "generic_placeholders": {}, "identity_tokens": [], "unknown_brackets": []}
    # Only exact machine codes are removed; neighboring text is never consumed.
    emoticons = EMOTICON.findall(text)
    text = EMOTICON.sub("", text)
    if emoticons:
        operations.append("remove_machine_emoticon_codes")
    generic = Counter()

    def generic_replace(match):
        original = match.group(0)
        generic[original] += 1
        return GENERIC[original]

    text = GENERIC_PATTERN.sub(generic_replace, text)
    if generic:
        operations.append("standardize_generic_redaction_markers")
    identity_tokens = []

    def identity_replace(match):
        token = match.group("bracket") or match.group("bare")
        family = ID_TYPES[token.split("_", 1)[0]]
        if token not in id_map:
            id_counters[family] += 1
            id_map[token] = f"[{family}_{id_counters[family]}]"
        identity_tokens.append(token)
        return id_map[token]

    text = ID_TOKEN.sub(identity_replace, text)
    if identity_tokens:
        operations.append("session_local_identity_aliases")
    trimmed = text.strip()
    if trimmed != text:
        operations.append("trim_outer_whitespace")
    text = trimmed
    if not text:
        operations.append("empty_after_emoticon_cleanup")
    known = set(GENERIC.values()) | set(id_map.values())
    unknown = sorted(set(BRACKET.findall(text)) - known)
    return text, {"operations": operations, "removed_emoticons": emoticons,
                  "generic_placeholders": dict(generic), "identity_tokens": identity_tokens,
                  "unknown_brackets": unknown}


def canonical_dialogue(source, sid, records):
    messages = []
    source_records = []
    id_map = {}
    id_counters = Counter()
    counts = Counter()
    generic = Counter()
    flags = set()
    previous = None
    for incoming in records:
        record = dict(incoming)
        content, normalization = normalize_content(record["raw_content"], id_map, id_counters)
        record["normalized_content"] = content
        record["normalization"] = normalization
        generic.update(normalization["generic_placeholders"])
        counts["emoticon_codes_removed"] += len(normalization["removed_emoticons"])
        counts["raw_content_with_tabs"] += "\t" in record["raw_content"]
        counts["normalized_content_with_tabs"] += "\t" in content
        counts["changed_content_records"] += content != record["raw_content"]
        if not content:
            record.update(disposition="empty_after_cleanup", message_index=None)
            counts["empty_records"] += 1
        elif (previous and previous["role"] == record["role"]
              and previous["raw_content"] == record["raw_content"]
              and previous["message_index"] is not None):
            index = previous["message_index"]
            anchor = previous.get("duplicate_of_line", previous["line"])
            record.update(disposition="adjacent_exact_duplicate", message_index=index,
                          duplicate_of_line=anchor)
            messages[index]["source_lines"].append(record["line"])
            counts["adjacent_exact_duplicates"] += 1
        else:
            if messages and messages[-1]["role"] == record["role"]:
                index = len(messages)-1
                messages[index]["content"] += "\n" + content
                messages[index]["source_lines"].append(record["line"])
                messages[index]["retained_source_lines"].append(record["line"])
                counts["same_role_segments_merged"] += 1
            else:
                index = len(messages)
                messages.append({"role": record["role"], "content": content,
                                 "source_lines": [record["line"]],
                                 "retained_source_lines": [record["line"]]})
            record.update(disposition="retained", message_index=index)
            counts["retained_records"] += 1
        if "#E-" in content:
            flags.add("unrecognized_or_incomplete_emoticon_code")
        if "[商品快照]" in content or "[图片]" in content:
            flags.add("image_or_product_snapshot_reference")
        if content and not re.search(r"[A-Za-z0-9\u3400-\u9fff]", content):
            flags.add("contains_symbol_only_record")
        source_records.append(record)
        previous = record
    if not messages:
        flags.add("no_text_after_cleanup")
    else:
        if messages[0]["role"] == "assistant":
            flags.add("starts_with_assistant")
        if messages[-1]["role"] == "user":
            flags.add("ends_with_user")
        if {m["role"] for m in messages} != {"user", "assistant"}:
            flags.add("single_role_dialogue")
    if len({r["user_id"] for r in records}) > 1:
        flags.add("multiple_source_user_ids")
    return {
        "schema_version": VERSION,
        "dialogue_id": f"{source['source_id']}:{sid}",
        "session_id": sid, "source_id": source["source_id"],
        "source_file": source["input_path"], "source_member": source.get("member"),
        "messages": messages, "source_records": source_records,
        "identity_placeholder_map": id_map,
        "generic_placeholder_map": {key: GENERIC[key] for key in sorted(generic)},
        "metadata": {"stage": "canonical_only", "source_record_count": len(records),
                     "message_count": len(messages), "line_span": [records[0]["line"], records[-1]["line"]],
                     "normalization_counts": dict(counts), "flags": sorted(flags)},
    }


def validate_dialogue(dialogue):
    records = dialogue["source_records"]
    lines = [r["line"] for r in records]
    assert lines == sorted(lines) and len(lines) == len(set(lines)), "Source order/uniqueness"
    messages = dialogue["messages"]
    by_line = {r["line"]: r for r in records}
    for index, message in enumerate(messages):
        assert message["content"].strip(), "Empty canonical message"
        if index:
            assert message["role"] != messages[index-1]["role"], "Unmerged same-role messages"
        mapped = [r for r in records if r["message_index"] == index]
        retained = [r for r in mapped if r["disposition"] == "retained"]
        assert message["source_lines"] == [r["line"] for r in mapped], "Message source line coverage"
        assert message["retained_source_lines"] == [r["line"] for r in retained], "Retained segment coverage"
        assert message["content"] == "\n".join(r["normalized_content"] for r in retained), "Merged content"
        assert all(r["role"] == message["role"] for r in mapped), "Role mapping"
    for record in records:
        if record["disposition"] == "empty_after_cleanup":
            assert not record["normalized_content"] and record["message_index"] is None
        elif record["disposition"] == "adjacent_exact_duplicate":
            anchor = by_line[record["duplicate_of_line"]]
            assert anchor["raw_content"] == record["raw_content"] and anchor["role"] == record["role"]
            assert anchor["message_index"] == record["message_index"]
        else:
            assert record["normalized_content"] and record["message_index"] is not None


def read_source(source):
    sessions = defaultdict(list)
    statistics = Counter()
    rejected = []
    h = hashlib.sha256()
    if source["input_type"] == "zip_member":
        archive = zipfile.ZipFile(source["input_path"])
        stream = archive.open(source["member"])
    else:
        archive = None
        stream = Path(source["input_path"]).open("rb")
    header = None
    try:
        for number, raw in enumerate(stream, 1):
            h.update(raw)
            statistics["physical_lines"] += 1
            text = raw.decode("utf-8-sig" if number == 1 else "utf-8").rstrip("\r\n")
            fields = text.split("\t", 6)
            if fields[0] == "session_id":
                header = fields
                statistics["header_lines"] += 1
                continue
            if not text:
                statistics["blank_lines"] += 1
                continue
            if len(fields) != 7 or fields[2] not in {"0", "1"} or not fields[0]:
                statistics["rejected_lines"] += 1
                rejected.append({"source_id": source["source_id"], "line": number,
                                 "reason": "invalid_field_structure_or_role_or_session", "raw_line": text})
                continue
            record = {"line": number, "user_id": fields[1], "raw_role": fields[2],
                      "role": "user" if fields[2] == "0" else "assistant",
                      "is_transfer": fields[3], "is_repeat": fields[4], "auxiliary_field": fields[5],
                      "raw_content": fields[6],
                      "raw_line_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
            sessions[fields[0]].append(record)
            statistics["valid_records"] += 1
            statistics["input_"+record["role"]] += 1
    finally:
        stream.close()
        if archive:
            archive.close()
    source["member_or_file_sha256"] = h.hexdigest()
    source["header_fields_as_found"] = header
    source["statistics"] = dict(statistics)
    return sessions, rejected


def source_definitions(raw_root):
    main_archive = raw_root/"JDDC-Baseline-Seq2Seq-data.zip"
    extracted = raw_root/"JDDC-Baseline-Seq2Seq-data/chat.txt"
    main = {"source_id": "jddc_baseline_seq2seq", "dataset": "JDDC baseline dialogue sample",
            "upstream": "https://github.com/SimonJYang/JDDC-Baseline-Seq2Seq",
            "archive_path": str(main_archive.resolve()), "archive_sha256": sha256_file(main_archive)}
    with zipfile.ZipFile(main_archive) as archive:
        archived_sha = hashlib.sha256(archive.read("chat.txt")).hexdigest()
    main["archive_chat_sha256"] = archived_sha
    if extracted.exists():
        main.update(input_type="file", input_path=str(extracted.resolve()), member=None)
        main["extracted_file_matches_archive"] = sha256_file(extracted) == archived_sha
    else:
        main.update(input_type="zip_member", input_path=str(main_archive.resolve()), member="chat.txt")
    extra_path = raw_root/"jddc2019-3th-retrieve-model-data.zip"
    extra = {"source_id": "jddc2019_retrieval_sample", "dataset": "JDDC 2019 retrieval sample",
             "upstream": "https://github.com/EndlessLethe/jddc2019-3th-retrieve-model",
             "input_type": "zip_member", "input_path": str(extra_path.resolve()),
             "archive_path": str(extra_path.resolve()), "archive_sha256": sha256_file(extra_path),
             "member": "chat_0.1per.txt"}
    return [main, extra]


def write_preview(path, samples):
    lines = ["# 京东对话格式整理预览", "", "仅展示整理后的消息；完整原文、行号、元数据保存在 dialogues.jsonl 的 source_records。",
             "保留了语气、错别字和业务表述，没有补写事实或审核答案质量。", ""]
    for title, dialogue in samples:
        lines += [f"## {title}", "", f"会话：`{dialogue['dialogue_id']}`", "",
                  f"标记：`{', '.join(dialogue['metadata']['flags']) or '无'}`", ""]
        for message in dialogue["messages"]:
            role = "用户" if message["role"] == "user" else "客服"
            lines += [f"**{role}**（原行号 {', '.join(map(str, message['source_lines']))}）", ""]
            lines += ["> " + line.replace("\t", " ⟦TAB⟧ ") for line in message["content"].split("\n")]
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=PROJECT/"data/public_raw")
    parser.add_argument("--output-dir", type=Path, default=PROJECT/"data/processed/jddc_v1/canonical")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if output.is_relative_to(args.raw_root.resolve()):
        raise ValueError("Output must be separate from raw data")
    sources = source_definitions(args.raw_root)
    report = {"schema_version": VERSION,
              "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
              "sources": sources, "normalization_rules": {
                  "body_fields": "split only at the first six tabs; retain all remaining content",
                  "role_mapping": {"0": "user", "1": "assistant"},
                  "source_order": "file line order within each namespaced session; no inferred timestamps",
                  "merge_separator": "newline", "duplicate_policy": "same session, immediately adjacent raw records, same role, exactly equal raw_content",
                  "empty_policy": "exact empty/NULL/nan/None or empty after recognized emoticon removal; retained in source_records",
                  "generic_placeholders": GENERIC, "identity_policy": "session-local typed numbered aliases; distinct tokens remain distinct",
                  "generic_marker_identity": "repeated generic markers do not imply an equal original value",
                  "emoticon_regex": EMOTICON.pattern,
                  "internal_tabs": "preserved in normalized content; raw content is fully preserved",
                  "unknown_brackets_and_native_emoji": "preserved",
                  "business_facts_or_spelling_rewrite": False,
              }, "by_source": {}, "validation": "OK"}
    total = Counter()
    example_dialogues = []
    seen_ids = set()
    output_path = output/"dialogues.jsonl"
    partial = output/"dialogues.jsonl.partial"
    rejected_path = output/"rejected_source_records.jsonl"
    with partial.open("w", encoding="utf-8", newline="\n") as handle, rejected_path.open("w", encoding="utf-8", newline="\n") as rejected_handle:
        for source in sources:
            sessions, rejected = read_source(source)
            counts = Counter()
            flags = Counter()
            placeholder_counts = Counter()
            examples_for_source = 0
            for record in rejected:
                rejected_handle.write(json.dumps(record, ensure_ascii=False)+"\n")
            for sid, records in sessions.items():
                dialogue = canonical_dialogue(source, sid, records)
                validate_dialogue(dialogue)
                assert dialogue["dialogue_id"] not in seen_ids
                seen_ids.add(dialogue["dialogue_id"])
                handle.write(json.dumps(dialogue, ensure_ascii=False)+"\n")
                counts["dialogues"] += 1
                counts["input_records"] += len(records)
                counts["output_messages"] += len(dialogue["messages"])
                counts.update(dialogue["metadata"]["normalization_counts"])
                for message in dialogue["messages"]:
                    counts["output_"+message["role"]] += 1
                flags.update(dialogue["metadata"]["flags"])
                for record in dialogue["source_records"]:
                    placeholder_counts.update(record["normalization"]["generic_placeholders"])
                if examples_for_source < 2 and len(dialogue["messages"]) >= 4:
                    example_dialogues.append((source["source_id"]+f" 示例{examples_for_source+1}", dialogue))
                    examples_for_source += 1
            assert counts["input_records"] == source["statistics"]["valid_records"]
            assert counts["input_records"] == counts["retained_records"]+counts["empty_records"]+counts["adjacent_exact_duplicates"]
            assert counts["retained_records"] == counts["output_messages"]+counts["same_role_segments_merged"]
            report["by_source"][source["source_id"]] = {"counts": dict(counts), "dialogue_flags": dict(flags),
                                                         "generic_placeholder_occurrences": dict(placeholder_counts)}
            total.update(counts)
            print(source["source_id"], json.dumps(dict(counts), ensure_ascii=False), flush=True)
    for source in sources:
        archive_unchanged = sha256_file(Path(source["archive_path"])) == source["archive_sha256"]
        assert archive_unchanged, "Archive changed during processing"
        source["archive_unchanged"] = archive_unchanged
        if source["input_type"] == "file":
            assert sha256_file(Path(source["input_path"])) == source["member_or_file_sha256"], "Source file changed"
        source["source_unchanged"] = True
    partial.replace(output_path)
    report["totals"] = dict(total)
    report["output"] = {"path": str(output_path), "bytes": output_path.stat().st_size,
                        "sha256": sha256_file(output_path), "rejected_file": str(rejected_path)}
    (output/"normalization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_preview(output/"对话整理预览.md", example_dialogues)
    print("Canonical data:", output_path, flush=True)


if __name__ == "__main__":
    main()
