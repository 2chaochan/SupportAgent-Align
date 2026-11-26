"""Inspect user-provided JDDC archives without extracting or changing them."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import zipfile
from zoneinfo import ZoneInfo

import profile_ecd as rules


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data/public_raw"
OUTPUT = PROJECT / "reports/jddc_inspection_v1"
EMOTICON = re.compile(r"#E-s(?:\[[^\]]+\]|\d+)")


def inspect_archive(filename, member):
    path = ROOT / filename
    sessions = defaultdict(list)
    counts = Counter()
    roles = Counter()
    field_counts = Counter()
    metadata_flags = Counter()
    seen_lines = set()
    agent_lengths = Counter()
    agent_low = agent_low_no_emote = 0
    agent_risk_counts = Counter()
    with zipfile.ZipFile(path) as archive:
        bad_crc = archive.testzip()
        if bad_crc:
            raise ValueError(f"CRC error: {bad_crc}")
        for raw in archive.open(member):
            counts["physical_lines"] += 1
            line = raw.decode("utf-8-sig").rstrip("\r\n")
            field_counts[line.count("\t") + 1] += 1
            # The content itself can contain tabs; the first six delimiters are structural.
            fields = line.split("\t", 6)
            if fields[0] == "session_id":
                counts["header_rows"] += 1
                continue
            if len(fields) != 7 or fields[2] not in {"0", "1"}:
                counts["malformed_rows"] += 1
                continue
            role = fields[2]
            text = rules.normalized(fields[6])
            counts["content_contains_tabs"] += "\t" in fields[6]
            roles[role] += 1
            metadata_flags["is_transfer_" + fields[3]] += 1
            metadata_flags["is_repeat_" + fields[4]] += 1
            if text.lower() in {"", "null", "nan"}:
                counts["empty_messages"] += 1
                continue
            key = hashlib.sha256(line.encode()).digest()
            counts["raw_duplicate_extra_rows"] += key in seen_lines
            seen_lines.add(key)
            messages = sessions[fields[0]]
            counts["adjacent_same_role_same_text_rows"] += bool(messages and messages[-1] == (role, text))
            messages.append((role, text))
            if role == "1":
                agent_lengths[len(text)] += 1
                agent_low += rules.low_information(text)
                agent_low_no_emote += rules.low_information(EMOTICON.sub("", text))
                flags = [key for key, pattern in rules.RISK_RULES.items() if pattern.search(text)]
                agent_risk_counts.update(flags)
                counts["agent_any_business_rule_signal"] += bool(flags)

        candidate_lengths = Counter()
        candidate_stats = Counter()
        candidate_risks = Counter()
        session_lengths = Counter()
        pair_keys = set()
        for sid, messages in sessions.items():
            merged = []
            for role, text in messages:
                if merged and merged[-1][0] == role:
                    if merged[-1][1][-1] != text:
                        merged[-1][1].append(text)
                    else:
                        candidate_stats["immediate_repeated_texts_omitted"] += 1
                else:
                    merged.append((role, [text]))
            turns = [(role, "。".join(parts)) for role, parts in merged]
            session_lengths[len(turns)] += 1
            context = []
            had_user = replied = False
            for role, text in turns:
                if role == "0":
                    had_user = True
                elif had_user:
                    candidate_stats["sft_candidates"] += 1
                    replied = True
                    candidate_lengths[len(text)] += 1
                    candidate_stats["low_information"] += rules.low_information(text)
                    candidate_stats["low_information_ignore_emoticons"] += rules.low_information(EMOTICON.sub("", text))
                    flags = [key for key, pattern in rules.RISK_RULES.items() if pattern.search(text)]
                    candidate_risks.update(flags)
                    candidate_stats["any_business_rule_signal"] += bool(flags)
                    pair_keys.add(hashlib.sha256(json.dumps([context, text], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest())
                context.append((role, text))
            candidate_stats["sessions_without_user_then_agent"] += not replied

        result = {
            "archive": filename, "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "archive_bytes": path.stat().st_size, "archive_crc": "OK", "raw_member": member,
            "raw_member_sha256": hashlib.sha256(archive.read(member)).hexdigest(),
            "counts": dict(counts), "sessions": len(sessions), "roles": dict(roles),
            "unlimited_tab_split_field_counts": dict(sorted(field_counts.items())),
            "metadata_flags": dict(metadata_flags), "agent_message_length": rules.summary(agent_lengths),
            "agent_low_information": rules.rate(agent_low, roles["1"]),
            "agent_low_information_ignore_emoticons": rules.rate(agent_low_no_emote, roles["1"]),
            "agent_business_rule_signals": {key: rules.rate(agent_risk_counts[key], roles["1"]) for key in rules.RISK_RULES},
            "agent_any_business_rule_signal": rules.rate(counts["agent_any_business_rule_signal"], roles["1"]),
            "candidate_counts": dict(candidate_stats), "unique_candidate_pairs": len(pair_keys),
            "candidate_duplicate_extra_rows": rules.rate(candidate_stats["sft_candidates"]-len(pair_keys), candidate_stats["sft_candidates"]),
            "candidate_response_chars": rules.summary(candidate_lengths),
            "candidate_low_information": rules.rate(candidate_stats["low_information"], candidate_stats["sft_candidates"]),
            "candidate_low_information_ignore_emoticons": rules.rate(candidate_stats["low_information_ignore_emoticons"], candidate_stats["sft_candidates"]),
            "candidate_any_business_rule_signal": rules.rate(candidate_stats["any_business_rule_signal"], candidate_stats["sft_candidates"]),
            "candidate_business_rule_signals": {key: rules.rate(candidate_risks[key], candidate_stats["sft_candidates"]) for key in rules.RISK_RULES},
            "merged_session_turns": rules.summary(session_lengths),
        }
        if "Seq2Seq" in filename:
            result["processed_files"] = {}
            pair_sets = {}
            for split in ["train", "test"]:
                enc = archive.read(f"{split}.enc").decode("utf-8-sig").splitlines()
                dec = archive.read(f"{split}.dec").decode("utf-8-sig").splitlines()
                pair_sets[split] = set(zip(enc, dec))
                result["processed_files"][split] = {"enc_lines": len(enc), "dec_lines": len(dec), "unique_aligned_pairs": len(pair_sets[split])}
            result["processed_files"]["train_test_exact_pair_overlap"] = len(pair_sets["train"] & pair_sets["test"])
        else:
            q = archive.read("dev_question.txt").decode("utf-8-sig")
            a = archive.read("dev_answer.txt").decode("utf-8-sig")
            answer_rows = [line.strip() for line in a.splitlines() if line.strip() and not line.startswith("<session") and not line.startswith("</session")]
            reference_counts = Counter(len(line.split("<sep>")) for line in answer_rows)
            result["dev_reference_data"] = {
                "question_sessions": len(re.findall(r"<session ", q)),
                "answer_sessions": len(re.findall(r"<session ", a)),
                "question_nodes": len(re.findall(r"<Q\d+>", q)), "reference_rows": len(answer_rows),
                "reference_counts_per_row": dict(reference_counts),
                "non_null_references": sum(part.strip().upper() != "NULL" and bool(part.strip()) for line in answer_rows for part in line.split("<sep>")),
                "explicit_preference_ranking": False,
            }
    return result, set(sessions), pair_keys


def markdown(report):
    main, extra = report["datasets"]
    rate = rules.pct
    lines = ["# 新增京东数据与 ECD 的适用性检查", "", f"检查时间：{report['generated_at']}。", "",
             "建议优先用基线包中的原始 `chat.txt` 构建 SFT，2019小样本包作补充或开发评测参考。它们方便恢复角色和按会话切分，但都没有可直接用于四维偏好对齐的 chosen/rejected 标注。", "",
             "## 实际文件与规模", "", "| 项目 | Seq2Seq 基线包 | 2019 检索模型包 |", "|---|---:|---:|"]
    for title, value_a, value_b in [
        ("原始对话文件",main["raw_member"],extra["raw_member"]),
        ("会话数",main["sessions"],extra["sessions"]),
        ("消息数（不含表头）",sum(main["roles"].values()),sum(extra["roles"].values())),
        ("客服消息数",main["roles"]["1"],extra["roles"]["1"]),
        ("内容含TAB的行数",main["counts"].get("content_contains_tabs",0),extra["counts"].get("content_contains_tabs",0)),
        ("正确解析后的格式异常行",main["counts"].get("malformed_rows",0),extra["counts"].get("malformed_rows",0)),
        ("构造的SFT候选数",main["candidate_counts"]["sft_candidates"],extra["candidate_counts"]["sft_candidates"]),
        ("去重后候选配对数",main["unique_candidate_pairs"],extra["unique_candidate_pairs"]),
        ("候选配对重复",rate(main["candidate_duplicate_extra_rows"]),rate(extra["candidate_duplicate_extra_rows"])),
        ("候选回复字符中位数",main["candidate_response_chars"]["p50"],extra["candidate_response_chars"]["p50"]),
        ("候选回复字符P95",main["candidate_response_chars"]["p95"],extra["candidate_response_chars"]["p95"]),
        ("候选固定低信息话术（去已知表情码）",rate(main["candidate_low_information_ignore_emoticons"]),rate(extra["candidate_low_information_ignore_emoticons"])),
    ]:
        lines.append(f"| {title} | {value_a:,} | {value_b:,} |" if isinstance(value_a,int) and isinstance(value_b,int) else f"| {title} | {value_a} | {value_b} |")
    lines += ["", "候选构造口径：在每个会话内保留消息顺序，合并连续同角色消息，合并时仅略去立即重复文本，以每个出现在用户之后的客服消息块作为目标，保留完整历史。这里只做计数，没有导出训练数据，也没有证明候选语义合格。", "",
              "两个压缩包 ZIP CRC 均通过；原始包未解压、未修改。包之间会话ID交集为 " + str(report["cross_archive"]["shared_session_ids"]) + "，构造后候选配对交集为 " + str(report["cross_archive"]["shared_candidate_pairs"]) + "，所以会话ID不重叠也不代表内容独立。", "",
              "## 为什么更适合当前 SFT 工作", "",
              "- 原始记录有会话ID与客服发送标记，0=用户、1=客服；不用凭上下文奇偶猜测角色。",
              "- 原始文本有自然标点，不需要恢复ECD的中文分词空格；统计时仍使用同一NFKC/去空白方法。",
              "- 会话ID便于先按会话分割train/val/test，再构造多轮样本；仍需检查跨会话内容重复。",
              "- 连续客服消息可合并成较完整回答，减少一句话被拆成多个学习目标。", "",
              "ECD训练正例回复中位数7字符、低信息规则命中27.08%、正例配对重复20.33%。本表京东指标来自合并消息后的候选，处理阶段不同，不宜直接断言京东内容质量按这些百分比提高了多少。", "",
              "## 必须注意的预处理与事实边界", "",
              "1. 基线包有3,120行的内容包含额外TAB，应只按前6个TAB分出结构字段，把剩余部分全部作为内容；不能按字段总数不等于7直接删除。该包表头尾部标记也不完整，解析时应核对实际行结构。",
              "2. `train.enc/train.dec` 是旧Seq2Seq加工结果，上下文用逗号拼接，保留角色和会话来源不如原始chat；`*.ids3000`是旧词表数字ID，不适用于Qwen tokenizer。",
              "3. 原始资料包含人工与机器人客服话术、历史订单/库存/金额/时效/后台操作和脱敏占位符，仍需清洗筛选；原回复不是当前平台规则的权威依据。",
              "4. 保留并检查is_transfer/is_repeat等原始标记，不在未确认含义时按标记批量删除。",
              "5. 两包都未提供可直接使用的偏好排序；2019开发集多个参考回答都是参考，不能任选一个当chosen、其他当rejected。", "",
              "## 2019 开发集", "", "```json", json.dumps(extra["dev_reference_data"],ensure_ascii=False,indent=2), "```", "",
              "该集合规模小，可以作为开发评测参考；若反复用于调参，就不要再当最终盲测。参考答案本身的后台权限和历史规则也需要与当前项目核对。", "",
              "## 推荐路线", "",
              "先以基线包原始chat为SFT主来源；按会话构造数据、隔离跨集合重复、筛除或限量保留模板话术。2019训练样本作为可选补充，先检查与主来源的内容重复。DPO另建有清楚偏好依据的小规模集合，ECD暂保留为上下文匹配实验的补充来源。", "",
              "## 来源与核验限制", "",
              "- [Seq2Seq基线仓库](https://github.com/SimonJYang/JDDC-Baseline-Seq2Seq)",
              "- [2019检索模型仓库](https://github.com/EndlessLethe/jddc2019-3th-retrieve-model)",
              "- 本地包与上述仓库文件名、结构和说明对应；未与远端逐文件哈希比对，不据此认证其官方版本或完整性范围。",
              "- 这是两份基线/样本资料，不应称为下载了百万会话规模的完整JDDC。",
              "- JSON包含包SHA-256、原始成员SHA-256、规则命中统计；风险规则只复用ECD的业务表达规则，未包含ECD全部隐私与链接规则，不能直接比较其任一风险总比例。",
              "- 数据授权应以原发布方条款为准，本轮未发现并确认覆盖这两份本地资料的明确数据授权条款。", ""]
    return "\n".join(lines)


def main():
    datasets = []
    sets = []
    for filename, member in [("JDDC-Baseline-Seq2Seq-data.zip","chat.txt"),
                             ("jddc2019-3th-retrieve-model-data.zip","chat_0.1per.txt")]:
        result, sessions, pairs = inspect_archive(filename,member)
        datasets.append(result)
        sets.append((sessions,pairs))
    report = {"generated_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
              "datasets":datasets,"cross_archive":{"shared_session_ids":len(sets[0][0]&sets[1][0]),
              "shared_candidate_pairs":len(sets[0][1]&sets[1][1])}}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"jddc_inspection.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUTPUT/"京东数据适用性对比.md").write_text(markdown(report),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
