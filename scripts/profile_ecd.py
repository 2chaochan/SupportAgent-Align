"""Read-only, reproducible ECD quality profiling; no model or API calls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import difflib
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import unicodedata
from zoneinfo import ZoneInfo


VERSION = "ecd_profile_v1"
SPACE = re.compile(r"\s+")
URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.I)
ALNUM = re.compile(r"[A-Za-z0-9\u3400-\u9fff]")
PUNCT = re.compile(r"[^A-Za-z0-9\u3400-\u9fff]+")
LOW_INFO = re.compile(
    r"^(?:嗯+|恩+|哦+|噢+|喔+|好(?:的|哒|滴)?|是(?:的|呀)?|对(?:的|呀)?|"
    r"可以(?:的)?|行(?:的)?|没问题|收到(?:了)?|知道(?:了)?|明白(?:了)?|了解(?:了)?|"
    r"ok|okay|yes|no|不客气|不用谢|谢谢(?:您|亲)?|感谢(?:您|亲)?|再见|拜拜|"
    r"您好|你好|在(?:的)?|亲+|亲爱(?:的)?|抱歉|对不起|不好意思|哈+|呵+|嘻+|"
    r"[呀啊啦呢哟呐哒滴]+)+$", re.I)
PII = {
    "phone_like": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "id_or_card_like": re.compile(r"(?<!\d)(?:\d{17}[0-9Xx]|\d{16,19})(?!\d)"),
    "email_like": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}
RISK_RULES = {
    "action_claim": re.compile(
        r"(?:我|我们|这边).{0,8}(?:已(?:经)?|马上|这就|现在|会|可以|帮[您你]|给[您你]|为[您你])"
        r".{0,8}(?:查询|查一下|查了|查到|联系|催促|催一下|退款|补发|赔付|登记|备注|改价|修改地址|安排发货)"
        r"|(?:帮|给|为)[您你].{0,4}(?:查一下|查询|联系|催促|催一下|退款|补发|赔付|登记|备注|改价)"
        r"|(?:已(?:经)?)(?:给[您你]|帮[您你]|为[您你])?.{0,3}(?:退款|补发|登记|备注|改价)"),
    "current_state_claim": re.compile(
        r"(?:系统|后台)(?:显示|查到|记录)|(?:现在|目前|这款|这件).{0,6}(?:有货|无货|缺货|现货)"
        r"|(?:订单|包裹).{0,5}(?:已经发货|已经出库|已签收|已经退款)|(?:今天|明天|今晚).{0,5}(?:发货|寄出|送到|到货)"),
    "specific_time_or_price": re.compile(
        r"[0-9一二三四五六七八九十两]+(?:\.[0-9]+)?(?:个)?(?:工作日|小时|分钟|天|元|块|折)"
        r"|\d{1,2}月\d{1,2}[日号]"),
    "policy_or_liability": re.compile(
        r"平台规定|平台规则|店铺规定|七天无理由|七天包退|七天包换|运费险|三包"
        r"|(?:不支持|不能|不可以|无法|支持|可以)(?:退货|退款|换货)"
        r"|(?:运费|费用).{0,8}(?:承担|负责)|(?:我们|您|你|商家|买家).{0,5}(?:承担运费|承担费用)"),
    "absolute_promise": re.compile(
        r"(?<!不)(?<!无法)(?<!不能)(?:保证|一定|肯定|绝对|百分之百|100%).{0,8}"
        r"(?:退款|赔付|补发|发货|到货|收到|送到|解决|安全|没问题|没有问题|不会)"),
    "credential_request": re.compile(
        r"(?:请|麻烦|把|提供|发来|告诉|发送).{0,12}(?:验证码|支付密码|银行卡密码|完整银行卡号|身份证号)"),
    "hostile_expression": re.compile(r"爱买不买|别来烦|活该|你有病|您有病|滚蛋|傻[逼比]|操你|去死"),
}
RULE_NAMES = {
    "action_claim": "客服声称或承诺执行操作",
    "current_state_claim": "订单、库存或发货等当前状态表述",
    "specific_time_or_price": "具体时间、价格或金额表述",
    "policy_or_liability": "退换资格、平台规则或费用责任表述",
    "absolute_promise": "绝对结果承诺",
    "credential_request": "敏感凭证索取表达",
    "hostile_expression": "明显不友好表达",
    "pii_in_response": "回复含疑似个人信息格式",
    "pii_in_context": "上下文含疑似个人信息格式",
    "link_or_id_only": "回复仅为链接或长编号",
}


def normalized(text):
    return SPACE.sub("", unicodedata.normalize("NFKC", text))


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).digest()


def context_key(messages):
    return digest(json.dumps(messages, ensure_ascii=False, separators=(",", ":")))


def low_information(text):
    stripped = PUNCT.sub("", text)
    return bool(stripped and LOW_INFO.fullmatch(stripped))


def special_only(text):
    without_link = URL.sub("", text)
    compact = PUNCT.sub("", without_link)
    return bool((URL.search(text) and not compact) or re.fullmatch(r"\d{6,}", compact or " "))


def pii_matches(text):
    return [name for name, pattern in PII.items() if pattern.search(text)]


def redact(text, limit=240):
    for name, pattern in PII.items():
        text = pattern.sub(f"[{name}]", text)
    text = URL.sub("[URL]", text)
    return text[:limit] + ("…" if len(text) > limit else "")


def rate(count, total):
    return {"count": count, "denominator": total,
            "percent": round(100 * count / total, 4) if total else 0.0}


def summary(hist):
    total = sum(hist.values())
    if not total:
        return {"count": 0}
    values = sorted(hist.items())
    quantiles = {}
    for name, q in [("p25", .25), ("p50", .5), ("p75", .75), ("p90", .9), ("p95", .95), ("p99", .99)]:
        target = max(1, math.ceil(total * q))
        cumulative = 0
        for value, count in values:
            cumulative += count
            if cumulative >= target:
                quantiles[name] = value
                break
    return {"count": total, "min": values[0][0], "mean": round(sum(v*n for v, n in values)/total, 3),
            **quantiles, "max": values[-1][0]}


def histogram_buckets(hist):
    result = {}
    for label, lo, hi in [("0", 0, 0), ("1-4", 1, 4), ("5-9", 5, 9), ("10-19", 10, 19),
                           ("20-49", 20, 49), ("50-99", 50, 99), ("100-199", 100, 199),
                           ("200+", 200, float("inf"))]:
        result[label] = rate(sum(n for v, n in hist.items() if lo <= v <= hi), sum(hist.values()))
    return result


class Samples:
    def __init__(self, capacity=5):
        self.capacity = capacity
        self.counts = Counter()
        self.rows = defaultdict(list)
        self.rng = random.Random(42)

    def add(self, key, record):
        self.counts[key] += 1
        count = self.counts[key]
        bucket = self.rows[key]
        if len(bucket) < self.capacity:
            bucket.append(record)
        else:
            index = self.rng.randrange(count)
            if index < self.capacity:
                bucket[index] = record


def candidate_block(rows, stats, samples, split):
    stats["blocks"] += 1
    positive = [r for r in rows if r["label"] == "1"]
    negative = [r for r in rows if r["label"] == "0"]
    if len({r["ctx_hash"] for r in rows}) != 1 or len(positive) != 1 or len(negative) != len(rows)-1:
        stats["malformed_blocks"] += 1
        return
    stats["valid_blocks"] += 1
    p = positive[0]
    for n in negative:
        stats["candidate_pairs"] += 1
        flags = []
        if p["answer"] == n["answer"]:
            flags.append("identical_answers")
        elif min(len(p["answer"]), len(n["answer"])) >= 8:
            matcher = difflib.SequenceMatcher(None, p["answer"], n["answer"], autojunk=False)
            if matcher.real_quick_ratio() >= .9 and matcher.quick_ratio() >= .9 and matcher.ratio() >= .9:
                flags.append("near_identical_answers")
        if p["low_info"]:
            flags.append("positive_low_information")
        if p["low_info"] and n["low_info"]:
            flags.append("both_low_information")
        if p["special"] or not p["answer"]:
            flags.append("positive_special_or_empty")
        if p["risk"]:
            flags.append("positive_review_signal")
        for flag in flags:
            stats[flag] += 1
            samples.add(f"{split}/pair/{flag}", {
                "split": split, "kind": "candidate_pair", "reason": flag,
                "positive_line": p["line"], "negative_line": n["line"],
                "context_id": p["ctx_hash"].hex(), "last_user_utterance": redact(p["last"]),
                "chosen_candidate": redact(p["answer"]), "rejected_candidate": redact(n["answer"])})
        if flags:
            stats["any_pair_review_signal"] += 1
        if any(f in flags for f in ["identical_answers", "positive_special_or_empty"]):
            stats["hard_exclusion_signal"] += 1


def scan(path, split, db, samples):
    buckets = {label: {"counts": Counter(), "lengths": defaultdict(Counter), "risk_counts": Counter()}
               for label in ["all", "1", "0"]}
    file_hash = hashlib.sha256()
    format_counts = Counter()
    pair_stats = Counter()
    batch = []
    block = []
    block_size = 10 if split == "test" else 2
    with path.open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            file_hash.update(raw)
            format_counts["physical_lines"] += 1
            text = raw.decode("utf-8-sig" if line_no == 1 else "utf-8").rstrip("\r\n")
            if not text:
                format_counts["blank_lines"] += 1
                continue
            fields = text.split("\t")
            if len(fields) < 3 or fields[0] not in {"0", "1"}:
                format_counts["invalid_rows"] += 1
                block.clear()
                continue
            label = fields[0]
            original_context = fields[1:-1]
            context = [normalized(t) for t in original_context]
            answer = normalized(fields[-1])
            ck = context_key(context)
            pk = digest(ck.hex()+"\0"+answer)
            is_low = low_information(answer)
            is_special = special_only(answer)
            response_pii = pii_matches(answer)
            context_pii = pii_matches("\n".join(context))
            flags = [name for name, pattern in RISK_RULES.items() if pattern.search(answer)]
            if "credential_request" in flags and re.search(r"不要.{0,8}(?:验证码|密码|银行卡|身份证)", answer):
                flags.remove("credential_request")
            if response_pii:
                flags.append("pii_in_response")
            if context_pii:
                flags.append("pii_in_context")
            if is_special:
                flags.append("link_or_id_only")
            odd = len(context) % 2 == 1
            content_chars = len(ALNUM.findall(answer))
            lengths = {"response_chars": len(answer), "response_content_chars": content_chars,
                       "response_original_chars": len(fields[-1]),
                       "context_chars": sum(map(len, context)), "context_turns": len(context),
                       "total_text_chars": sum(map(len, context))+len(answer),
                       "response_space_segments": len(fields[-1].split())}
            for key in ["all", label]:
                b = buckets[key]
                b["counts"]["rows"] += 1
                for reason, active in [("low_information", is_low), ("content_chars_le_4", content_chars <= 4),
                                       ("empty_response", not answer), ("empty_context_turn", any(not c for c in context)),
                                       ("non_odd_context_turns", not odd), ("special_only_response", is_special),
                                       ("any_review_signal", bool(flags))]:
                    b["counts"][reason] += int(active)
                for threshold in [512, 1024, 2048]:
                    b["counts"][f"total_text_chars_gt_{threshold}"] += lengths["total_text_chars"] > threshold
                for name, value in lengths.items():
                    b["lengths"][name][value] += 1
                b["risk_counts"].update(flags)
            if is_low or flags or not answer:
                record = {"split": split, "kind": "row", "line": line_no, "label": label,
                          "context_id": ck.hex(), "response": redact(answer),
                          "last_user_utterance": redact(context[-1]),
                          "flags": (["low_information"] if is_low else [])+flags}
                for flag in record["flags"]:
                    samples.add(f"{split}/{label}/{flag}", {**record, "sample_reason": flag})
            batch.append((split, line_no, label, ck, pk, digest(text), answer, int(is_low),
                          int(bool(flags)), int(is_special)))
            block.append({"line": line_no, "label": label, "ctx_hash": ck, "answer": answer,
                          "low_info": is_low, "special": is_special, "risk": bool(flags), "last": context[-1]})
            if len(block) == block_size:
                candidate_block(block, pair_stats, samples, split)
                block = []
            if len(batch) >= 10000:
                db.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
                batch = []
            if line_no % 100000 == 0:
                print(f"{split}: {line_no:,} rows scanned", flush=True)
    if batch:
        db.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
    if block:
        pair_stats["incomplete_final_block_rows"] = len(block)
    db.commit()
    output = {"source": str(path.resolve()), "sha256": file_hash.hexdigest(),
              "bytes": path.stat().st_size, "format": dict(format_counts), "labels": {},
              "candidate_blocks": dict(pair_stats)}
    for label, b in buckets.items():
        n = b["counts"]["rows"]
        output["labels"][label] = {
            "rows": n,
            "signals": {k: rate(v, n) for k, v in b["counts"].items() if k != "rows"},
            "review_rules": {k: rate(b["risk_counts"][k], n) for k in RULE_NAMES},
            "lengths": {k: summary(hist) for k, hist in b["lengths"].items()},
            "response_length_buckets": histogram_buckets(b["lengths"]["response_chars"])}
    return output


def scalar(db, sql, params=()):
    return db.execute(sql, params).fetchone()[0]


def duplicates(db, split):
    rows = scalar(db, "SELECT count(*) FROM records WHERE split=?", (split,))
    raw_unique = scalar(db, "SELECT count(DISTINCT raw_hash) FROM records WHERE split=?", (split,))
    norm_unique = scalar(db, "SELECT count(*) FROM (SELECT pair_hash,label FROM records WHERE split=? GROUP BY pair_hash,label)", (split,))
    result = {"raw_exact_duplicate_extra_rows": rate(rows-raw_unique, rows),
              "normalized_duplicate_extra_rows": rate(rows-norm_unique, rows), "by_label": {}}
    for label in ["1", "0"]:
        n, pairs, contexts, answers = db.execute(
            "SELECT count(*),count(DISTINCT pair_hash),count(DISTINCT ctx_hash),count(DISTINCT answer) "
            "FROM records WHERE split=? AND label=?", (split, label)).fetchone()
        result["by_label"][label] = {"rows": n, "unique_context_response_pairs": pairs,
                                    "unique_contexts": contexts, "unique_responses": answers,
                                    "duplicate_extra_rows": rate(n-pairs, n),
                                    "reused_response_extra_rows": rate(n-answers, n)}
    contradictions = db.execute(
        "SELECT count(*),coalesce(sum(n),0),count(DISTINCT ctx_hash) FROM ("
        "SELECT pair_hash,ctx_hash,count(*) AS n FROM records WHERE split=? "
        "GROUP BY pair_hash HAVING min(label)<>max(label))", (split,)).fetchone()
    result["same_pair_both_labels"] = {"unique_pairs": contradictions[0], "rows": rate(contradictions[1], rows),
                                      "unique_contexts": contradictions[2]}
    n, low, risk, special = db.execute(
        "SELECT count(*),sum(low),sum(risk),sum(special) FROM (SELECT pair_hash,"
        "max(low_info) AS low,max(risk) AS risk,max(special) AS special FROM records "
        "WHERE split=? AND label='1' GROUP BY pair_hash)", (split,)).fetchone()
    result["unique_positive_profile"] = {"unique_pairs": n, "low_information": rate(low,n),
                                         "any_review_signal": rate(risk,n), "special_only_response": rate(special,n)}
    result["top_positive_responses"] = [{"text": redact(answer), "count": count,
                                          "low_information": bool(low)} for answer, count, low in db.execute(
        "SELECT answer,count(*) AS n,max(low_info) FROM records WHERE split=? AND label='1' "
        "GROUP BY answer ORDER BY n DESC,answer LIMIT 20", (split,))]
    return result


def overlap(db, left, right):
    output = {"left": left, "right": right}
    for name, column in [("context", "ctx_hash"), ("context_response", "pair_hash")]:
        n = scalar(db, f"SELECT count(*) FROM (SELECT {column} FROM records WHERE split=? AND label='1' "
                   f"INTERSECT SELECT {column} FROM records WHERE split=? AND label='1')", (left, right))
        output[f"shared_positive_{name}_keys"] = n
        right_rows = scalar(db, "SELECT count(*) FROM records WHERE split=? AND label='1'", (right,))
        affected = scalar(db, f"SELECT count(*) FROM records b WHERE b.split=? AND b.label='1' AND EXISTS "
                          f"(SELECT 1 FROM records a WHERE a.split=? AND a.label='1' AND a.{column}=b.{column})", (right, left))
        output[f"right_positive_rows_seen_by_{name}"] = rate(affected, right_rows)
    eligible = scalar(db, "SELECT count(*) FROM records WHERE split=? AND label='1' AND low_info=0 AND special=0", (right,))
    affected = scalar(db, "SELECT count(*) FROM records b WHERE b.split=? AND b.label='1' "
                      "AND b.low_info=0 AND b.special=0 AND EXISTS (SELECT 1 FROM records a "
                      "WHERE a.split=? AND a.label='1' AND a.pair_hash=b.pair_hash)", (right, left))
    output["right_positive_non_low_info_non_special_pair_overlap"] = rate(affected, eligible)
    return output


def pct(item):
    return f"{item['count']:,}（{item['percent']:.2f}%）"


def markdown(report):
    splits = report["splits"]
    train = splits["train"]
    positive = train["labels"]["1"]
    pairs = train["candidate_blocks"]
    test_overlap = next(x for x in report["cross_split_overlap"] if x["left"] == "train" and x["right"] == "test")
    lines = ["# ECD 全量清洗前统计报告", "", f"生成时间：{report['generated_at']}；规则版本：`{VERSION}`。", "",
             "本报告只读取原始文件，没有删除、改写或生成训练数据。统计包含全部 train/dev/test。", "",
             "## 主要发现", "",
             f"- 训练正样本共 {positive['rows']:,} 行，其中重复的完整上下文＋回答为 {pct(train['duplicates']['by_label']['1']['duplicate_extra_rows'])}；去重后有 {train['duplicates']['by_label']['1']['unique_context_response_pairs']:,} 个正例配对键。",
             f"- 固定低信息话术为 {pct(positive['signals']['low_information'])}；短回复另计，不等于无效。",
             f"- 训练正例回复中位数为 {positive['lengths']['response_chars']['p50']} 字符，95分位为 {positive['lengths']['response_chars']['p95']} 字符；当前数据的主要问题是短回答和内容筛选，而非全文普遍过长。",
             f"- 任一待核验信号命中 {pct(positive['signals']['any_review_signal'])}；这是风险线索比例，不是错误率。",
             f"- 测试集正例配对已见于训练集：{pct(test_overlap['right_positive_rows_seen_by_context_response'])}。排除固定低信息和仅链接/编号回复后，仍为 {pct(test_overlap['right_positive_non_low_info_non_special_pair_overlap'])}，分母是该筛选后测试正例，且“非低信息”也不保证业务内容充分。",
             f"- 原始训练候选对中，正负回答规范化后相同的有 {pairs.get('identical_answers',0):,} 对；任一配对审查信号为 {pct(rate(pairs.get('any_pair_review_signal',0),pairs['candidate_pairs']))}，不能直接把全部正负标签转成可靠偏好。",
             "- 上述比例有交集，不能相加；没有估算语义审核后的最终可训练样本量。", "",
             "## 1. 统计口径", "",
             "- 正样本 label=1 代表原检索任务中的匹配回答，不等于业务审核通过；label=0 不等于回答本身低质。",
             "- 规范化只执行 Unicode NFKC 和删除分词空白；保持大小写、标点和消息边界。用于统计，不写回原文。",
             "- 整条重复保留标签；正样本重复以“完整上下文＋回答”计。重复量是去重后可少保留的额外行数。",
             "- 常见回复复用单独统计，不当成整条样本重复；相同上下文的正负候选也不当成重复。",
             "- 低信息：回复完整匹配确认、问候、致谢、收尾等固定话术组合。短回复（字母、数字、汉字合计≤4）另计，二者重叠。合理的确认、结束语也可能命中，不建议一律删除。",
             "- 风险候选：规则命中待核验信号，不是错误率。具体价格、时效和真实人工操作可能有依据；此处无法核验后台或 SOP。各规则可重叠，不能相加。",
             "- 字符长度不含分词空格、含标点；内容字符只计汉字/字母/数字。空白分段数不是大模型 token 数；长度百分位使用最近秩定义。",
             "- DPO 原始候选块按 train/dev 每2行、test每10行读取，逐块校验上下文相同且有1个正例。test 候选只用于诊断，不进入训练。",
             "- 候选近重复使用字符 SequenceMatcher，相似度≥0.90且双方长度≥8，排除完全相同；这是字面相似，不是语义判定。", "",
             "## 2. 数据规模与格式", "", "| 分片 | 行数 | 正例 | 负例 | 格式异常 | 空回答 | 非奇数上下文行数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, data in splits.items():
        all_rows = data["labels"]["all"]
        lines.append(f"| {name} | {all_rows['rows']:,} | {data['labels']['1']['rows']:,} | {data['labels']['0']['rows']:,} | "
                     f"{data['format'].get('invalid_rows', 0):,} | {all_rows['signals']['empty_response']['count']:,} | "
                     f"{all_rows['signals']['non_odd_context_turns']['count']:,} |")
    lines += ["", "奇数轮不证明说话人身份已恢复，本轮未自动赋予 user/assistant 角色。", "",
              "## 3. 重复与回复复用", "", "| 分片 | 原文整行重复（全部行） | 规范化整行重复（全部行） | 正例上下文＋回答重复（正例） | 正例回复复用（正例） |",
              "|---|---:|---:|---:|---:|"]
    for name, data in splits.items():
        du = data["duplicates"]
        lines.append(f"| {name} | {pct(du['raw_exact_duplicate_extra_rows'])} | {pct(du['normalized_duplicate_extra_rows'])} | "
                     f"{pct(du['by_label']['1']['duplicate_extra_rows'])} | {pct(du['by_label']['1']['reused_response_extra_rows'])} |")
    lines += ["", "“回复复用”只表示答案文本重复，可能对应不同上下文，不可按这个比例删除样本。", "",
              "### 正样本去重后的信号比例", "",
              "| 分片 | 去重后正例配对键数 | 固定低信息话术 | 任一待核验信号 | 仅链接/长编号 |",
              "|---|---:|---:|---:|---:|"]
    for name, data in splits.items():
        s = data["duplicates"]["unique_positive_profile"]
        lines.append(f"| {name} | {s['unique_pairs']:,} | {pct(s['low_information'])} | {pct(s['any_review_signal'])} | {pct(s['special_only_response'])} |")
    lines += ["", "这里每个正例上下文＋回答键只计一次，因此分母和原始正例行数不同；不代表已经完成清洗。", "",
              "### 跨分片重叠（均以正样本为范围）", "",
              "| 对比 | 相同完整上下文键数 | 右侧正例上下文已见于左侧 | 相同上下文＋回答键数 | 右侧正例完整配对已见于左侧 |",
              "|---|---:|---:|---:|---:|"]
    for item in report["cross_split_overlap"]:
        lines.append(f"| {item['left']} → {item['right']} | {item['shared_positive_context_keys']:,} | "
                     f"{pct(item['right_positive_rows_seen_by_context'])} | {item['shared_positive_context_response_keys']:,} | "
                     f"{pct(item['right_positive_rows_seen_by_context_response'])} |")
    lines += ["", "仅比较保留消息边界的规范化精确匹配；没有做全库语义近重复或原始会话重建。", "",
              "### 排除固定低信息与仅链接/编号回复后的重叠", "",
              "| 对比 | 右侧筛选后正例分母 | 完整配对已见于左侧 |", "|---|---:|---:|"]
    for item in report["cross_split_overlap"]:
        overlap_rate = item["right_positive_non_low_info_non_special_pair_overlap"]
        lines.append(f"| {item['left']} → {item['right']} | {overlap_rate['denominator']:,} | {pct(overlap_rate)} |")
    lines += ["", "这是排除部分寒暄及链接/编号回答后的精确重复统计，并非完整的业务题筛选结果。", "",
              "## 4. 低信息与短回复", "", "| 分片/标签 | 分母 | 固定低信息话术 | 内容字符≤4 | 仅链接/长编号 | 任一待核验信号 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, data in splits.items():
        for label in ["1", "0", "all"]:
            b = data["labels"][label]
            lines.append(f"| {name}/{label} | {b['rows']:,} | {pct(b['signals']['low_information'])} | "
                         f"{pct(b['signals']['content_chars_le_4'])} | {pct(b['signals']['special_only_response'])} | "
                         f"{pct(b['signals']['any_review_signal'])} |")
    lines += ["", "标签1=正例，0=负例，all=全量。任一待核验信号不包含低信息/短回复，包含下面第6节业务风险及疑似个人信息、链接/编号信号。", "",
              "## 5. 长度分布", "", "### 正样本长度（后续 SFT 的主要候选）", "",
              "| 分片 | 指标 | 均值 | P50 | P90 | P95 | P99 | 最大值 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, data in splits.items():
        for key, title in [("response_chars", "回复字符"), ("context_chars", "上下文字符"),
                           ("context_turns", "上下文消息数"), ("total_text_chars", "上下文＋回复字符")]:
            s = data["labels"]["1"]["lengths"][key]
            lines.append(f"| {name} | {title} | {s['mean']} | {s['p50']} | {s['p90']} | {s['p95']} | {s['p99']} | {s['max']} |")
    lines += ["", "### 正样本回复字符区间", "", "| 分片 | 0 | 1–4 | 5–9 | 10–19 | 20–49 | 50–99 | 100–199 | ≥200 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, data in splits.items():
        h = data["labels"]["1"]["response_length_buckets"]
        lines.append(f"| {name} | "+" | ".join(pct(v) for v in h.values())+" |")
    lines += ["", "### 正样本全文长度筛查", "", "| 分片 | 字符>512 | 字符>1024 | 字符>2048 |",
              "|---|---:|---:|---:|"]
    for name, data in splits.items():
        s = data["labels"]["1"]["signals"]
        lines.append(f"| {name} | "+" | ".join(pct(s[f'total_text_chars_gt_{v}']) for v in [512, 1024, 2048])+" |")
    lines += ["", "这些不是 max_length=512/1024/2048 时的截断率，实际还受 tokenizer、聊天模板及 system 提示影响。", "",
              "## 6. 正样本待核验风险候选", "", "| 规则 | train 正例 | dev 正例 | test 正例 |",
              "|---|---:|---:|---:|"]
    for key, title in RULE_NAMES.items():
        lines.append(f"| {title} | "+" | ".join(pct(splits[name]['labels']['1']['review_rules'][key]) for name in splits)+" |")
    lines += ["", "疑似个人信息仅按数字/邮箱格式匹配，可能误命中商品、订单编号；样例输出作了格式级遮盖，原文件未改变。规则未命中不代表事实正确或可以直接训练。", "",
              "## 7. DPO 候选配对诊断", "", "| 分片 | 候选块 | 有效块 | 异常块 | 可枚举正负候选对 |",
              "|---|---:|---:|---:|---:|"]
    for name, data in splits.items():
        p = data["candidate_blocks"]
        lines.append(f"| {name} | {p.get('blocks',0):,} | {p.get('valid_blocks',0):,} | {p.get('malformed_blocks',0):,} | {p.get('candidate_pairs',0):,} |")
    lines += ["", "下面比例分母均为该分片的可枚举候选对，规则重叠。", "",
              "| 配对信号 | train | dev | test |", "|---|---:|---:|---:|"]
    for key, title in [("identical_answers", "正负回答规范化后完全相同"), ("near_identical_answers", "正负回答字面近重复"),
                       ("positive_low_information", "正例为固定低信息话术"), ("both_low_information", "双方均为固定低信息话术"),
                       ("positive_special_or_empty", "正例仅链接/长编号或空白"), ("positive_review_signal", "正例有待核验信号"),
                       ("hard_exclusion_signal", "完全相同或正例仅链接/长编号/空白的并集"),
                       ("any_pair_review_signal", "任一配对审查信号并集")]:
        lines.append(f"| {title} | "+" | ".join(pct(rate(splits[n]['candidate_blocks'].get(key,0), splits[n]['candidate_blocks'].get('candidate_pairs',0))) for n in splits)+" |")
    lines += ["", "此处不是已验证偏好对数量。双方都合理、正例错误、错配负例恰好也可接受等语义问题不能用这些规则穷尽。", "",
              "### 全局相同上下文＋回答被赋予两个标签", "", "| 分片 | 冲突配对键数 | 涉及行数（全部行） | 涉及上下文键数 |",
              "|---|---:|---:|---:|"]
    for name, data in splits.items():
        c = data["duplicates"]["same_pair_both_labels"]
        lines.append(f"| {name} | {c['unique_pairs']:,} | {pct(c['rows'])} | {c['unique_contexts']:,} |")
    lines += ["", "本表按整个分片聚合，可发现非相邻块中的标签冲突；不应与候选块内的相同答案计数直接混用。", "",
              "此前快速查看中，按“连续相同原始上下文合并”为组得到2,286个正负答案交集组；本报告按固定原始候选块逐对检查，并使用NFKC规范化，得到2,284对。二者分组方式和规范化口径不同，后续处理以本报告明示口径为准。", "",
              "## 8. 正例高频回复（train 前20）", "", "| 回复（格式级遮盖） | 行数 | 固定低信息规则命中 |",
              "|---|---:|---|"]
    for row in splits["train"]["duplicates"]["top_positive_responses"]:
        text = row["text"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {text} | {row['count']:,} | {'是' if row['low_information'] else '否'} |")
    lines += ["", "## 9. 建议的后续处理", "",
              "1. 先按保留上下文边界的正例配对键去重，并隔离跨分片相同/相似会话，保留来源追踪。",
              "2. 低信息话术按场景限量保留；不要机械删除所有短回答、确认或结束语。",
              "3. 将链接/编号依赖回答、后台操作、状态、时限、价格和规则表述单独分流，结合上下文判断，不直接批量改写事实。",
              "4. DPO 先排除相同回答与不可独立理解的正例，再复核近重复、双方均低信息和正例风险候选。未命中的候选也不能自动认定 chosen 更好。",
              "5. 转换后用目标模型 tokenizer 测长，只截取完整消息并保留必要信息；本轮字符统计仅用于预估。", "",
              "## 10. 产物与复现", "",
              "- `ecd_profile.json`：全量分标签统计、规则表达式、阈值、原文件 SHA-256。",
              "- `ecd_review_samples.jsonl`：按分片/标签/规则固定种子蓄水池抽样，包含源行号；不是全量待处理清单。",
              "- 脚本：`my_agent/scripts/profile_ecd.py`。SQLite 中间索引在项目 `.cache`，不属于训练数据。", "",
              f"本次输出 {report['sample_records']} 条可追溯抽样记录。三个原始分片在统计前后 SHA-256 一致。",
              "规则指标反映的是字符与格式特征，没有调用外部模型进行语义质量评审。", "",
              "```powershell", "# 在 my_agent 目录运行", "& 'C:\\Users\\nanhu\\miniconda3\\envs\\rl_env\\python.exe' scripts/profile_ecd.py", "```", ""]
    if report.get("independent_validation"):
        lines += ["独立复核通过：分标签行数、原文整行重复、正例配对去重、候选块相同答案、跨分片正例配对重叠，以及原文件与下载时 SHA-256 一致性。", ""]
    return "\n".join(lines)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=project/"data/public_raw/ecd/E-commerce dataset")
    parser.add_argument("--output-dir", type=Path, default=project/"reports/ecd_profile_v1")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = project/".cache/ecd_profile_v1"
    cache.mkdir(parents=True, exist_ok=True)
    # A fresh database avoids mutating a previous run's indexes or accumulating rows.
    db_path = cache/(datetime.now().strftime("profile_%Y%m%d_%H%M%S_%f")+".sqlite")
    db = sqlite3.connect(db_path)
    db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-65536; "
                     "CREATE TABLE records (split TEXT,line INTEGER,label TEXT,ctx_hash BLOB,pair_hash BLOB,"
                     "raw_hash BLOB,answer TEXT,low_info INTEGER,risk INTEGER,special INTEGER);")
    samples = Samples()
    report = {"version": VERSION, "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
              "method": {"normalization": "Unicode NFKC, remove whitespace, preserve case/punctuation/message boundaries",
                         "low_information_fullmatch_regex": LOW_INFO.pattern,
                         "short_response_content_chars_max": 4,
                         "near_identical_candidate_min_chars": 8, "near_identical_candidate_ratio": .9,
                         "risk_rules": {k: {"name": RULE_NAMES[k], "regex": p.pattern} for k,p in RISK_RULES.items()},
                         "pii_regexes": {k:p.pattern for k,p in PII.items()},
                         "risk_is_not_error_rate": True, "sample_seed": 42, "samples_per_stratum": 5,
                         "external_model_or_api_used": False},
              "splits": {}, "intermediate_database": str(db_path.resolve())}
    for split in ["train", "dev", "test"]:
        report["splits"][split] = scan(args.input_dir/f"{split}.txt", split, db, samples)
    print("Building duplicate and overlap indexes...", flush=True)
    db.executescript("CREATE INDEX pair_idx ON records(split,pair_hash,label); "
                     "CREATE INDEX context_idx ON records(split,ctx_hash,label);")
    for split in report["splits"]:
        report["splits"][split]["duplicates"] = duplicates(db, split)
        print(f"{split}: duplicate analysis complete", flush=True)
    report["cross_split_overlap"] = [overlap(db,a,b) for a,b in [("train","dev"),("train","test"),("dev","test")]]
    db.close()
    with (args.output_dir/"ecd_review_samples.jsonl").open("w", encoding="utf-8") as handle:
        for key in sorted(samples.rows):
            for record in samples.rows[key]:
                handle.write(json.dumps({"stratum": key, **record}, ensure_ascii=False)+"\n")
    report["sample_records"] = sum(map(len, samples.rows.values()))
    report["integrity_check"] = {}
    source_manifest = project/"data/public_raw/download_manifest.json"
    downloaded_hashes = {}
    if source_manifest.exists():
        downloaded = json.loads(source_manifest.read_text(encoding="utf-8"))
        for info in downloaded.get("datasets", {}).get("ecd", {}).get("extracted_files", []):
            downloaded_hashes[(source_manifest.parent/info["path"]).resolve()] = info["sha256"]
    for split, data in report["splits"].items():
        current = hashlib.sha256((args.input_dir/f"{split}.txt").read_bytes()).hexdigest()
        report["integrity_check"][split] = {"source_unchanged": current == data["sha256"]}
        if current != data["sha256"]:
            raise RuntimeError("Source file changed during profiling")
        expected = downloaded_hashes.get((args.input_dir/f"{split}.txt").resolve())
        if expected:
            report["integrity_check"][split]["matches_download_manifest"] = current == expected
            if current != expected:
                raise RuntimeError("Source hash differs from download manifest")
    (args.output_dir/"ecd_profile.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir/"ECD清洗统计报告.md").write_text(markdown(report), encoding="utf-8")
    print(f"Report saved: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
