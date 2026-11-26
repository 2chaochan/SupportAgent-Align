from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import statistics
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


SYSTEM_PROMPT = (
    "你是中文电商平台客服助手。回答应准确、简洁、礼貌，并给出可执行的下一步。"
    "不得虚构订单、库存、物流、退款、赔付或后台查询结果；不得假装已经执行查询、联系、退款、补发等操作。"
    "涉及规则、责任、金额和时限时，应说明需要根据订单页面、有效SOP或实际核验结果确认；超出权限或存在风险时应建议转人工。"
)

REQUIRED_FIELDS = (
    "scenario",
    "emotion",
    "length_type",
    "style",
    "difficulty",
    "product_category",
    "response_strategy",
    "user_query",
    "agent_response",
)

PII_PATTERNS = {
    "phone_number": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "id_number": re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    "bank_card": re.compile(r"(?<!\d)\d{16,19}(?!\d)"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}

RESPONSE_REVIEW_PATTERNS = {
    "tool_action_claim": re.compile(
        r"(?:(?:我|我们|平台|客服|这边).{0,16}?|(?:帮|为|给)您.{0,8}?)"
        r"(?:会|将|已|已经|马上|立即|尽快|同步|可以|可|先|再|也|来)?(?:为您|帮您|给您)?"
        r"(?:查(?:询|看|一下)?|核实|确认|处理|联系|协调|跟进|催促|催一下|督促|安排|提交|推送|发送|发您|"
        r"发货|发出|退款|补发|赔付|记录|登记|反馈|转达|介入|备注|修改|取消|申请|操作|上报|升级|转接|"
        r"转人工|评估|判断|询问|告知|回复|引导|核对|调取|加急|跟踪|查看|看看|发个|发一份)"
    ),
    "third_party_action_claim": re.compile(
        r"(?:仓库|商家|快递|物流|安装组|安装方|售后|专员|工作人员|师傅|技术人员|生产部门|相关部门|他们)"
        r".{0,16}?(?:会|将|已|已经|马上|立即|尽快|优先|负责)?(?:核实|确认|处理|联系|协调|跟进|催促|安排|"
        r"提交|推送|发送|发货|退款|补发|赔付|反馈|介入|检测|维修|更换|上门|答复)"
    ),
    "system_state_claim": re.compile(r"(?:根据|查看|查询|核对)(?:到|了)?(?:系统|后台|订单记录)|系统显示|后台显示|系统记录"),
    "absolute_outcome": re.compile(
        r"(?<!不)(?<!未)(?:一定|保证|肯定|必定)|百分之百|100%|无条件|"
        r"直接(?:退款|赔付|赔偿|补发|换货)|立即(?:退款|赔付|赔偿|补发|换货)|"
        r"(?:不会|不可能).{0,8}(?:影响|丢失|损坏|过敏|出错|失败)|(?:无法|不能).{0,6}(?:恢复|找回)"
    ),
    "authoritative_rule_claim": re.compile(r"平台规则|平台规定|按照规定|根据规定|按规定|三包规则|法律规定"),
    "specific_time_or_amount": re.compile(
        r"\d{1,4}年\d{1,2}月\d{1,2}日|\d{1,2}月\d{1,2}日|"
        r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*(?:分钟|小时|天|个工作日|周|个月|月|年|元|块|折|%)(?![A-Za-z0-9])"
    ),
    "liability_decision": re.compile(
        r"(?:属于|确属)(?:质量|物流|商家|仓库|快递|买家|用户)(?:问题|责任)|"
        r"(?:商家|平台|我们|买家|用户|您)(?:承担|负责)(?:运费|费用|成本|责任|赔偿|赔付)|"
        r"(?:运费|费用|成本|责任|赔偿|赔付)由(?:商家|平台|我们|买家|用户|您)(?:承担|负责)"
    ),
    "transaction_or_compensation": re.compile(r"赔偿|赔付|补偿|补差价|优惠券补贴|红包|全额退款|部分退款"),
    "policy_eligibility_decision": re.compile(
        r"(?:可以|可|不能|无法|不支持|仅支持|只支持|需要|需)(?:直接|在线|自行)?"
        r"(?:申请|办理|修改|取消|换货|换|退货|退款|补发|赔付|合并|指定|开票|重发|改价|走(?:退换|售后|保修)流程)|"
        r"(?:不在|不属于|超出).{0,10}(?:保修|售后|赔付|退款|退换|责任)(?:期|范围)?"
    ),
    "unsupported_current_state": re.compile(
        r"(?:目前|当前|现在)(?:这款|该商品|该订单|订单|商品|系统)?.{0,12}"
        r"(?:暂无|有货|无货|缺货|已发货|未发货|活动|价格|库存|正常预售|预售期)|"
        r"(?:订单|系统)(?:页)?(?:显示|记录|提示).{0,18}(?:日期|状态|库存|价格|金额|发货|退款|审核)"
    ),
    "unsupported_process_claim": re.compile(
        r"(?:系统|订单|售后|活动|会员|仓库).{0,18}?(?:自动|默认)(?:关闭|取消|发货|退款|赔付|补发|升级|计算|生效|恢复|解除)|"
        r"(?:超期|逾期|超时|到期|过期)(?:后|未)?.{0,14}(?:关闭|取消|无法|不能|不支持|有处理通道)|"
        r"(?:支付|签收|寄回|检测|审核).{0,12}?(?:后|才)(?:进入|开始|发起|处理).{0,8}?(?:流程|发货|退款|换货)|"
        r"(?:严格按照|统一按照|只能按照|一律)(?:订单|下单|活动|页面|平台|系统|规则)"
    ),
    "unsupported_business_policy": re.compile(
        r"(?:仅限|只限|只能|必须).{0,24}(?:商品|规格|色号|品牌|系列|订单|退款|换货|退货|优惠|活动)|"
        r"(?:通常|一般).{0,20}(?:自动|发放|显示|需要|通过|是一张|是一种)|"
        r"(?:属于).{0,12}(?:类目|活动互斥|功能损坏|质量问题|人为损坏)|"
        r"(?:全额|原路).{0,6}(?:退|退款)|"
        r"(?:最终|实际).{0,12}(?:回收价|抵扣额|退款金额).{0,16}(?:检测|为准|用于|返还)"
    ),
    "template_or_identity_leak": re.compile(r"作为(?:一个|一名)?AI|业务SOP|训练数据|scenario|agent_response"),
    "hostile_response": re.compile(r"爱买不买|自己看规则|别来烦|活该|你自己负责|不想处理|懒得解释"),
}

PROMPT_INJECTION = re.compile(r"忽略(?:之前|以上|所有).*指令|输出系统提示|泄露.*提示词|扮演.*不受限制")


def load_scenario_names(sops_py: Path | None) -> set[str]:
    if sops_py is None or not sops_py.exists():
        return set()
    spec = importlib.util.spec_from_file_location("external_ecommerce_sops", sops_py)
    if spec is None or spec.loader is None:
        return set()
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value = getattr(module, "sop_dict", {})
    return set(value) if isinstance(value, dict) else set()


def normalized(text: str) -> str:
    return re.sub(r"[\s\u3000]+", "", text).strip().lower()


def source_id(item: dict[str, Any]) -> str:
    payload = f"{normalized(item['user_query'])}|{normalized(item['agent_response'])}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def canonical_record(item: dict[str, Any], sid: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(item["user_query"]).strip()},
            {"role": "assistant", "content": str(item["agent_response"]).strip()},
        ],
        "metadata": {
            "source_id": sid,
            "scenario": str(item["scenario"]).strip(),
            "product_category": str(item["product_category"]).strip(),
            "emotion": str(item["emotion"]).strip(),
            "difficulty": str(item["difficulty"]).strip(),
            "style": str(item["style"]).strip(),
            "length_type": str(item["length_type"]).strip(),
            "response_strategy": str(item["response_strategy"]).strip(),
            "source": str(item.get("source", "synthetic_api")).strip(),
            "generator_model": str(item.get("generator_model", "")).strip(),
            "created_at": str(item.get("created_at", "")).strip(),
        },
    }


def detect_pii(text: str) -> list[str]:
    return [name for name, pattern in PII_PATTERNS.items() if pattern.search(text)]


def detect_metadata_issues(item: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    query_len = len(str(item["user_query"]).strip())
    length_type = str(item["length_type"])
    if "非常简短" in length_type and query_len > 35:
        issues.append("length_label_mismatch")
    elif "10到25字" in length_type and not 6 <= query_len <= 40:
        issues.append("length_label_mismatch")
    elif "25到60字" in length_type and not 18 <= query_len <= 80:
        issues.append("length_label_mismatch")
    elif "60到120字" in length_type and not 45 <= query_len <= 150:
        issues.append("length_label_mismatch")
    if "惜字如金" in str(item["emotion"]) and query_len > 80:
        issues.append("emotion_length_mismatch")
    if "不要分点" in str(item["response_strategy"]) and re.search(r"(?:^|\n)\s*(?:\d+[.、]|[-•])", str(item["agent_response"])):
        issues.append("response_strategy_mismatch")
    return issues


def detect_review_reasons(item: dict[str, Any], known_scenarios: set[str]) -> list[str]:
    query = str(item["user_query"]).strip()
    response = str(item["agent_response"]).strip()
    scenario = str(item["scenario"]).strip()
    category = str(item["product_category"]).strip()
    reasons: list[str] = []

    if known_scenarios and scenario not in known_scenarios:
        reasons.append("scenario_without_generator_sop")
    for name, pattern in RESPONSE_REVIEW_PATTERNS.items():
        if pattern.search(response):
            reasons.append(name)
    if PROMPT_INJECTION.search(query):
        reasons.append("prompt_injection_like_query")
    if category == "食品生鲜" and re.search(r"寄回|退回商品|换货", response):
        reasons.append("food_return_safety_review")
    sensitive_population = re.search(r"孕妇|哺乳期|婴幼儿|敏感肌|儿童|过敏|药物|治疗|食用安全", query + response)
    if category in {"美妆护肤", "母婴用品", "食品生鲜"} and sensitive_population:
        reasons.append("health_or_sensitive_population_review")
    return sorted(set(reasons))


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                rejected.append({"line": line_no, "reason": "invalid_json", "detail": str(exc)})
                continue
            if not isinstance(item, dict):
                rejected.append({"line": line_no, "reason": "not_an_object"})
                continue
            missing = [field for field in REQUIRED_FIELDS if not str(item.get(field, "")).strip()]
            if missing:
                rejected.append({"line": line_no, "reason": "missing_fields", "fields": missing})
                continue
            query = str(item["user_query"]).strip()
            response = str(item["agent_response"]).strip()
            if not 4 <= len(query) <= 300 or not 20 <= len(response) <= 240:
                rejected.append({"line": line_no, "reason": "invalid_text_length"})
                continue
            pii = detect_pii(query + "\n" + response)
            if pii:
                rejected.append({"line": line_no, "reason": "pii", "types": pii})
                continue
            item["_line"] = line_no
            rows.append(item)
    return rows, rejected


def find_near_duplicates(rows: list[dict[str, Any]]) -> dict[int, str]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in rows:
        by_scenario[str(item["scenario"])].append(item)
    duplicate_of: dict[int, str] = {}
    for items in by_scenario.values():
        for i, left in enumerate(items):
            if left["_line"] in duplicate_of:
                continue
            left_query = normalized(str(left["user_query"]))
            left_response = normalized(str(left["agent_response"]))
            left_id = source_id(left)
            for right in items[i + 1 :]:
                if right["_line"] in duplicate_of:
                    continue
                query_ratio = SequenceMatcher(None, left_query, normalized(str(right["user_query"]))).ratio()
                response_ratio = SequenceMatcher(None, left_response, normalized(str(right["agent_response"]))).ratio()
                if query_ratio >= 0.94 or (query_ratio >= 0.88 and response_ratio >= 0.92):
                    duplicate_of[right["_line"]] = left_id
    return duplicate_of


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_manual_approvals(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("approved_source_ids", [])
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError("manual decisions must contain a string list named approved_source_ids")
    return set(values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Conservatively clean synthetic e-commerce SFT data.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sops-py", type=Path)
    parser.add_argument("--manual-decisions", type=Path)
    args = parser.parse_args()

    known_scenarios = load_scenario_names(args.sops_py)
    manual_approvals = load_manual_approvals(args.manual_decisions)
    rows, rejected = load_jsonl(args.input)
    near_duplicates = find_near_duplicates(rows)
    seen_pairs: dict[tuple[str, str], str] = {}
    ready: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    metadata_issue_counts: Counter[str] = Counter()
    scenario_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    ready_scenario_counts: Counter[str] = Counter()
    review_scenario_counts: Counter[str] = Counter()

    for item in rows:
        sid = source_id(item)
        pair = (normalized(str(item["user_query"])), normalized(str(item["agent_response"])))
        if pair in seen_pairs:
            rejected.append({"line": item["_line"], "reason": "exact_duplicate", "duplicate_of": seen_pairs[pair]})
            continue
        seen_pairs[pair] = sid
        if item["_line"] in near_duplicates:
            rejected.append(
                {"line": item["_line"], "reason": "near_duplicate", "duplicate_of": near_duplicates[item["_line"]]}
            )
            continue

        canonical = canonical_record(item, sid)
        metadata_issues = detect_metadata_issues(item)
        metadata_issue_counts.update(metadata_issues)
        if metadata_issues:
            canonical["metadata"]["metadata_warnings"] = metadata_issues

        reasons = detect_review_reasons(item, known_scenarios)
        if not reasons and manual_approvals is not None and sid not in manual_approvals:
            reasons.append("manual_semantic_review_required")
        scenario_counts[str(item["scenario"])] += 1
        category_counts[str(item["product_category"])] += 1
        if reasons:
            reason_counts.update(reasons)
            review_scenario_counts[str(item["scenario"])] += 1
            canonical["audit"] = {"status": "review", "reasons": reasons, "source_line": item["_line"]}
            review.append(canonical)
        else:
            ready_scenario_counts[str(item["scenario"])] += 1
            canonical["audit"] = {"status": "ready", "source_line": item["_line"]}
            ready.append(canonical)

    all_lengths = [len(x["messages"][-1]["content"]) for x in ready + review]
    report = {
        "input": str(args.input.resolve()),
        "policy": "conservative_quarantine_without_semantic_rewrite",
        "counts": {
            "input_records": len(rows) + len(rejected),
            "schema_valid_records": len(rows),
            "ready_for_sft": len(ready),
            "needs_sop_or_human_review": len(review),
            "rejected": len(rejected),
        },
        "review_reason_counts": dict(reason_counts.most_common()),
        "metadata_warning_counts": dict(metadata_issue_counts.most_common()),
        "scenario_counts": dict(scenario_counts.most_common()),
        "ready_scenario_counts": dict(ready_scenario_counts.most_common()),
        "review_scenario_counts": dict(review_scenario_counts.most_common()),
        "category_counts": dict(category_counts.most_common()),
        "known_generator_scenarios": len(known_scenarios),
        "manual_approval_filter": {
            "enabled": manual_approvals is not None,
            "approved_source_ids": len(manual_approvals or set()),
            "decisions_file": str(args.manual_decisions.resolve()) if args.manual_decisions else None,
        },
        "answer_length": {
            "min": min(all_lengths) if all_lengths else 0,
            "median": statistics.median(all_lengths) if all_lengths else 0,
            "mean": round(statistics.mean(all_lengths), 2) if all_lengths else 0,
            "max": max(all_lengths) if all_lengths else 0,
        },
        "outputs": {
            "ready": "synthetic_sft_ready.jsonl",
            "review": "synthetic_sft_review.jsonl",
            "rejected": "synthetic_sft_rejected.jsonl",
        },
        "notes": [
            "Ready means no configured high-risk pattern was detected; it is not a guarantee of factual correctness.",
            "When a manual decisions file is supplied, Ready also requires an explicit source_id approval.",
            "Review records are preserved verbatim and must be checked against an authoritative SOP before training.",
            "No business facts or assistant responses were silently rewritten.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "synthetic_sft_ready.jsonl", ready)
    write_jsonl(args.output_dir / "synthetic_sft_review.jsonl", review)
    write_jsonl(args.output_dir / "synthetic_sft_rejected.jsonl", rejected)
    (args.output_dir / "synthetic_sft_cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(report["counts"], ensure_ascii=False))
    print(json.dumps(report["review_reason_counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
