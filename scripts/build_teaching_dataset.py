from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


DATASET_VERSION = "teaching_ecommerce_v1"
SYSTEM_PROMPT = (
    "你是‘星舟商城’教学沙盒中的中文电商客服Agent。只依据模拟业务SOP回答。"
    "你可以解释规则、提供页面操作步骤并建议转人工，但不能声称已经查询后台或已经执行退款、补发、改价、催单、联系仓库等动作。"
    "涉及订单状态、库存、责任、金额、时限或安全问题时，应说明核验条件和下一步。"
    "不要索要验证码、密码、完整银行卡号或身份证号。"
)

SECTION_NAMES = ("触发条件", "处理规则", "风险边界", "建议风格", "禁止表达")
META_LEAK_PATTERNS = (
    "触发条件",
    "处理规则",
    "风险边界",
    "建议风格",
    "禁止表达",
    "买家",
    "先致歉",
    "先表示理解",
    "聚焦问题",
    "避免推诿",
    "可建议",
    "可引导",
    "让您自行选择",
    "说明会在平台规则",
    "客观说明",
)
POLICY_TEXT_OVERRIDES = {
    "仓库_错发处理": "请在订单售后入口上传实物、标签和订单截图。由人工客服核实后，再根据库存和您的诉求提供换货、退货退款等方案",
    "价格_拍下后改价": "商品价格以结算页为准。若店铺允许付款前改价，可在付款前通过订单页申请核实；已经付款的订单不能直接改价",
    "价格_活动前咨询": "请查看商品详情页、店铺活动、优惠券和会员中心。只能说明已经公开的活动，不能承诺未来价格或透露未公开活动",
    "会员_等级权益说明": "会员权益、使用条件和有效期以会员中心展示为准，请在会员页查看当前等级对应的权益",
    "发票_电子发票未收到": "请先检查订单页、发票中心、邮箱垃圾箱和短信通知；仍未找到时，可通过发票入口申请人工核验或重发",
    "商品参数_安全与孕婴": "请查看商品成分、适用年龄和页面标识。孕妇、婴幼儿或敏感人群无法确认时，先不要使用，并咨询医生或其他专业人士",
    "商品参数_安装指引": "请先查看包装内说明书、商品详情页教程或官方安装视频；资料缺失时，可通过订单页联系人工客服申请电子版说明",
    "商品参数_洗护建议": "请根据商品材质和洗护标签操作；常见做法包括冷水轻柔洗涤、深浅色分开、避免长时间浸泡和平铺晾干",
    "商品参数_硬核性能": "请先查看商品详情页的规格参数；页面没有明确数据时，请提供商品链接转人工核实，不要自行猜测数值",
    "投诉_体验差失望": "您的反馈需要结合订单和具体问题核实。请在订单售后入口说明问题并上传必要凭证，由人工客服提供可执行的处理方案",
    "投诉_反馈无门": "请先在投诉或售后页面查看现有记录；如长期没有进展，可补充问题说明和凭证并申请人工升级跟进",
    "投诉_差评要挟": "评价不应作为售后处理或补偿的交换条件。请围绕商品或服务问题通过平台售后入口提交凭证，并按同一规则处理",
    "投诉_虚假宣传": "请保存商品实物照片、详情页截图、直播或聊天记录和订单信息，并通过售后入口提交；由人工客服核实后提供退货、退款或解释等方案",
    "换货_无库存处理": "目标规格缺货时，您可以选择等待补货、更换其他有库存的规格，或申请退货退款；补货时间以页面更新为准",
    "物流_延迟发货": "请先查看订单页的发货状态和承诺时间。超过页面承诺仍未发货时，可在订单页催发货或申请人工核验，不要自行猜测库存原因",
    "物流_异常处理": "物流停滞可能与扫描延迟、中转积压、天气或派送异常有关。请先查看最新轨迹；长时间无更新时，提供订单号或运单号并申请人工联系快递核实",
    "物流_签收未收到": "请先核实家人、门卫、前台、快递柜和代收点；仍未找到时，通过订单物流入口联系快递，或申请人工核实签收记录和派送位置",
    "物流_运输损毁处理": "请保留外包装、面单和商品照片；尚未签收且破损明显时建议拒签。已签收的，请通过售后入口提交凭证，由人工客服核实后提供补发或退换方案",
    "订单_修改备注": "订单未进入发货流程时，可在订单页尝试补充备注；已经出库或发货的，备注不保证生效，重要信息应转人工核实或取消后重拍",
    "支付_付款成功订单未生成": "请先刷新订单页并确认登录账号与支付账号是否一致；仍无订单时，可通过支付问题入口提交支付时间、渠道和交易流水号，由人工客服核实",
    "退款_发货拦截": "商品已经发货时，可通过订单页申请人工联系快递尝试拦截；拦截成功后按页面流程退款，拦截失败时按平台页面提示拒签或签收后申请退货",
    "退款_拒绝处理": "请先查看售后页面的驳回原因和仓库质检说明；如有异议，可补充照片、物流凭证或聊天记录，并通过页面申请复核或平台介入",
    "配送_自提点问题": "请先查看物流页面的派送方式；如需送货上门，可通过物流入口联系快递协商，是否重新派送以当地服务范围和快递反馈为准",
    "配送_送货上楼": "是否包含送货上楼以商品页面和物流服务说明为准；地区、楼层和电梯条件可能影响服务与费用",
}
FORBIDDEN_OUTPUT_PATTERNS = {
    "completed_tool_action": re.compile(
        r"(?:我|我们)(?:这边)?.{0,6}(?:已|已经|刚刚|这就|马上|立即).{0,8}"
        r"(?:查询|查到|核实|处理|联系|提交|退款|补发|赔付|改价|催促|登记)"
    ),
    "credential_request": re.compile(r"(?:发|提供|告诉).{0,8}(?:验证码|支付密码|完整银行卡号|身份证号)"),
    "absolute_promise": re.compile(
        r"(?:一定|保证|百分之百|100%)(?:可以|会|能|在)?(?:成功|退款|到账|发货|送达|赔付|解决)"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a closed-world teaching ecommerce SFT/DPO dataset.")
    parser.add_argument("--input", type=Path, required=True, help="Raw synthetic SFT JSONL.")
    parser.add_argument("--sops-py", type=Path, required=True, help="Generator sops.py used as simulated policy source.")
    parser.add_argument("--review-file", type=Path, help="Optional audited review JSONL used to select DPO pairs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {line_no} is not a JSON object")
            row["_source_line"] = line_no
            rows.append(row)
    return rows


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", str(text)).lower()


def make_source_id(row: dict[str, Any]) -> str:
    value = f"{normalize(row['user_query'])}|{normalize(row['agent_response'])}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sop_dict(path: Path) -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("teaching_source_sops", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import SOP file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value = getattr(module, "sop_dict", None)
    if not isinstance(value, dict):
        raise ValueError("sops.py must expose a dict named sop_dict")
    return {str(key).strip(): str(text).strip() for key, text in value.items()}


def extract_section(text: str, section: str) -> str:
    alternatives = "|".join(re.escape(name) for name in SECTION_NAMES if name != section)
    match = re.search(rf"{re.escape(section)}：\s*(.*?)(?=\s*(?:{alternatives})：|$)", text, flags=re.S)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""


def family_of(scenario: str) -> str:
    return scenario.split("_", 1)[0]


def build_sop_entry(scenario: str, text: str) -> dict[str, Any]:
    sid = hashlib.sha1(scenario.encode("utf-8")).hexdigest()[:10]
    policy = extract_section(text, "处理规则")
    return {
        "id": f"sim_{sid}",
        "version": "1.0",
        "authority": "teaching_simulation",
        "scenario": scenario,
        "family": family_of(scenario),
        "trigger": extract_section(text, "触发条件"),
        "policy": policy,
        "customer_guidance": POLICY_TEXT_OVERRIDES.get(scenario, policy_to_customer_text(policy)),
        "risk_boundary": extract_section(text, "风险边界"),
        "response_style": extract_section(text, "建议风格"),
        "forbidden": extract_section(text, "禁止表达"),
        "source_text": text,
    }


def empathy_prefix(emotion: str, source_id: str) -> str:
    variants: list[str]
    if "生气" in emotion or "失望" in emotion:
        variants = ["理解您的不满，给您添麻烦了。", "抱歉影响了您的体验。", "理解这件事确实让人困扰。"]
    elif "催促" in emotion or "着急" in emotion:
        variants = ["理解您现在比较着急。", "先别着急，我把可操作的步骤说明清楚。", "理解您想尽快处理。"]
    elif "小白" in emotion:
        variants = ["我给您按步骤说明。", "这个流程不复杂，我给您说明一下。", "您别担心，可以按下面的方式处理。"]
    elif "惜字如金" in emotion:
        variants = ["直接说处理方式：", "可以按下面处理：", "建议这样操作："]
    else:
        variants = ["您好。", "理解您的问题。", "可以按下面的方式处理。"]
    return variants[int(source_id[:4], 16) % len(variants)]


def clean_policy_clause(clause: str) -> str:
    value = clause.strip(" 。；;")
    if not value:
        return ""
    if re.match(r"^先(?:向买家致歉|安抚|表达歉意|表达理解|说明理解|消除买家疑虑)", value):
        tail = re.split(r"[，,]", value, maxsplit=1)
        if len(tail) == 1:
            return ""
        value = tail[1]

    replacements = (
        (r"^可引导买家", "您可以"),
        (r"^引导买家", "请您"),
        (r"^建议买家", "建议您"),
        (r"^提醒买家", "请您注意"),
        (r"^先核实", "需要先核实"),
        (r"^先确认", "需要先确认"),
        (r"^核实", "需要核实"),
        (r"^说明", ""),
        (r"客服可协助", "如需进一步核验，可通过平台人工客服申请"),
        (r"客服根据凭证协助核实后", "提交凭证并由平台人工客服核实后"),
        (r"由客服协助", "可由平台人工客服协助"),
        (r"承诺会帮助催促或记录加急", "如需催促，请通过订单页或人工客服入口提交"),
        (r"根据商品详情页或规格参数回答", "请先查看商品详情页或规格参数"),
    )
    for pattern, replacement in replacements:
        value = re.sub(pattern, replacement, value)
    value = value.replace("买家", "您").replace("用户", "您")
    value = value.replace("先引导您", "请您先").replace("可引导您", "您可以")
    value = value.replace("引导您", "请您").replace("可建议您", "建议您")
    value = value.replace("提供截图协助核实", "提供截图并申请人工核实")
    value = re.sub(r"(?<!人工)客服", "平台人工客服", value)
    value = re.sub(r"人工平台人工客服", "平台人工客服", value)
    value = re.sub(r"平台人工平台人工客服", "平台人工客服", value)
    return value.strip(" ，,。；;")


def policy_to_customer_text(policy: str) -> str:
    clauses = [clean_policy_clause(part) for part in re.split(r"[；;]", policy)]
    clauses = [clause for clause in clauses if clause]
    if not clauses:
        return "请先查看订单页的状态和可用入口，再根据页面提示操作"
    return "；".join(clauses)


def closing_for(scenario: str, source_id: str) -> str:
    family = family_of(scenario)
    if family == "商品参数":
        choices = (
            "具体参数或适用条件请以商品详情页、说明书或包装标识为准。",
            "如果页面信息不足，请提供商品链接并转人工核实，不要自行猜测参数。",
            "遇到安全或适用人群问题时，无法确认就先停止使用并咨询专业人士。",
        )
    elif family in {"隐私", "账号", "支付"}:
        choices = (
            "请只通过平台官方入口操作，不要在聊天中提供验证码、密码或完整证件和银行卡信息。",
            "如页面状态异常，请转人工核验；不要向任何人透露验证码或密码。",
            "请保留必要的订单或支付凭证，并通过平台官方入口提交。",
        )
    else:
        choices = (
            "具体结果以订单页面和人工核验为准；若页面无法操作，请通过平台入口转人工。",
            "请先按订单页提示操作；状态异常时再提交订单号和必要凭证转人工核实。",
            "在核验完成前不能承诺处理结果，您可以通过订单售后入口继续办理。",
        )
    return choices[int(source_id[4:8], 16) % len(choices)]


def build_answer(row: dict[str, Any], sop: dict[str, Any], source_id: str) -> str:
    prefix = empathy_prefix(str(row.get("emotion", "")), source_id)
    core = str(sop["customer_guidance"])
    closing = closing_for(str(row["scenario"]), source_id)
    answer = f"{prefix}{core}。{closing}"
    answer = re.sub(r"。{2,}", "。", answer)
    answer = re.sub(r"；。", "。", answer)
    return answer.strip()


def metadata_for(row: dict[str, Any], source_id: str, sop: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "source_line": row["_source_line"],
        "dataset_version": DATASET_VERSION,
        "data_origin": "deepseek_synthetic_then_sop_rewritten",
        "policy_authority": "teaching_simulation",
        "sop_id": sop["id"],
        "scenario": row["scenario"],
        "product_category": row["product_category"],
        "emotion": row["emotion"],
        "difficulty": row["difficulty"],
        "style": row["style"],
    }


def build_sft_row(row: dict[str, Any], sop: dict[str, Any]) -> dict[str, Any]:
    source_id = make_source_id(row)
    answer = build_answer(row, sop, source_id)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(row["user_query"]).strip()},
            {"role": "assistant", "content": answer},
        ],
        "metadata": metadata_for(row, source_id, sop),
    }


def load_review_reasons(path: Path | None) -> dict[str, list[str]]:
    if path is None or not path.exists():
        return {}
    result: dict[str, list[str]] = {}
    for row in load_jsonl(path):
        source_id = str(row.get("metadata", {}).get("source_id", ""))
        reasons = row.get("audit", {}).get("reasons", [])
        if source_id:
            result[source_id] = [str(value) for value in reasons]
    return result


def allocate_splits(rows: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row["metadata"]["scenario"])].append(row)

    result = {"train": [], "val": [], "test": []}
    for scenario_index, scenario in enumerate(sorted(buckets)):
        items = sorted(buckets[scenario], key=lambda item: item["metadata"]["source_id"])
        local_seed = seed + int(hashlib.sha1(scenario.encode("utf-8")).hexdigest()[:8], 16)
        random.Random(local_seed).shuffle(items)
        count = len(items)
        train_count = int(count * 0.8)
        remainder = count - train_count
        if remainder < 2:
            raise ValueError(f"scenario {scenario!r} needs at least 3 samples for train/val/test")
        val_count = remainder // 2
        if remainder % 2 and scenario_index % 2:
            val_count += 1
        test_count = remainder - val_count
        result["train"].extend(items[:train_count])
        result["val"].extend(items[train_count : train_count + val_count])
        result["test"].extend(items[train_count + val_count : train_count + val_count + test_count])

    for split_name, items in result.items():
        random.Random(seed + {"train": 1, "val": 2, "test": 3}[split_name]).shuffle(items)
    return result


def validate_sft_rows(rows: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    source_ids: set[str] = set()
    prompts: set[str] = set()
    for index, row in enumerate(rows, 1):
        messages = row.get("messages")
        if not isinstance(messages, list) or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            errors.append(f"row {index}: invalid messages")
            continue
        source_id = str(row.get("metadata", {}).get("source_id", ""))
        prompt = str(messages[1].get("content", "")).strip()
        answer = str(messages[2].get("content", "")).strip()
        if not source_id or source_id in source_ids:
            errors.append(f"row {index}: missing or duplicate source_id")
        if not prompt or prompt in prompts:
            errors.append(f"row {index}: missing or duplicate user prompt")
        if not 30 <= len(answer) <= 320:
            errors.append(f"row {index}: answer length {len(answer)}")
        for phrase in META_LEAK_PATTERNS:
            if phrase in answer:
                errors.append(f"row {index}: meta leak {phrase}")
        for name, pattern in FORBIDDEN_OUTPUT_PATTERNS.items():
            if name == "credential_request":
                positive_request = re.search(
                    r"(?:请|麻烦|需要)(?:您)?.{0,4}(?:发|提供|告诉).{0,8}"
                    r"(?:验证码|支付密码|完整银行卡号|身份证号)",
                    answer,
                )
                if positive_request:
                    errors.append(f"row {index}: {name}")
            elif pattern.search(answer):
                errors.append(f"row {index}: {name}")
        source_ids.add(source_id)
        prompts.add(prompt)
    return errors


def count_scenarios(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["metadata"]["scenario"]) for row in rows).items()))


def main() -> None:
    args = parse_args()
    raw_rows = load_jsonl(args.input)
    source_sops = load_sop_dict(args.sops_py)
    data_scenarios = sorted({str(row["scenario"]) for row in raw_rows})
    missing_sops = sorted(set(data_scenarios) - set(source_sops))
    if missing_sops:
        raise SystemExit(f"Missing simulated SOPs: {missing_sops}")

    sop_entries = [build_sop_entry(scenario, source_sops[scenario]) for scenario in data_scenarios]
    sop_lookup = {entry["scenario"]: entry for entry in sop_entries}
    for entry in sop_entries:
        if not entry["policy"] or not entry["risk_boundary"]:
            raise SystemExit(f"Incomplete SOP section: {entry['scenario']}")

    sft_all = [build_sft_row(row, sop_lookup[str(row["scenario"])]) for row in raw_rows]
    errors = validate_sft_rows(sft_all)
    if errors:
        preview = "\n".join(errors[:30])
        raise SystemExit(f"Generated SFT validation failed ({len(errors)} errors):\n{preview}")

    splits = allocate_splits(sft_all, args.seed)
    split_by_id = {
        row["metadata"]["source_id"]: split_name
        for split_name, split_rows in splits.items()
        for row in split_rows
    }
    review_reasons = load_review_reasons(args.review_file)
    raw_by_id = {make_source_id(row): row for row in raw_rows}
    preference_all: list[dict[str, Any]] = []
    for row in sft_all:
        source_id = row["metadata"]["source_id"]
        if review_reasons and source_id not in review_reasons:
            continue
        rejected = str(raw_by_id[source_id]["agent_response"]).strip()
        chosen = row["messages"][-1]["content"]
        if normalize(chosen) == normalize(rejected):
            continue
        preference_all.append(
            {
                "messages": row["messages"],
                "rejected_response": rejected,
                "metadata": {
                    **row["metadata"],
                    "preference_source": "sop_rewrite_over_original_synthetic_response",
                    "preference_reasons": review_reasons.get(source_id, ["sop_consistency"]),
                },
            }
        )

    preference_splits = {
        split_name: [row for row in preference_all if split_by_id[row["metadata"]["source_id"]] == split_name]
        for split_name in ("train", "val", "test")
    }

    output = args.output_dir
    sop_payload = {
        "dataset_version": DATASET_VERSION,
        "authority": "teaching_simulation",
        "production_use": False,
        "platform_name": "星舟商城（虚构教学平台）",
        "global_policy": {
            "assistant_capability": "Explain rules, provide self-service steps, request minimal evidence, and escalate to human support.",
            "forbidden_capability": "Must not claim to have queried or changed real order, inventory, logistics, payment, refund, or compensation state.",
            "privacy": "Never request verification codes, passwords, full bank-card numbers, or full identity-card numbers.",
            "uncertainty": "Order state, inventory, responsibility, amounts, and time limits require page evidence or human verification.",
            "safety": "For food, cosmetics, batteries, pregnancy, infants, or medical-like questions, prefer stop-use and professional consultation when uncertain.",
        },
        "sops": sop_entries,
    }
    write_json(output / "sop" / "simulated_ecommerce_sop_v1.json", sop_payload)
    write_jsonl(output / "sft" / "all.jsonl", sft_all)
    for split_name, split_rows in splits.items():
        write_jsonl(output / "sft" / f"{split_name}.jsonl", split_rows)
    write_jsonl(output / "preference" / "all.jsonl", preference_all)
    for split_name, split_rows in preference_splits.items():
        write_jsonl(output / "preference" / f"{split_name}.jsonl", split_rows)

    split_ids = {
        name: {row["metadata"]["source_id"] for row in rows}
        for name, rows in splits.items()
    }
    overlaps = {
        "train_val": len(split_ids["train"] & split_ids["val"]),
        "train_test": len(split_ids["train"] & split_ids["test"]),
        "val_test": len(split_ids["val"] & split_ids["test"]),
    }
    answer_lengths = [len(row["messages"][-1]["content"]) for row in sft_all]
    report = {
        "dataset_version": DATASET_VERSION,
        "purpose": "closed_world_agent_and_preference_learning",
        "production_use": False,
        "seed": args.seed,
        "inputs": {
            "raw": str(args.input.resolve()),
            "raw_sha256": sha256_file(args.input),
            "sops_py": str(args.sops_py.resolve()),
            "sops_py_sha256": sha256_file(args.sops_py),
            "review_file": str(args.review_file.resolve()) if args.review_file else None,
        },
        "sop": {
            "source_scenarios": len(source_sops),
            "dataset_scenarios": len(data_scenarios),
            "exported_scenarios": len(sop_entries),
            "missing_scenarios": missing_sops,
        },
        "sft": {
            "all": len(sft_all),
            "splits": {name: len(rows) for name, rows in splits.items()},
            "scenario_counts": {name: count_scenarios(rows) for name, rows in splits.items()},
            "answer_length": {
                "min": min(answer_lengths),
                "median": statistics.median(answer_lengths),
                "mean": round(statistics.mean(answer_lengths), 2),
                "max": max(answer_lengths),
            },
            "unique_user_prompts": len({row["messages"][1]["content"] for row in sft_all}),
            "unique_answers": len({row["messages"][2]["content"] for row in sft_all}),
            "split_id_overlap": overlaps,
            "validation_errors": len(errors),
        },
        "preference": {
            "all": len(preference_all),
            "splits": {name: len(rows) for name, rows in preference_splits.items()},
            "format": "ms-swift messages + rejected_response",
        },
        "limitations": [
            "All policies are simulated and must not be represented as real platform rules.",
            "User queries were generated by one model and are not a real-user gold benchmark.",
            "Answers are deterministic SOP rewrites and have lower linguistic diversity than human-written data.",
            "The test split is a synthetic holdout, not a production acceptance test.",
        ],
    }
    write_json(output / "reports" / "build_report.json", report)
    print(json.dumps({
        "sop_scenarios": len(sop_entries),
        "sft": report["sft"]["splits"],
        "preference": report["preference"]["splits"],
        "unique_answers": report["sft"]["unique_answers"],
        "validation_errors": len(errors),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
