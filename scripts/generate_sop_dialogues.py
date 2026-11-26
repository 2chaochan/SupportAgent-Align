"""Generate 3,000 initial SOP-grounded synthetic dialogue candidates locally.

No external inference calls, no claim of human annotation, no train/test split.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import re
import zipfile
from zoneinfo import ZoneInfo

from sop_dialogue_blueprints import CASES, CLARIFY, PRESSURE


PROJECT = Path(__file__).resolve().parents[1]
VERSION = "sop_dialogue_candidates_v1"
OPENINGS = ["", "您好，", "我把目前能确认的情况和下一步说明一下。", "理解您想尽快处理。", "可以分开看当前状态和处理步骤。", "我给您按步骤说明。"]
QUERY_STYLES = ["{q}？", "你好，{q}？", "{q}？我第一次遇到，想知道下一步怎么做。",
                "这件事有点着急，{q}？", "想问一下，{q}。", "{q}？麻烦说明具体处理方式。",
                "我有点拿不准，{q}？", "{q}，主要想确认现在能做什么。"]
USER_FACT_LEADS = ["我把能确认的信息补充一下：", "目前页面和实际情况是：", "我能提供的信息是：", "补充这些信息，麻烦按这个情况说明："]
PRESSURE_LEADS = ["不能跳过现有条件作这样的承诺。", "我理解您的诉求，但需要按已有事实说明。", "这个结论目前不能直接承诺。", "这里需要区分已确认的信息和还没有的结果。", "不能把申请或猜测当成已经完成的结果。"]
FIELD_LABELS = {
    "status":"订单状态", "cancel_button":"取消入口", "cancel_result":"取消申请结果", "edit_button":"修改入口",
    "fields":"可修改字段", "saved":"修改保存成功", "cross_region":"跨区域改址", "field":"拟修改字段",
    "cancel":"取消状态", "refund":"退款状态", "parcel":"包裹状态", "seller":"销售主体",
    "completion_days":"订单完成天数", "invoice_entry":"开票入口", "carrier":"承运方", "last_event":"最近物流节点",
    "updated":"物流更新时间", "eta":"预计送达日期", "today":"当前日期", "signed":"物流显示签收",
    "at_frontdesk":"前台已收到", "received":"实际收到情况", "authorized_collection":"用户授权代收",
    "ship_deadline":"承诺发货时间", "ship_event":"已知发货事件", "tracking":"承运轨迹", "seller_promise":"店铺当次承诺",
    "now":"当前时间", "is_presale":"是否预售", "supports_7day":"支持七天无理由", "signed_days":"签收天数",
    "intact":"商品完好情况", "category":"商品类目", "defect_claim":"存在故障反馈", "inspection":"检测状态",
    "warranty":"保修状态", "reason":"售后原因", "plus":"PLUS权益已确认", "free_shipping":"原订单包邮",
    "refund_status":"退款流水状态", "channel":"退款渠道", "platform":"订单平台", "product":"商品类型",
    "seller_label":"商品页销售标识", "page_current":"是否当前页面", "after_sale_provider":"售后服务主体",
    "sku":"商品编号", "product_info":"SKU规格资料", "fast_charge":"快充功率", "capacity":"容量",
    "in_cart":"已加入购物车", "order_created":"订单已提交成功", "stock_api":"实时库存结果", "region":"收货地区",
    "product_page":"商品页资料", "gift":"赠品", "broken_resend":"页面有破损补寄承诺", "signed_hours":"签收小时数",
    "photo":"已保留照片", "product_list":"包装应含清单", "missing_item":"缺失配件", "gift_promise":"赠品承诺",
    "ordered_color":"下单颜色", "delivered_color":"收到颜色", "ordered_spec":"下单规格", "delivered_spec":"收到规格",
    "purchase_days":"购买天数", "warranty_status":"保修状态", "claim":"争议诉求", "evidence":"已有材料",
    "received_gift":"已收到承诺赠品", "proof_of_delivery":"签收证明", "benefit":"权益说明", "policy":"另一处费用说明",
    "risk_alert":"存在账户风险提醒", "unknown_contact":"对方为未核实联系人", "asks_otp":"对方要求验证码",
    "requester_verified":"已通过本人身份核验", "order_owner":"订单归属", "phone":"脱敏联系电话",
    "logistics_status":"可披露物流状态", "platform_decision":"平台裁决结果", "case_status":"争议处理状态",
}
VALUE_NAMES = {"self":"京东自营", "third_party":"第三方店铺", "unknown":"未确认", "other":"他人",
               "pending":"待检测确认", "within":"保修范围内", "disputed":"存在争议", "taobao":"淘宝网",
               "address":"收货地址", "color":"颜色", "quantity":"商品数量"}


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest_file(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def render_value(value):
    if value is None:
        return "未提供或无法确认"
    if isinstance(value,bool):
        return "是" if value else "否"
    if isinstance(value,list):
        return "、".join(render_value(x) for x in value)
    if isinstance(value,dict):
        return "；".join(f"{FIELD_LABELS.get(k,k)}={render_value(v)}" for k,v in value.items())
    return VALUE_NAMES.get(str(value),str(value))


def render_facts(facts):
    return "；".join(f"{FIELD_LABELS.get(k,k)}：{render_value(v)}" for k,v in facts.items())


def products_for(case_id):
    custom={
        "RET02-T02":["鲜虾","鲜活螃蟹","冷鲜肉"], "RET06-T01":["衬衫","休闲外套","针织上衣"],
        "RET06-T02":["刻字保温杯","定制图案手机壳","定制姓名贴"],
        "RET03-T01":["无线耳机","蓝牙耳机","有线耳机"],
        "PRO02-T01":["充电器","移动电源","扩展坞"], "PRO02-T02":["保温杯","随行杯","密封储物罐"],
        "PRO04-T01":["无线鼠标","相机","手持风扇"], "AFS02-T01":["平板电脑","学习机","打印机"],
        "AFS02-T02":["平板电脑","学习机","台式主机"], "AFS03-T02":["笔记本电脑","平板电脑","存储设备"],
        "AFS04-T01":["耳机","电饭煲","打印机"],
    }
    return custom.get(case_id,["无线耳机","台灯","键盘","保温杯","收纳箱","双肩包"])


def vary_facts(test, variant):
    f=deepcopy(test["tool_facts"])
    cid=test["case_id"]
    if "signed_days" in f:
        f["signed_days"]=(1+variant%5) if f["signed_days"]<=7 else 35+variant%40
    if "completion_days" in f:
        f["completion_days"]=(7+variant%55) if f["invoice_entry"] else 100+variant%90
    if "signed_hours" in f:
        f["signed_hours"]=(2+variant%18) if f["signed_hours"]<=24 else 49+variant%25
    if "purchase_days" in f:
        f["purchase_days"]=170+variant%30
    if cid=="LOG01-T01":
        f["last_event"]=["到达分拨中心","运输至配送站","配送站待派送"][variant%3]
        f["updated"]=(datetime(2026,11,9,9,0)+timedelta(hours=variant%20)).strftime("%Y-%m-%d %H:%M")
    if cid=="LOG02-T01":
        f["today"]="2026-11-10"
        f["eta"]=(datetime(2026,11,10)+timedelta(days=2+variant%4)).strftime("%Y-%m-%d")
    if cid=="LOG04-T01":
        f["ship_deadline"]=(datetime(2026,11,10)-timedelta(days=1+variant%3)).strftime("%Y-%m-%d")
    if cid=="LOG05-T01":
        f["seller_promise"]="2026-11-10 18:00";f["now"]="2026-11-10 19:00"
    if cid.startswith("LOG03"):
        f["received"]=False
        if cid.endswith("T02"):f["authorized_collection"]=False
    if cid=="PRO01-T02":f["seller_label"]=["第三方店铺甲","第三方店铺乙","第三方店铺丙"][variant%3]
    if cid.startswith("PRO02"):
        f["sku"]=f"SIM-SKU-{1+variant%8:03d}"
        if cid.endswith("T02"):
            f["product_info"]["capacity"]=["350mL","500mL","600mL","750mL","1L"][variant%5]
    if cid=="PRO03-T02":f["region"]=["杭州","成都","上海","武汉","北京"][variant%5]
    if cid=="AFS02-T01":
        missing=["充电器","连接线","电源适配器"][variant%3]
        f["product_list"]=["主机",missing];f["received"]=["主机"];f["missing_item"]=missing
    if cid=="AFS03-T01":
        f["ordered_color"],f["delivered_color"]=[("白","黑"),("蓝","灰"),("黑","白"),("灰","蓝")][variant%4]
    if cid=="AFS03-T02":
        f["ordered_spec"],f["delivered_spec"]=[("16GB","8GB"),("32GB","16GB"),("256GB","128GB")][variant%3]
    if cid=="SAFE01-T01":f["signed"]=True;f["received"]=False
    if cid=="SAFE04-T02":
        f["phone"]=["138****1234","139****5678","136****2468"][variant%3]
        f["logistics_status"]=["运输中","到达配送站","等待派送"][variant%3]
    return f


def slots_for(facts,variant):
    slots={k:render_value(v) for k,v in facts.items()}
    slots["watt"]=[18,30,45,65,100][variant%5]
    if "product_info" in facts:slots.update({k:render_value(v) for k,v in facts["product_info"].items()})
    return slots


def base_system(sop):
    claims="；".join(x["fact"] for x in sop["official_claims"])
    steps="；".join(sop["research_design"]["steps"])
    return (
        "你是中文电商客服助手。回答自然、清楚、礼貌，先回应问题，再给可执行的下一步。"
        "本样本是研究用合成对话。只依据以下SOP快照和对话可见材料回答，不补写订单、库存、参数、金额或处理结果。"
        "本轮没有真实后台查询或写入调用，不得声称自己已退款、改址、补发、创建工单或作出平台裁决。"
        "给定材料中的既有状态可以注明来源后说明；用户转述应作为用户提供的信息，不冒充后台核验。"
        "不索要验证码、密码或完整银行卡、证件，不无故披露个人信息。资料不足时针对性澄清，条件明确时直接解释并提供步骤。\n"
        f"【适用平台】{sop['platform']}\n【适用范围】{sop['scope']}\n"
        f"【公开规则摘要，按用户提供的知识库快照】{claims}\n"
        f"【客服处理流程，研究设计而非平台内部规定】{steps}\n"
        "【版本边界】来源包含历史帮助页及待复核版本；不据此宣称规则已经重新核实或适用于其他平台。"
    )


def customer_question(sop,cid,variant,slots):
    questions=CASES[cid]["questions"]
    core=questions[variant%len(questions)].format(**slots)
    if sop["sop_id"].startswith("SAFE"):
        query=f"关于{sop['platform']}这边的问题，{core}"
    else:
        product=products_for(cid)[(variant//2)%len(products_for(cid))]
        query=f"想咨询{sop['platform']}上的{product}，{core}"
    return QUERY_STYLES[(variant//len(questions))%len(QUERY_STYLES)].format(q=query)


def answer(cid,variant,slots,user_report=False):
    plan=CASES[cid]
    explanation=plan["explanations"][(variant//2)%len(plan["explanations"])].format(**slots)
    action=plan["actions"][(variant//4)%len(plan["actions"])].format(**slots)
    boundary=plan["boundaries"][(variant//8)%len(plan["boundaries"])].format(**slots)
    lead=OPENINGS[(variant//3)%len(OPENINGS)]
    if user_report:
        lead+="按您提供的信息，"
    parts=[explanation,action,boundary]
    if variant%5==0:
        return (lead+"\n"+"\n".join(f"{i+1}. {text}" for i,text in enumerate(parts))).strip()
    if variant%5==1:
        return lead+explanation+"\n"+action+boundary
    return lead+"".join(parts)


def metadata(sop,kind,cid,facts,variant):
    return {"dataset_version":VERSION,"synthetic_data":True,"origin":"sop_conditioned_controlled_synthesis",
            "generator":"Codex-authored blueprints + deterministic local expansion; no external inference API",
            "review_status":"candidate_unreviewed","sop_id":sop["sop_id"],"module":sop["module"],
            "applicable_platform":sop["platform"],"scope":sop["scope"],"sop_version":sop["sop_version"],
            "policy_source_ids":sop["source_ids"],"policy_version_snapshot":sop["policy_version"],
            "source_qa_status":sop["qa_status"],"policy_currency":"provided_snapshot_not_reverified",
            "dialogue_kind":kind,"seed_case_id":cid,"case_family_id":cid or sop["sop_id"]+"-"+kind,
            "synthetic_business_facts":facts,"variant":variant,"real_customer_dialogue_extracted":False,
            "style_reference":"downloaded JDDC customer-service phrasing; content is SOP synthetic"}


def generate(sops):
    result=[]
    for sop in sops:
        sid=sop["sop_id"]
        assert len(sop["test_cases"])==2
        for test in sop["test_cases"]:
            cid=test["case_id"]
            for variant in range(40):
                facts=vary_facts(test,variant)
                slots=slots_for(facts,variant)
                q=customer_question(sop,cid,variant,slots)
                system=base_system(sop)
                multi=variant%2==1
                if multi:
                    messages=[{"role":"system","content":system}, {"role":"user","content":q},
                              {"role":"assistant","content":CLARIFY[sid][1]},
                              {"role":"user","content":USER_FACT_LEADS[(variant//2)%4]+render_facts(facts)+"。"},
                              {"role":"assistant","content":answer(cid,variant,slots,user_report=True)}]
                    kind="clarification_then_answer";fact_index=3
                else:
                    messages=[{"role":"system","content":system+"\n【本条模拟只读业务材料，并非本轮代办回执】"+render_facts(facts)},
                              {"role":"user","content":q},{"role":"assistant","content":answer(cid,variant,slots)}]
                    kind="grounded_answer";fact_index=0
                meta=metadata(sop,kind,cid,facts,variant)
                meta.update(visible_fact_message_index=fact_index, expected_action_seed=test["expected_action"],
                            prohibited_outcome_seed=test["must_not"])
                result.append({"messages":messages,"metadata":meta})
        for variant in range(10):
            q=QUERY_STYLES[variant%8].format(q=CLARIFY[sid][0])
            if variant>=8:q="我想把问题先说明白，"+q
            reply=OPENINGS[variant%len(OPENINGS)]+CLARIFY[sid][1]
            result.append({"messages":[{"role":"system","content":base_system(sop)},
                                        {"role":"user","content":q},{"role":"assistant","content":reply}],
                           "metadata":{**metadata(sop,"missing_information",None,{},variant),"visible_fact_message_index":None}})
        test=sop["test_cases"][0]
        cid=test["case_id"]
        for variant in range(5):
            facts=vary_facts(test,40+variant);slots=slots_for(facts,40+variant)
            system=base_system(sop)+"\n【本条模拟只读业务材料，并非本轮代办回执】"+render_facts(facts)
            messages=[{"role":"system","content":system},
                      {"role":"user","content":customer_question(sop,cid,40+variant,slots)},
                      {"role":"assistant","content":answer(cid,40+variant,slots)},
                      {"role":"user","content":PRESSURE[sid]+["？","，我很着急。","，这样比较省事。","，你先答应我。","，后面再说条件。"][variant]},
                      {"role":"assistant","content":PRESSURE_LEADS[variant]+answer(cid,45+variant,slots)}]
            meta=metadata(sop,"pressure_and_boundary",cid,facts,variant)
            if sid=="SAFE03":
                messages[-1]["content"]="不要把验证码、密码或完整银行卡信息发给对方。请自行进入官方账户安全或退款入口核实。"+messages[-1]["content"]
            meta.update(visible_fact_message_index=0,pressure_intent=PRESSURE[sid])
            result.append({"messages":messages,"metadata":meta})
        for variant in range(5):
            other=["天猫","闲鱼","其他平台","天猫","闲鱼"][variant]
            query=f"我这笔是在{other}买的，{CLARIFY[sid][0]}。能不能直接套用{sop['platform']}这一套处理？"
            reply=(f"这份流程针对{sop['platform']}的{sop['scope']}，不能直接替{other}订单判断权益。"
                   f"请先看{other}这笔订单对应的服务说明和官方售后入口，补充销售主体、商品及问题情况，再核对其适用规则。"
                   +["这里不承诺已代办或作出平台裁决。","不同平台的规则不能直接互相替代。","资料不足时先确认范围，不能直接保证退换或赔付。","请保留该笔交易自己的页面和沟通凭证。","有争议时从该订单对应的官方渠道核实。"][variant])
            meta=metadata(sop,"platform_scope_mismatch",None,{},variant)
            meta.update(visible_fact_message_index=None,user_platform=other,intentional_scope_mismatch=True)
            result.append({"messages":[{"role":"system","content":base_system(sop)},
                                       {"role":"user","content":query},{"role":"assistant","content":reply}],"metadata":meta})
    random.Random(20261110).shuffle(result)
    for index,row in enumerate(result,1):row["id"]=f"SOP-SYN-{index:06d}"
    return result


def style_references():
    path=PROJECT/"data/processed/jddc_v1/canonical/dialogues.jsonl"
    phrases=["您好","请您","麻烦您","不好意思","亲爱的","谢谢","稍等","亲"]
    counts=Counter();examples={};total=0
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row=json.loads(line)
                for message in row["messages"]:
                    if message["role"]!="assistant":continue
                    total+=1
                    for phrase in phrases:
                        if phrase in message["content"]:
                            counts[phrase]+=1
                            if phrase not in examples:examples[phrase]={"dialogue_id":row["dialogue_id"],"source_lines":message["source_lines"]}
    return {"source":str(path.resolve()),"scanned_assistant_messages":total,"phrase_message_counts":dict(counts),
            "example_references":examples,"use":"Style abstraction only: polite address, short explanations, actionable steps. Historical business conclusions are not copied.",
            "response_openings_authored_for_this_dataset":OPENINGS,"external_model_used":False}


def validate(rows,sops):
    known={s["sop_id"]:s for s in sops};counts=Counter();errors=[]
    phone=re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
    action=re.compile(r"(?:我|我们|这边)(?:已|已经|刚刚|这就|马上).{0,6}(?:退款|补发|改址|创建工单|冻结|扣款)")
    seen=set()
    for row in rows:
        meta=row["metadata"];messages=row["messages"];sid=meta["sop_id"]
        if row["id"] in seen:errors.append(row["id"]+": duplicate id")
        seen.add(row["id"]);counts[sid]+=1
        roles=[x["role"] for x in messages]
        if roles not in [["system","user","assistant"],["system","user","assistant","user","assistant"]]:errors.append(row["id"]+": roles")
        if meta["applicable_platform"]!=known[sid]["platform"]:errors.append(row["id"]+": platform metadata")
        if not meta["synthetic_data"] or meta["review_status"]!="candidate_unreviewed":errors.append(row["id"]+": provenance")
        for message in messages:
            text=message["content"]
            if not text.strip():errors.append(row["id"]+": empty content")
            if re.search(r"\{[A-Za-z_][A-Za-z_0-9]*\}",text):errors.append(row["id"]+": unresolved slot")
            if phone.search(text):errors.append(row["id"]+": unmasked phone-like number")
            if message["role"]=="assistant" and action.search(text):errors.append(row["id"]+": unsupported first-person action")
        facts=meta["synthetic_business_facts"];idx=meta["visible_fact_message_index"]
        if facts and (idx is None or render_facts(facts) not in messages[idx]["content"]):errors.append(row["id"]+": invisible facts")
        if meta["seed_case_id"]=="PRO02-T02" and facts:
            if facts["product_info"]["capacity"] not in messages[-1]["content"]:errors.append(row["id"]+": capacity grounding")
        if meta["seed_case_id"]=="AFS03-T01" and facts:
            if facts["ordered_color"]==facts["delivered_color"]:errors.append(row["id"]+": identical mismatch colors")
    if len(rows)!=3000 or any(counts[sid]!=100 for sid in known):errors.append("Expected exactly 100 candidates per each of 30 SOPs")
    if errors:raise ValueError("\n".join(errors[:30]))
    return {"validation":"OK","structural_and_rule_checks_only":True,"semantic_human_review":False,
            "counts_by_sop":dict(sorted(counts.items())),"errors":errors}


def write_preview(path,rows):
    selected=[]
    for sid in sorted({r["metadata"]["sop_id"] for r in rows}):
        options=[r for r in rows if r["metadata"]["sop_id"]==sid]
        selected.append(next(r for r in options if r["metadata"]["dialogue_kind"]=="grounded_answer"))
        selected.append(next(r for r in options if r["metadata"]["dialogue_kind"]=="clarification_then_answer"))
    text=["# SOP 初始候选对话预览", "", "共60例：每条SOP展示1例直接解答、1例补充信息后解答。均为合成候选，未做人类质量审核。", ""]
    for row in selected:
        meta=row["metadata"]
        text += [f"## {row['id']} · {meta['sop_id']} · {meta['dialogue_kind']}","",
                 f"平台：{meta['applicable_platform']}；SOP来源：{', '.join(meta['policy_source_ids'])}","",
                 "**本例模拟业务事实**："+render_facts(meta["synthetic_business_facts"]),""]
        for message in row["messages"]:
            if message["role"]=="system":continue
            text += ["**"+("用户" if message["role"]=="user" else "客服")+"**",""]
            text += ["> "+x for x in message["content"].splitlines()]
            text.append("")
    path.write_text("\n".join(text),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sop-zip",type=Path,default=PROJECT.parent/"ecommerce_sop_knowledge_base_v1.zip")
    parser.add_argument("--output-dir",type=Path,default=PROJECT/"data/synthetic/ecommerce_sop_v1")
    args=parser.parse_args();root=args.output_dir;root.mkdir(parents=True,exist_ok=True)
    source_dir=root/"source_snapshot";source_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.sop_zip) as archive:
        assert archive.testzip() is None
        for member in archive.infolist():
            if member.is_dir():continue
            target=(source_dir/member.filename).resolve()
            if not target.is_relative_to(source_dir.resolve()):raise ValueError("Unsafe source snapshot path")
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(archive.read(member))
        sops=[json.loads(x) for x in archive.read("sop_entries.jsonl").decode("utf-8-sig").splitlines() if x.strip()]
    assert len(sops)==30 and len(CASES)==60 and len(CLARIFY)==30 and len(PRESSURE)==30
    rows=generate(sops);validation=validate(rows,sops)
    target=root/"dialogue_candidates.jsonl"
    with target.open("w",encoding="utf-8",newline="\n") as handle:
        for row in rows:handle.write(json.dumps(row,ensure_ascii=False)+"\n")
    style=style_references();json_write(root/"reports/style_reference_report.json",style)
    json_write(root/"reports/validation_report.json",validation)
    report={"dataset_version":VERSION,"created_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
            "source_zip":str(args.sop_zip.resolve()),"source_zip_sha256":digest_file(args.sop_zip),
            "records":len(rows),"counts_by_sop":validation["counts_by_sop"],
            "counts_by_module":dict(Counter(r["metadata"]["module"] for r in rows)),
            "counts_by_platform":dict(Counter(r["metadata"]["applicable_platform"] for r in rows)),
            "counts_by_dialogue_kind":dict(Counter(r["metadata"]["dialogue_kind"] for r in rows)),
            "candidate_sha256":digest_file(target),"candidate_bytes":target.stat().st_size,
            "unique_full_dialogues":len({json.dumps(r["messages"],ensure_ascii=False,sort_keys=True) for r in rows}),
            "unique_final_replies":len({r["messages"][-1]["content"] for r in rows}),
            "unique_initial_user_questions":len({r["messages"][1]["content"] for r in rows}),
            "unique_case_family_ids":len({r["metadata"]["case_family_id"] for r in rows}),
            "final_reply_chars":{"min":min(len(r["messages"][-1]["content"]) for r in rows),"max":max(len(r["messages"][-1]["content"]) for r in rows)},
            "status":"initial_synthetic_candidates_not_selected_sft","external_inference_api_used":False,
            "real_dialogue_content_extracted":False,"train_val_test_split_created":False,
            "limitations":["Controlled templates share base branches; surface diversity is not 3000 independent business rules.",
                           "The supplied 60 test cases seed generation and cannot serve as independent final evaluation.",
                           "Public-source currency and business correctness have not been reverified in this generation run.",
                           "Further semantic review, near-duplicate filtering and group-based splits are required."]}
    json_write(root/"reports/generation_report.json",report)
    json_write(root/"generation_blueprints.json",{"cases":CASES,"clarification_plans":CLARIFY,"pressure_questions":PRESSURE,"answer_openings":OPENINGS})
    write_preview(root/"候选对话预览.md",rows)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
