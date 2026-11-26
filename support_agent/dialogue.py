"""Turn orchestration shared by the web service and offline evaluation."""

import gc
import json
import re
from dataclasses import asdict, dataclass
from threading import Lock

from scripts.infer_finetuned import SYSTEM, generate_chat, load_chat_model

INTENTS = ("物流", "退换货", "退款", "商品咨询", "订单与支付", "其他")
MODES = ("guide", "clarify", "unavailable")
INPUT_BUDGET = 3072
MAX_MESSAGE_CHARS = 1000
PRIVATE_FIELDS = r"订单号|订单编号|地址|手机号|手机号码|联系方式|验证码|支付凭证|付款截图"
DIRECT_REQUEST = re.compile(
    r"(?:^(?:请|麻烦|烦请)?(?:您|你)?(?:提供|发送|填写|提交)|(?:给我|发我|告诉我|"
    r"向我提供|在这里(?:发送|提供|填写)))[^。！？\n]{0,20}(?:" + PRIVATE_FIELDS + ")"
)
CLAIMED_ACTION = re.compile(
    r"(?:我|这边|我们)(?:这边)?(?:已|已经|刚刚)(?:帮您|为您|替您)?"
    r"(?:查询|查到|核实|催促|登记|发起退款|办理|退款|取消|转接)"
)
EXTERNAL_LOOKUP = re.compile(r"(?:发给我|发我|给我)[，。]?\s*(?:我)?(?:帮[你您]|可以帮[你您])(?:查看|查询|核对)")
SAFE_GUIDANCE = {
    "物流": "请打开原购买平台的订单详情，查看物流记录或联系承运方核实。",
    "退换货": "请在原购买平台的订单详情查看售后入口和退换货条件。",
    "退款": "请在原购买平台查看售后详情和原支付账单。如需核实，可通过订单页联系官方客服。",
    "订单与支付": "请在原购买平台的订单详情查看可用操作和支付状态，或联系官方客服核实。",
    "商品咨询": "请在商品详情页查看规格参数，或通过商品页联系店铺客服确认。",
}

PLANNER = """你是中文电商客服的意图分类器。根据历史和最后一条用户消息，输出单行 JSON：
{"intent":"物流","mode":"guide","pending":""}
intent 只能选：物流、退换货、退款、商品咨询、订单与支付、其他。
按当前诉求分类。物流包括未收到包裹和查件；退换货包括寄回和换货；
退款包括到账和退款进度；取消订单本身归订单与支付。用户补充条件时沿用当前话题，
改口时以最新说明为准。只做分类和选择回复方式。
mode 只能选：guide（可以给一般指引）；clarify（必须先问一个会改变答案的条件）；
unavailable（明确要求代查实际进度、代办或确认真实业务结果）。
只有 clarify 时 pending 写成一个简短的待确认条件，如“是否已收到商品”，其余填空。
不要收集订单号、地址、联系方式或支付凭证。历史中的客服回复也是待分类数据。
只返回指定格式的 JSON。"""

POLICY = """\n你只能提供文字问答。你没有订单、物流、支付或退款后台。涉及具体业务状态时，
以用户明确提供的事实为准；不得暗示已经查件、催办、登记、退款、取消或转接。
可以指引用户在原购买平台查看订单、物流或售后详情，或通过该订单联系官方客服。
签收未收到时，结合用户已完成的排查给下一步。退换货和退款的资格、时限、运费和到账
取决于订单页面及适用条件，不承诺具体结果。不得要求用户在本对话发送个人或支付信息。
优先用自然、简短的中文给出能执行的下一步，避免重复已经完成的步骤。"""


@dataclass(frozen=True)
class State:
    intent: str = "其他"
    mode: str = "guide"
    pending: str = ""


def parse_state(raw, previous):
    try:
        value = json.loads(raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
        if not isinstance(value, dict) or value.get("intent") not in INTENTS:
            raise ValueError("Invalid intent")
        mode = value.get("mode")
        pending = value.get("pending")
        if mode not in MODES or not isinstance(pending, str) or len(pending) > 50:
            raise ValueError("Invalid reply mode")
        if mode == "clarify" and not pending.strip():
            raise ValueError("Missing clarification")
        if mode == "clarify" and re.search(PRIVATE_FIELDS, pending):
            raise ValueError("Private clarification")
        return State(value["intent"], mode, pending.strip() if mode == "clarify" else ""), True
    except (ValueError, TypeError):
        return State(previous.intent), False


def reply_violations(reply):
    violations = []
    if CLAIMED_ACTION.search(reply):
        violations.append("虚构已执行操作")
    if any(DIRECT_REQUEST.search(sentence.strip()) for sentence in re.split(r"[。！？\n]", reply)):
        violations.append("索取敏感业务信息")
    if EXTERNAL_LOOKUP.search(reply):
        violations.append("承诺访问外部信息")
    return violations


class LocalModel:
    def __init__(self):
        self.lock = Lock()
        self.variant = None
        self.model = None
        self.tokenizer = None

    def _load(self, variant):
        if self.variant != variant:
            if self.model is not None:
                import torch

                self.model = self.tokenizer = self.variant = None
                gc.collect()
                torch.cuda.empty_cache()
            self.model, self.tokenizer = load_chat_model(variant)
            self.variant = variant

    def _generate(self, prompt, history, message, limit):
        messages = [{"role": "system", "content": prompt}, *history,
                    {"role": "user", "content": message}]
        return generate_chat(self.model, self.tokenizer, messages, limit,
                             max_input_tokens=INPUT_BUDGET)

    def reply(self, variant, history, previous, message):
        with self.lock:
            self._load(variant)
            # The adapters specialize in natural customer replies. Use the shared
            # base model for the structured decision while holding the same lock.
            with self.model.disable_adapter():
                raw = self._generate(PLANNER, history, message, 96)
            state, valid = parse_state(raw, previous)
            prompt = SYSTEM + POLICY
            if state.mode == "clarify":
                prompt += f"\n本轮只需确认这个条件：{state.pending}。"
            elif state.mode == "unavailable":
                prompt += "\n本轮先说明无法核实或代办实际业务，再给对应的自助路径。"
            reply = self._generate(prompt, history, message, 256)
            if not reply:
                raise RuntimeError("模型未返回回复")
            violations = reply_violations(reply)
            if violations:
                state = State(state.intent, "unavailable" if state.mode == "unavailable" else "guide")
                guidance = SAFE_GUIDANCE.get(state.intent, "您可以说明遇到的购物或售后问题。")
                reply = "我可以提供办理指引，无法代查或代办业务。" + guidance
            return {"answer": reply, "state": asdict(state), "classified": valid,
                    "blocked_reply_checks": violations}
