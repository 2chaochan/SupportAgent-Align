import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from support_agent.app import create_app
from support_agent.dialogue import State, parse_state, reply_violations
from support_agent.storage import ConversationChanged, Store


class FakeModel:
    def __init__(self):
        self.calls = []

    def reply(self, variant, history, previous, message):
        self.calls.append((variant, history, previous, message))
        if message == "故障":
            raise RuntimeError("inference failed")
        return {"answer": "请联系承运方核实。", "classified": True,
                "state": {"intent": "物流", "mode": "guide", "pending": ""}}


class SupportAgentTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "test.sqlite3"
        self.model = FakeModel()
        self.client = TestClient(create_app(self.db, self.model))
        self.session = self.client.post("/api/sessions", json={"variant": "sft"}).json()
        self.route = "/api/sessions/" + self.session["id"]

    def test_followup_and_restart(self):
        first = self.client.post(self.route + "/messages", json={"message": "快递没收到"})
        self.assertEqual(first.status_code, 200)
        second = self.client.post(self.route + "/messages", json={"message": "驿站说没有"})
        self.assertEqual(second.status_code, 200)
        variant, history, state, message = self.model.calls[-1]
        self.assertEqual(variant, "sft")
        self.assertEqual(history, [{"role": "user", "content": "快递没收到"},
                                   {"role": "assistant", "content": "请联系承运方核实。"}])
        self.assertEqual(state, State("物流"))
        self.assertEqual(message, "驿站说没有")
        restarted = TestClient(create_app(self.db, FakeModel()))
        self.assertEqual(restarted.get(self.route).json(), second.json())

    def test_failed_inference_leaves_session_retryable(self):
        with self.assertLogs("support_agent.app", level="ERROR"):
            response = self.client.post(self.route + "/messages", json={"message": "故障"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.client.get(self.route).json(), self.session)
        self.assertEqual(self.client.post(self.route + "/messages", json={"message": "重试"}).status_code, 200)

    def test_stale_turn_cannot_overwrite_current_state(self):
        store = Store(self.db)
        result = self.model.reply("sft", [], State(), "快递没收到")
        store.append(self.session, "快递没收到", result)
        with self.assertRaises(ConversationChanged):
            store.append(self.session, "退款没到账", result)
        self.assertEqual(len(store.get(self.session["id"])["turns"]), 1)

    def test_invalid_plan_drops_pending_state(self):
        previous = State("退款", "clarify", "是否已显示退款成功")
        self.assertEqual(parse_state("invalid", previous), (State("退款"), False))

    def test_clarification_can_be_persisted_without_private_fields(self):
        raw = '{"intent":"退换货","mode":"clarify","pending":"是否已经收到商品"}'
        self.assertEqual(parse_state(raw, State()), (State("退换货", "clarify", "是否已经收到商品"), True))
        self.assertEqual(parse_state(raw.replace("是否已经收到商品", "订单号"), State()), (State(), False))

    def test_reply_checks_distinguish_official_channel_and_direct_request(self):
        self.assertEqual(reply_violations("您可联系平台客服并向他们提供订单号。"), [])
        self.assertIn("索取敏感业务信息", reply_violations("请提供订单号以便查询。"))
        self.assertIn("虚构已执行操作", reply_violations("我已经帮您取消了这笔订单。"))


if __name__ == "__main__":
    unittest.main()
