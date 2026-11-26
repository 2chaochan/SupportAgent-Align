"""Protect boundaries that could silently change dialogue meaning or provenance."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import normalize_jddc as n


SOURCE = {"source_id": "fixture", "input_path": "fixture.txt", "member": None}


def record(line, role, text):
    return {"line": line, "role": role, "raw_content": text, "user_id": "user_1",
            "raw_role": "0" if role == "user" else "1", "is_transfer": "0", "is_repeat": "0",
            "auxiliary_field": "", "raw_line_sha256": "fixture"}


class NormalizationTest(unittest.TestCase):
    def test_content_tabs_survive_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"chat.txt"
            path.write_bytes(b"s\tu\t0\t0\t0\t\tfirst\tsecond\t\n")
            source = {"input_type": "file", "input_path": str(path)}
            sessions, rejected = n.read_source(source)
            self.assertFalse(rejected)
            self.assertEqual(sessions["s"][0]["raw_content"], "first\tsecond\t")
            dialogue = n.canonical_dialogue(SOURCE, "s", sessions["s"])
            self.assertEqual(dialogue["messages"][0]["content"], "first\tsecond")
            self.assertEqual(dialogue["source_records"][0]["raw_content"], "first\tsecond\t")
            n.validate_dialogue(dialogue)

    def test_only_immediate_exact_raw_duplicates_are_removed(self):
        rows = [record(2,"user","你好"), record(3,"user","你好"), record(4,"user","你好 "),
                record(5,"assistant","您好"), record(6,"user","你好")]
        d = n.canonical_dialogue(SOURCE,"s",rows)
        self.assertEqual(d["messages"][0]["content"], "你好\n你好")
        self.assertEqual(d["messages"][0]["source_lines"], [2,3,4])
        self.assertEqual(d["messages"][0]["retained_source_lines"], [2,4])
        self.assertEqual(d["source_records"][1]["duplicate_of_line"],2)
        self.assertEqual(d["messages"][-1]["content"],"你好")
        n.validate_dialogue(d)

    def test_duplicate_chain_keeps_anchor_and_all_lines(self):
        d = n.canonical_dialogue(SOURCE,"s",[record(i,"user","问题") for i in [1,2,3]])
        self.assertEqual(d["messages"][0]["content"],"问题")
        self.assertEqual([r.get("duplicate_of_line") for r in d["source_records"]],[None,1,1])
        n.validate_dialogue(d)

    def test_emoticon_removal_never_consumes_neighboring_text(self):
        text,audit=n.normalize_content("甲#E-s2[数字x]乙#E-b[数字x]丙#E-s99丁",{},Counter())
        self.assertEqual(text,"甲乙丙丁")
        self.assertEqual(len(audit["removed_emoticons"]),3)

    def test_generic_and_identity_markers_have_different_semantics(self):
        mapping={};counts=Counter()
        text,_=n.normalize_content("[ORDERID_100]与ORDERID_200，重查ORDERID_100，花费[数字x]天",mapping,counts)
        self.assertEqual(text,"[订单号_1]与[订单号_2]，重查[订单号_1]，花费[数字]天")
        repeated,_=n.normalize_content("[ORDERID_200]",mapping,counts)
        self.assertEqual(repeated,"[订单号_2]")
        fresh,_=n.normalize_content("[ORDERID_200]",{},Counter())
        self.assertEqual(fresh,"[订单号_1]")

    def test_empty_records_remain_auditable(self):
        rows=[record(1,"user","问题"),record(2,"assistant","NULL"),record(3,"assistant","#E-s[数字x]"),
              record(4,"assistant","答复")]
        d=n.canonical_dialogue(SOURCE,"s",rows)
        self.assertEqual(len(d["source_records"]),4)
        self.assertEqual([r["line"] for r in d["source_records"] if r["message_index"] is None],[2,3])
        self.assertEqual(d["messages"][-1]["source_lines"],[4])
        n.validate_dialogue(d)

    def test_leading_assistant_and_trailing_user_are_not_dropped(self):
        d=n.canonical_dialogue(SOURCE,"s",[record(1,"assistant","欢迎"),record(2,"user","问题")])
        self.assertEqual(len(d["messages"]),2)
        self.assertIn("starts_with_assistant",d["metadata"]["flags"])
        self.assertIn("ends_with_user",d["metadata"]["flags"])
        n.validate_dialogue(d)

    def test_native_emoji_snapshots_unknown_brackets_and_numbers_survive(self):
        text,_=n.normalize_content("型号A12，价格100元😊[商品快照][未知标签]",{},Counter())
        self.assertEqual(text,"型号A12，价格100元😊[商品快照][未知标签]")

    def test_empty_session_is_retained(self):
        d=n.canonical_dialogue(SOURCE,"s",[record(1,"user","nan")])
        self.assertEqual(d["messages"],[])
        self.assertIn("no_text_after_cleanup",d["metadata"]["flags"])
        n.validate_dialogue(d)


if __name__ == "__main__":
    unittest.main()
