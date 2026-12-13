"""Small synthetic tests. No competition CSV or model weights required."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.combine import choose, verify
from src.common import NONE, batches, locate
from src.dialogs import candidates
from src.features import spans
from src.price_pipeline.text import project


def turn(role, text):
    work, loc = project(text, "canon")
    return role, work, text, loc


def vote(answer, p_none):
    return dict(answer=answer, p_none=p_none)


class Contract(unittest.TestCase):
    def setUp(self):
        self.turns = [turn("A", "За 14 отдам"), turn("B", "<PHONE-123> За 12,5к заберу?")]
        self.row = dict(line=1, chat_id="007", turns=self.turns)

    def test_mask_and_roles(self):
        for value in ("14", "PHONE", "123", " 12,5к", "12500", "", None, NONE):
            self.assertIsNone(locate(self.turns, value))
        self.assertEqual(locate(self.turns, "12,5к"), (1, 11, 16))
        self.assertIn("12,5к", candidates(self.row))
        self.assertNotIn("14", candidates(self.row))

    def test_priority(self):
        many = [turn("B", "бюджет " + " ".join(str(i) for i in range(100, 130)))]
        options = candidates(dict(turns=many), ["бюджет", "100", None, NONE])
        self.assertEqual(len(options), 12)
        self.assertTrue({"бюджет", "100"} <= set(options))

    def test_span_mask(self):
        text = "12<PHONE>34"
        all_spans = list(spans(text, [(0, 2), (2, 9), (9, 11)]))
        self.assertEqual([text[a:b] for _, _, a, b in all_spans], ["12", "34"])

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "answer.csv"
            with path.open("w", encoding="utf8", newline="") as f:
                csv.writer(f).writerows([["chat_id", "target_price"], ["007", "12,5к"]])
            self.assertEqual(verify(path, [self.row]), 1)
            for body in ("7,NONE", "007,14", "007,", "007,12,5к", "007,NONE\n007,NONE"):
                path.write_text("chat_id,target_price\n" + body, encoding="utf8")
                with self.assertRaises(ValueError):
                    verify(path, [self.row])

    def test_choice(self):
        a, b = vote("12", 0.01), vote("12,5к", 0.02)
        no = vote(NONE, 0.99)
        self.assertEqual(choose(a, a, None)[0], "12")
        self.assertEqual(choose(no, no, None)[0], NONE)
        self.assertEqual(choose(a, b, b)[0], "12,5к")
        self.assertEqual(choose(a, b, vote("OFF_LIST", 0.02))[0], "12")
        self.assertEqual(choose(no, b, b)[0], "12,5к")
        self.assertEqual(choose(a, no, no)[0], NONE)
        self.assertEqual(choose(a, vote(None, 0.99), a)[0], "12")
        self.assertEqual(choose(no, b, a)[0], NONE)

    def test_batches_keep_long_dialogue(self):
        groups = batches([(1, 1), (512, 13), (321, 2), (320, 1)], 2, 900, False)
        self.assertIn([1], groups)
        self.assertEqual(sorted(i for group in groups for i in group), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
