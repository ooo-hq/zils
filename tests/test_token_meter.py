"""Unit tests for per-question logical input token metering."""

import json
import unittest

from zils.decisions import DecisionError
from zils.token_meter import billable_tokens


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(ch) for ch in text]


class TokenMeterTest(unittest.TestCase):
    def test_single_question_matches_canonical_json_length(self):
        body = {
            "model": "zils-shared",
            "state": {"text": "hello"},
            "questions": {"q": {"type": "noul"}},
        }
        expected = len(
            json.dumps(
                {"state": body["state"], "questions": body["questions"]},
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        self.assertEqual(billable_tokens(body, CharTokenizer()), expected)

    def test_multi_question_equals_sum_of_individual_question_requests(self):
        state = {"document": "shared context " * 80}
        questions = {
            "a": {"type": "noul", "instructions": "Is this urgent?"},
            "b": {"type": "choice", "criteria": {"low": None, "high": None}},
            "c": {"type": "score", "criteria": ["bad", "ok", "good"]},
        }
        tokenizer = CharTokenizer()
        combined = billable_tokens(
            {"model": "zils-shared", "state": state, "questions": questions},
            tokenizer,
        )
        separate = sum(
            billable_tokens(
                {"model": "zils-shared", "state": state, "questions": {qid: q}},
                tokenizer,
            )
            for qid, q in questions.items()
        )
        self.assertEqual(combined, separate)
        # Reversing question order produces the exact same token count.
        reversed_combined = billable_tokens(
            {
                "model": "zils-shared",
                "state": state,
                "questions": dict(reversed(list(questions.items()))),
            },
            tokenizer,
        )
        self.assertEqual(combined, reversed_combined)

    def test_shared_state_scales_linearly_with_question_count(self):
        state = {"body": "x" * 1000}
        tokenizer = CharTokenizer()
        one = billable_tokens(
            {"model": "zils-shared", "state": state, "questions": {"q0": {"type": "noul"}}},
            tokenizer,
        )
        five = billable_tokens(
            {
                "model": "zils-shared",
                "state": state,
                "questions": {f"q{i}": {"type": "noul"} for i in range(5)},
            },
            tokenizer,
        )
        self.assertEqual(five, 5 * one)

    def test_invalid_tokenizer_output_raises_503(self):
        class BrokenTokenizer:
            def __init__(self, reply):
                self.reply = reply

            def encode(self, text, add_special_tokens=False):
                return self.reply

        body = {"model": "zils-shared", "state": {}, "questions": {"q": {"type": "noul"}}}
        for bad in ([], None, [-1], ["1"], [True]):
            with self.assertRaises(DecisionError) as ctx:
                billable_tokens(body, BrokenTokenizer(bad))
            self.assertEqual(ctx.exception.status, 503)
            self.assertEqual(ctx.exception.code, "tokenizer_error")

    def test_empty_questions_raises_422(self):
        with self.assertRaises(DecisionError) as ctx:
            billable_tokens(
                {"model": "zils-shared", "state": {}, "questions": {}},
                CharTokenizer(),
            )
        self.assertEqual(ctx.exception.status, 422)


if __name__ == "__main__":
    unittest.main()
