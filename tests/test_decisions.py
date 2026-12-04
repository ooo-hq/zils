"""Contract tests: known distributions provide independent answer oracles."""

import importlib
import importlib.util
import json
import unittest


def request():
    return {
        "state": {"query": "USB-C cable"},
        "model": "zils-shared",
        "questions": {
            "c": {
                "type": "choice",
                "criteria": {"10": None, "2": {"meaning": "second"}, "other": "none"},
            },
            "n": {"type": "noul", "instructions": None},
            "s": {"type": "score", "criteria": ["none", {"match": "partial"}, ["exact"]]},
        },
    }


class DecisionTest(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(
            importlib.util.find_spec("zils.decisions"), "decision contract is missing"
        )
        return importlib.import_module("zils.decisions")

    def test_mixed_answers_and_structured_legend(self):
        d = self.module()
        body = d.validate_request(request())
        response = d.make_response(
            "release-1",
            body,
            {
                "c": {"probabilities": {"10": 0.6, "2": 0.3, "other": 0.1}, "input_tokens": 10},
                "n": {"probabilities": {"true": 0.8, "false": 0.2}, "input_tokens": 20},
                "s": {"probabilities": {"0": 0.0, "1": 0.5, "2": 0.5}, "input_tokens": 30},
            },
        )
        self.assertEqual(response["model"], "release-1")
        self.assertEqual(response["answers"]["c"]["choice"], "10")
        self.assertAlmostEqual(response["answers"]["c"]["confidence"], 0.4)
        self.assertEqual(response["answers"]["n"], {"type": "noul", "noul": 0.8})
        self.assertEqual(response["answers"]["s"]["score"], 1.5)
        self.assertAlmostEqual(response["answers"]["s"]["confidence"], 0.25)
        self.assertEqual(
            response["answers"]["s"]["legend"],
            {"0": "none", "1": {"match": "partial"}, "2": ["exact"]},
        )
        self.assertEqual(response["usage"], {"input_tokens": 60, "output_tokens": 0})

    def test_large_choice_and_many_questions(self):
        d = self.module()
        body = request()
        body["questions"] = {
            str(i): {"type": "choice", "criteria": {str(j): None for j in range(255)}}
            for i in range(13)
        }
        self.assertEqual(len(d.validate_request(body)["questions"]), 13)
        options = d.option_descriptions(body["questions"]["0"])
        self.assertEqual(list(options)[:3], ["0", "1", "2"])
        body["questions"]["0"]["criteria"]["256"] = "extra"
        with self.assertRaises(d.DecisionError) as err:
            d.validate_request(body)
        self.assertEqual(err.exception.status, 422)

    def test_json_and_schema_rejections(self):
        d = self.module()
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}', b"\xff", b"{"):
            with self.subTest(raw=raw), self.assertRaises(d.DecisionError) as err:
                d.decode_body(raw)
            self.assertEqual(err.exception.status, 400)
        with self.assertRaises(d.DecisionError) as err:
            d.decode_body(b" " * (d.MAX_BODY + 1))
        self.assertEqual(err.exception.status, 413)
        for value in (True, 1, None, "text", []):
            with self.subTest(value=value), self.assertRaises(d.DecisionError):
                d.validate_request(value)
        for value in (float("nan"), float("inf"), "\ud800"):
            body = request()
            body["state"] = {"bad": value}
            with self.subTest(value=repr(value)), self.assertRaises(d.DecisionError):
                d.validate_request(body)
        body = request()
        nested = []
        for _ in range(33):
            nested = [nested]
        body["state"] = nested
        with self.assertRaises(d.DecisionError):
            d.validate_request(body)

    def test_bad_backend_output_never_becomes_an_answer(self):
        d = self.module()
        body = {
            "state": "private",
            "model": "m",
            "questions": {"q": {"type": "choice", "criteria": {"yes": None, "no": None}}},
        }
        for probs in (
            {"yes": True, "no": 0.0},
            {"yes": 0.7, "no": 0.4},
            {"yes": float("nan"), "no": 0.5},
            {"yes": 1.0},
            {"yes": 1.0, "no": 0.0, "extra": 0.0},
        ):
            with self.subTest(probs=probs), self.assertRaises(d.DecisionError) as err:
                d.make_response("m", body, {"q": {"probabilities": probs, "input_tokens": 3}})
            self.assertEqual(err.exception.status, 502)
            self.assertNotIn("private", str(err.exception))
        with self.assertRaises(d.DecisionError):
            d.make_response("m", body, {})

    def test_ties_order_rounding_and_noul_defaults(self):
        d = self.module()
        body = {
            "state": [],
            "model": "m",
            "questions": {"q": {"type": "choice", "criteria": {"z": "first", "a": "second"}}},
        }
        answer = d.make_response(
            "m", body, {"q": {"probabilities": {"a": 0.5, "z": 0.5}, "input_tokens": 0}}
        )["answers"]["q"]
        self.assertEqual(answer["choice"], "z")
        self.assertEqual(answer["confidence"], 0)
        self.assertEqual(list(d.option_descriptions({"type": "noul"})), ["true", "false"])
        self.assertEqual(d.render({"key": "value"}), '{"key":"value"}')
        self.assertEqual(d.decode_body(json.dumps(request()).encode()), request())

    def test_unknown_fields_are_dropped_like_typesafe(self):
        # TypeSafe's schema leaves additionalProperties unset; Jev clients send extra keys.
        d = self.module()
        body = request()
        body["worldId"] = "w1"
        body["questions"]["n"]["id"] = "n"
        clean = d.validate_request(body)
        self.assertEqual(clean, request())
        self.assertIn("worldId", body)  # the caller's object is left alone

    def test_typesafe_image_assets_are_refused_not_ignored(self):
        d = self.module()
        body = request()
        body["assets"] = {"photo": {"type": "image"}}
        with self.assertRaises(d.DecisionError) as err:
            d.validate_request(body)
        self.assertEqual(err.exception.status, 422)
        self.assertEqual(err.exception.field, ["body", "assets"])

    def test_one_option_questions_are_answered_without_a_model(self):
        d = self.module()
        body = {
            "state": "s",
            "model": "m",
            "questions": {
                "only": {"type": "choice", "criteria": {"x": "the one tool"}},
                "level": {"type": "score", "criteria": ["fine"]},
                "n": {"type": "noul"},
            },
        }
        body = d.validate_request(body)
        fixed = d.fixed_predictions(body)
        self.assertEqual(set(fixed), {"only", "level"})
        response = d.make_response(
            "m",
            body,
            {**fixed, "n": {"probabilities": {"true": 0.7, "false": 0.3}, "input_tokens": 4}},
        )
        self.assertEqual(
            response["answers"]["only"],
            {"type": "choice", "choice": "x", "probabilities": {"x": 1.0}, "confidence": 1.0},
        )
        self.assertEqual(response["answers"]["level"]["score"], 0)
        self.assertEqual(response["answers"]["level"]["confidence"], 1.0)
        self.assertEqual(response["usage"]["input_tokens"], 4)
        for criteria in ({}, []):
            bad = {"state": "s", "model": "m", "questions": {"q": {"type": "choice"}}}
            bad["questions"]["q"]["criteria"] = criteria
            bad["questions"]["q"]["type"] = "choice" if criteria == {} else "score"
            with self.subTest(criteria=criteria), self.assertRaises(d.DecisionError):
                d.validate_request(bad)

    def test_vllmsr50_roles_options_and_full_input_coverage(self):
        d = self.module()
        raw = {
            "model": "zils-shared",
            "state": {
                "extra": "note",
                "answer": "Canberra.",
                "context": "Geography quiz",
                "request": "Capital of Australia?",
            },
            "roles": {"answer": "answer", "context": "context", "request": "user"},
            "options": {"deadline_ms": 59999, "return_meta": False},
            "questions": {
                "answer_check": {
                    "type": "noul",
                    "instructions": "Is the answer correct?",
                    "require_full_input": True,
                    "preset": "answer_check",
                },
                "plain": {"type": "noul", "instructions": "Is it short?"},
            },
        }
        original_keys = list(raw["state"])
        clean = d.validate_request(raw)
        self.assertEqual(list(raw["state"]), original_keys)  # caller state untouched
        self.assertEqual(list(clean["state"]), ["request", "context", "answer", "extra"])
        self.assertEqual(d.full_input_questions(raw), frozenset({"answer_check"}))
        self.assertEqual(d.request_deadline_ms(raw), 59999.0)
        self.assertIsNone(d.request_deadline_ms({"options": {"deadline_ms": 10**400}}))
        self.assertEqual(set(clean["questions"]["answer_check"]), {"type", "instructions"})
        response = d.make_response(
            "release-1",
            clean,
            {
                "answer_check": {"probabilities": {"true": 0.9, "false": 0.1}, "input_tokens": 12},
                "plain": {"probabilities": {"true": 0.8, "false": 0.2}, "input_tokens": 10},
            },
            full_input=d.full_input_questions(raw),
        )
        self.assertEqual(
            response["answers"]["answer_check"],
            {"type": "noul", "noul": 0.9, "input_coverage": "complete"},
        )
        self.assertEqual(response["answers"]["plain"], {"type": "noul", "noul": 0.8})

    def test_vllmsr50_refusals(self):
        d = self.module()
        for bad_field in d.UNSUPPORTED_QUESTION_FIELDS:
            body = request()
            body["questions"]["n"][bad_field] = "x"
            with self.subTest(bad_field=bad_field), self.assertRaises(d.DecisionError) as err:
                d.validate_request(body)
            self.assertEqual(err.exception.status, 422)
            self.assertEqual(err.exception.field, ["body", "questions", "n", bad_field])
        for bad_type in ("span", "set", "track"):
            body = request()
            body["questions"]["n"]["type"] = bad_type
            with self.subTest(bad_type=bad_type), self.assertRaises(d.DecisionError):
                d.validate_request(body)
        # overflow: truncate allowed alone; window or truncate+require_full_input refused
        ok = request()
        ok["questions"]["n"]["overflow"] = "truncate"
        d.validate_request(ok)
        for bad_q in (
            {"type": "noul", "overflow": "window"},
            {"type": "noul", "overflow": "truncate", "require_full_input": True},
            {"type": "noul", "require_full_input": "yes"},
            {"type": "noul", "preset": ""},
        ):
            body = {"model": "m", "state": "s", "questions": {"q": bad_q}}
            with self.subTest(bad_q=bad_q), self.assertRaises(d.DecisionError):
                d.validate_request(body)
        for bad_roles in ({"a": "unknown"}, {"": "user"}, ["user"], {"a": ["user"]}, {"a": {}}):
            body = {**request(), "roles": bad_roles}
            with self.subTest(bad_roles=bad_roles), self.assertRaises(d.DecisionError):
                d.validate_request(body)
        for bad_opts in (
            {"deadline_ms": 0},
            {"deadline_ms": True},
            {"deadline_ms": 10**400},
            {"unknown": 1},
            {"max_tokens": 0},
            {"return_meta": 1},
        ):
            body = {**request(), "options": bad_opts}
            with self.subTest(bad_opts=bad_opts), self.assertRaises(d.DecisionError):
                d.validate_request(body)

    def test_vllmsr50_batch_validation(self):
        d = self.module()
        batch = {
            "model": "zils-shared",
            "options": {"deadline_ms": 5000},
            "requests": {
                "first": {
                    "state": {"answer": "no", "request": "hi"},
                    "roles": {"answer": "answer", "request": "user"},
                    "questions": {"q": {"type": "noul", "require_full_input": True}},
                },
                "second": {
                    "model": "custom-r1",
                    "state": "hello",
                    "questions": {"q": {"type": "noul"}},
                },
            },
        }
        clean = d.validate_batch_request(batch)
        self.assertEqual(clean["model"], "zils-shared")
        self.assertEqual(clean["requests"]["first"]["model"], "zils-shared")
        self.assertEqual(list(clean["requests"]["first"]["state"]), ["request", "answer"])
        self.assertEqual(clean["requests"]["second"]["model"], "custom-r1")
        # Bad item names the failing state.
        bad = {
            "model": "zils-shared",
            "requests": {
                "ok": {"state": "hi", "questions": {"q": {"type": "noul"}}},
                "broken": {"state": "hi", "questions": {"q": {"type": "span"}}},
            },
        }
        with self.assertRaises(d.DecisionError) as err:
            d.validate_batch_request(bad)
        self.assertEqual(err.exception.status, 422)
        self.assertEqual(err.exception.state, "broken")
        bad["requests"]["broken"] = {
            "state": {"k": "v"},
            "roles": {"k": ["user"]},
            "questions": {"q": {"type": "noul"}},
        }
        with self.assertRaises(d.DecisionError) as err:
            d.validate_batch_request(bad)
        self.assertEqual(err.exception.field, ["body", "requests", "broken", "roles"])
        # Empty, unknown top-level key, or too many items refused.
        for invalid_batch in (
            {"model": "m", "requests": {}},
            {
                "model": "m",
                "requests": {"a": {"state": "s", "questions": {"q": {"type": "noul"}}}},
                "extra": 1,
            },
            {
                "model": "m",
                "requests": {
                    str(i): {"state": "s", "questions": {"q": {"type": "noul"}}}
                    for i in range(d.MAX_BATCH_REQUESTS + 1)
                },
            },
        ):
            with self.assertRaises(d.DecisionError):
                d.validate_batch_request(invalid_batch)


if __name__ == "__main__":
    unittest.main()
