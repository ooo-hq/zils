"""Weekly soup judge: which soup becomes the week's soup (pure functions, ZIL-204)."""

import datetime
import hashlib
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from zils import soup_grade, soup_pool, soup_round, soup_week


def scripted(scores, seen=None):
    def evaluate(members):
        if seen is not None:
            seen.append(members)
        return scores[members]

    return evaluate


class AddLeftOutTest(unittest.TestCase):
    def test_a_left_out_body_joins_when_it_lifts_the_soup_by_the_margin(self):
        scores = {("a", "b"): 40.0, ("a", "b", "x"): 40.5}
        members, trace = soup_week.add_left_out(("a", "b"), ["x"], scripted(scores))
        self.assertEqual(members, ("a", "b", "x"))
        self.assertEqual(
            trace,
            [{"try": ["a", "b", "x"], "score": 40.5, "best_before": 40.0, "accepted": True}],
        )

    def test_a_body_that_lifts_the_soup_by_less_stays_out(self):
        scores = {("a", "b"): 40.0, ("a", "b", "x"): 40.4}
        members, trace = soup_week.add_left_out(("a", "b"), ["x"], scripted(scores))
        self.assertEqual(members, ("a", "b"))
        self.assertFalse(trace[0]["accepted"])

    def test_tries_are_capped_and_each_builds_on_the_soup_so_far(self):
        scores = {("a",): 40.0, ("a", "x"): 41.0, ("a", "x", "y"): 41.2}
        seen = []
        members, trace = soup_week.add_left_out(
            ("a",), ["x", "y", "z"], scripted(scores, seen), tries=2
        )
        self.assertEqual(members, ("a", "x"))
        self.assertEqual(seen, [("a",), ("a", "x"), ("a", "x", "y")])  # z is never tried
        self.assertEqual([t["accepted"] for t in trace], [True, False])

    def test_a_full_soup_and_a_member_are_not_tried(self):
        full = ("a", "b", "c", "d", "e")
        self.assertEqual(soup_week.add_left_out(full, ["x"], scripted({full: 40.0})), (full, []))
        scores = {("a", "b"): 40.0}
        self.assertEqual(soup_week.add_left_out(("a", "b"), ["a"], scripted(scores))[1], [])

    def test_owner_settings(self):
        self.assertEqual(soup_week.JOIN, soup_round.MARGIN)
        self.assertEqual(soup_week.SEAT_BAR, 0.5)
        self.assertEqual(soup_week.TRIES, 2)
        self.assertEqual(soup_week.WEEK_SEAT_SCHEDULE, (0.32, 0.24, 0.16))


class WeeklySeatWeightsTest(unittest.TestCase):
    def test_week_age_counts_iso_weeks_across_year_boundaries(self):
        self.assertEqual(soup_week.week_age("2026-w52", None), 0)
        self.assertEqual(soup_week.week_age("2026-w52", "2026-w52"), 0)
        self.assertEqual(soup_week.week_age("2026-w52", "2026-w49"), 3)
        # 2026 has 53 ISO weeks: w52 (Dec 21) -> w53 (Dec 28) -> 2027-w01 (Jan 4)
        self.assertEqual(soup_week.week_age("2026-w53", "2026-w52"), 1)
        self.assertEqual(soup_week.week_age("2027-w01", "2026-w52"), 2)
        self.assertEqual(soup_week.week_age("2027-w01", "2026-w53"), 1)
        # 2025 has 52 ISO weeks: w52 (Dec 22) -> 2026-w01 (Dec 29)
        self.assertEqual(soup_week.week_age("2026-w01", "2025-w52"), 1)
        # Non-ISO week id falls back to the baseline floor
        self.assertEqual(
            soup_week.week_age("practice-2", "practice-1"),
            len(soup_week.WEEK_SEAT_SCHEDULE) - 1,
        )

    def test_fresh_seats_pay_32_percent_capped_at_seat_share(self):
        for n, expected in ((1, 0.32), (2, 0.32), (3, 0.8 / 3), (4, 0.20), (5, 0.16)):
            members = tuple(f"m{i}" for i in range(n))
            contribs = dict.fromkeys(members, 1.0)
            rates = dict.fromkeys(members, 1.0)
            got = soup_week.weekly_seat_weights(members, contribs, rates, age=0)
            self.assertEqual(set(got), set(members))
            for weight in got.values():
                self.assertAlmostEqual(weight, expected)
            self.assertLessEqual(sum(got.values()), soup_round.SEAT_SHARE + 1e-9)

    def test_carried_over_seats_step_down_to_16_percent_floor(self):
        members = ("a", "b")
        contribs = {"a": 1.0, "b": 0.5}
        rates = {"a": 1.0, "b": 0.25}
        for age, trainer, scout in (
            (0, 0.32, 0.08),
            (1, 0.24, 0.06),
            (2, 0.16, 0.04),
            (5, 0.16, 0.04),
        ):
            got = soup_week.weekly_seat_weights(members, contribs, rates, age=age)
            self.assertAlmostEqual(got["a"], trainer)
            self.assertAlmostEqual(got["b"], scout)

    def test_house_and_below_floor_seats_do_not_overflow_to_other_members(self):
        members = ("a", "b", "h", "low")
        contribs = {"a": 1.0, "b": 1.0, "h": 1.0, "low": 0.4}
        rates = {"a": 1.0, "b": 1.0, "h": 0.0, "low": 1.0}
        got = soup_week.weekly_seat_weights(members, contribs, rates, age=0)
        self.assertEqual(set(got), {"a", "b", "h"})
        # Three members clear the floor so each slot is 0.8/3; h's slot burns.
        self.assertAlmostEqual(got["a"], 0.8 / 3)
        self.assertAlmostEqual(got["b"], 0.8 / 3)
        self.assertEqual(got["h"], 0.0)
        self.assertEqual(
            soup_week.weekly_seat_weights(("low",), {"low": 0.4}, {"low": 1.0}, age=0), {}
        )


class DropTest(unittest.TestCase):
    def test_a_member_goes_when_the_soup_is_better_without_it_by_the_margin(self):
        scores = {("a", "b", "c"): 40.0, ("b", "c"): 40.6, ("a", "c"): 39.0, ("a", "b"): 39.5}
        scores.update({("b",): 38.0, ("c",): 38.5})
        members, trace = soup_week.drop_members(("a", "b", "c"), scripted(scores))
        self.assertEqual(members, ("b", "c"))
        self.assertEqual(
            trace[0], {"drop": "a", "score": 40.6, "best_before": 40.0, "accepted": True}
        )
        self.assertEqual([t["accepted"] for t in trace], [True, False])  # then nothing more goes

    def test_a_member_that_adds_nothing_stays_when_the_gain_is_under_the_margin(self):
        scores = {("a", "b"): 40.0, ("a",): 40.4, ("b",): 39.0}
        members, trace = soup_week.drop_members(("a", "b"), scripted(scores))
        self.assertEqual(members, ("a", "b"))
        self.assertEqual(
            trace, [{"drop": "b", "score": 40.4, "best_before": 40.0, "accepted": False}]
        )

    def test_the_last_member_is_never_dropped(self):
        self.assertEqual(soup_week.drop_members(("a",), scripted({("a",): 40.0})), (("a",), []))


class JudgeTest(unittest.TestCase):
    def test_the_candidate_replaces_the_weekly_soup_when_it_clears_the_bar(self):
        scores = {("a", "b"): 41.0, ("a",): 40.0, ("b",): 39.0, ("p", "q"): 40.2}
        result = soup_week.judge(("a", "b"), [], scripted(scores), current=("p", "q"), bar=0.5)
        self.assertEqual(result["members"], ("a", "b"))
        self.assertTrue(result["passed"])
        self.assertEqual((result["score"], result["current_score"]), (41.0, 40.2))
        self.assertEqual(result["candidate"], ("a", "b"))

    def test_the_weekly_soup_stays_when_the_candidate_does_not_clear_the_bar(self):
        scores = {("a", "b"): 40.6, ("a",): 40.0, ("b",): 39.0, ("p", "q"): 40.2}
        result = soup_week.judge(("a", "b"), [], scripted(scores), current=("p", "q"), bar=0.5)
        self.assertEqual(result["members"], ("p", "q"))
        self.assertFalse(result["passed"])
        self.assertEqual(result["candidate"], ("a", "b"))

    def test_the_first_week_compares_with_the_stock_score(self):
        scores = {("a", "b"): 41.0, ("a",): 40.0, ("b",): 39.0}
        result = soup_week.judge(
            ("a", "b"), [], scripted(scores), current=None, bar=0.5, stock=30.0
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["current_score"], 30.0)
        weak = soup_week.judge(("a", "b"), [], scripted(scores), current=None, bar=0.5, stock=40.8)
        self.assertIsNone(weak["members"])  # no weekly soup yet: the release stays
        with self.assertRaises(ValueError):
            soup_week.judge(("a", "b"), [], scripted(scores), current=None, bar=0.5)

    def test_the_same_soup_as_last_week_stays_without_a_comparison(self):
        scores = {("a", "b"): 41.0, ("a",): 40.0, ("b",): 39.0}
        result = soup_week.judge(("a", "b"), [], scripted(scores), current=("a", "b"), bar=0.5)
        self.assertEqual(result["members"], ("a", "b"))
        self.assertFalse(result["passed"])

    def test_left_out_bodies_are_added_then_weak_members_dropped_before_the_comparison(self):
        scores = {
            ("a", "b"): 40.0,
            ("a", "b", "x"): 41.0,  # x joins
            ("b", "x"): 41.6,  # a goes: the soup is 0.6 better without it
            ("a", "x"): 40.0,
            ("b",): 39.0,
            ("x",): 41.0,
        }
        result = soup_week.judge(
            ("a", "b"), ["x"], scripted(scores), current=None, bar=0.5, stock=30.0
        )
        self.assertEqual(result["members"], ("b", "x"))
        self.assertEqual([t["accepted"] for t in result["trace"]], [True, True, False])


def private(members, solo, rates=None):
    return {
        "round_id": "d3-mini-2026-11-22",
        "members": [{"body_sha256": m} for m in members],
        "pool": sorted(solo),
        "solo": solo,
        "rates": rates or dict.fromkeys(solo, 1.0),
    }


KNOWN = {name: {"hotkey": f"hk-{name}"} for name in "abxyh"}


class LeftOutTest(unittest.TestCase):
    def test_pool_bodies_outside_the_soup_best_solo_first(self):
        record = private(["a", "b"], {"a": 40.0, "b": 39.0, "x": 41.0, "y": 41.5})
        self.assertEqual(soup_week.left_out(record), ["y", "x"])

    def test_unpaid_bodies_are_never_tried(self):
        record = private(["a"], {"a": 40.0, "h": 45.0, "x": 39.0}, {"a": 1.0, "h": 0.0, "x": 0.25})
        self.assertEqual(soup_week.left_out(record), ["x"])


class CachedScoresTest(unittest.TestCase):
    def setUp(self):
        self.cases = [{"id": "i1"}, {"id": "i2"}]
        self.rows = {}
        self.cache = type("Cache", (), {"get": lambda _, key, ids: self.rows.get(key, {})})()
        self.evaluate = soup_week.cached_scores(
            self.cases, self.cache, scope="s", score=lambda cases, rows: float(len(rows))
        )

    def test_a_graded_soup_is_scored_from_its_cached_rows_in_case_order(self):
        key = soup_week.soup_key(("a", "b"), "s")
        self.rows[key] = {"i2": {"id": "i2"}, "i1": {"id": "i1"}}
        self.assertEqual(self.evaluate(("b", "a")), 2.0)

    def test_a_soup_with_ungraded_items_is_reported_missing(self):
        self.rows[soup_week.soup_key(("a",), "s")] = {"i1": {"id": "i1"}}
        with self.assertRaises(soup_week.Missing) as caught:
            self.evaluate(("a",))
        self.assertEqual(caught.exception.key, soup_week.soup_key(("a",), "s"))
        self.assertEqual(caught.exception.members, ("a",))

    def test_keys_match_the_nightly_rounds(self):
        # soup_round.run: a body is "<sha[:32]>-<scope>", a soup "soup-<sha256 of a+b...>[:32]-<scope>".
        self.assertEqual(soup_week.soup_key(("a" * 64,), "s"), "a" * 32 + "-s")
        digest = hashlib.sha256(b"a+b").hexdigest()[:32]
        self.assertEqual(soup_week.soup_key(("b", "a"), "s"), f"soup-{digest}-s")


class DecideTest(unittest.TestCase):
    def test_a_passing_candidate_is_recorded_with_seats_for_members_over_the_bar(self):
        scores = {("a", "b"): 41.0, ("a",): 40.6, ("b",): 39.0, ("a", "b", "x"): 41.1}
        record = soup_week.decide(
            "2026-w48",
            private(["a", "b"], {"a": 40.0, "b": 39.0, "x": 38.0}),
            KNOWN,
            None,
            scripted(scores),
            bar=0.5,
            stock=30.0,
        )
        self.assertEqual(
            (record["week_id"], record["round_id"]), ("2026-w48", "d3-mini-2026-11-22")
        )
        self.assertTrue(record["passed"])
        self.assertEqual((record["score"], record["current_score"]), (41.0, 30.0))
        a, b = record["members"]
        self.assertEqual((a["hotkey"], a["body_sha256"], a["rate"]), ("hk-a", "a", 1.0))
        self.assertAlmostEqual(a["contribution"], 2.0)  # 41.0 - the soup without a (39.0)
        self.assertAlmostEqual(a["seat_weight"], 0.32)
        self.assertAlmostEqual(b["contribution"], 0.4)
        self.assertEqual(b["seat_weight"], 0.0)  # under the 0.5 bar

    def test_a_fine_tune_is_credited_against_the_soup_with_its_base_in_its_place(self):
        # a is a tune of h (the round's record says so): leave-one-out would credit it 2.0
        record = private(["a", "b"], {"a": 40.0, "b": 39.0, "h": 40.0})
        record["fine_tunes"] = {"a": ["h"]}
        scores = {("a", "b"): 41.0, ("a",): 40.6, ("b",): 39.0, ("b", "h"): 40.7,
                  ("a", "b", "h"): 41.0}  # fmt: skip
        week = soup_week.decide(
            "2026-w48", record, KNOWN, None, scripted(scores), bar=0.5, stock=30.0
        )
        a, b = week["members"]
        self.assertAlmostEqual(a["contribution"], 0.3)
        self.assertEqual(a["seat_weight"], 0.0)
        self.assertAlmostEqual(b["contribution"], 0.4)
        self.assertEqual(week["gated"], {})

    def test_a_fine_tune_whose_base_the_round_could_not_build_holds_no_seat(self):
        record = private(["a", "b"], {"a": 40.0, "b": 39.0})
        record["fine_tunes"] = {"a": [None]}
        scores = {("a", "b"): 41.0, ("a",): 40.6, ("b",): 39.0}
        week = soup_week.decide(
            "2026-w48", record, KNOWN, None, scripted(scores), bar=0.5, stock=30.0
        )
        a, _ = week["members"]
        self.assertAlmostEqual(a["contribution"], 2.0)
        self.assertEqual(a["seat_weight"], 0.0)
        self.assertEqual(week["gated"], {"a": "its base could not be scored"})

    def test_a_one_member_soup_is_credited_against_stock(self):
        record = soup_week.decide(
            "2026-w48", private(["a"], {"a": 40.0}), KNOWN, None, scripted({("a",): 40.0}),
            bar=0.5, stock=30.0,
        )  # fmt: skip
        self.assertAlmostEqual(record["members"][0]["contribution"], 10.0)

    def test_when_the_candidate_fails_last_weeks_soup_carries_over_and_steps_down(self):
        last = {
            "week_id": "2026-w52",
            "members": [
                {"hotkey": "hk-x", "body_sha256": "x", "rate": 1.0, "contribution": 0.9,
                 "seat_weight": 0.32},
                {"hotkey": "hk-y", "body_sha256": "y", "rate": 0.25, "contribution": 0.6,
                 "seat_weight": 0.08},
            ],
            "soup_sha256": "f" * 64,
            "temperature": 1.25,
        }  # fmt: skip
        scores = {
            ("a", "b"): 40.2,
            ("a",): 40.0,
            ("b",): 39.0,
            ("x", "y"): 40.0,
            ("x",): 39.5,
            ("y",): 39.0,
        }
        w53 = soup_week.decide(
            "2026-w53", private(["a", "b"], {"a": 40.0, "b": 39.0}), KNOWN, last, scripted(scores),
            bar=0.5,
        )  # fmt: skip
        self.assertFalse(w53["passed"])
        self.assertEqual(w53["kept_from"], "2026-w52")
        self.assertEqual(w53["candidate"], ["a", "b"])
        self.assertAlmostEqual(w53["members"][0]["seat_weight"], 0.24)
        self.assertAlmostEqual(w53["members"][1]["seat_weight"], 0.06)
        # the kept soup's files stay where the week that made them saved them
        self.assertEqual((w53["soup_sha256"], w53["temperature"]), ("f" * 64, 1.25))
        self.assertEqual(str(soup_week.soup_folder("/w", w53)), "/w/2026-w52/soup")
        # second carried-over week crosses into 2027-w01 and lands on the 16% baseline floor
        w01 = soup_week.decide(
            "2027-w01", private(["a", "b"], {"a": 40.0, "b": 39.0}), KNOWN, w53, scripted(scores),
            bar=0.5,
        )  # fmt: skip
        self.assertEqual(w01["kept_from"], "2026-w52")
        self.assertAlmostEqual(w01["members"][0]["seat_weight"], 0.16)
        self.assertAlmostEqual(w01["members"][1]["seat_weight"], 0.04)
        # further carried-over weeks stay at the 16% floor
        w02 = soup_week.decide(
            "2027-w02", private(["a", "b"], {"a": 40.0, "b": 39.0}), KNOWN, w01, scripted(scores),
            bar=0.5,
        )  # fmt: skip
        self.assertAlmostEqual(w02["members"][0]["seat_weight"], 0.16)
        self.assertAlmostEqual(w02["members"][1]["seat_weight"], 0.04)

    def test_a_gated_member_stays_unpaid_when_the_weekly_soup_carries_over(self):
        last = {
            "week_id": "2026-w52",
            "gated": {"y": "its base could not be scored"},
            "members": [
                {"hotkey": "hk-x", "body_sha256": "x", "rate": 1.0, "contribution": 1.2,
                 "seat_weight": 0.32},
                {"hotkey": "hk-y", "body_sha256": "y", "rate": 1.0, "contribution": 1.5,
                 "seat_weight": 0.0},
            ],
            "soup_sha256": "f" * 64,
            "temperature": 1.25,
        }  # fmt: skip
        scores = {("a",): 40.2, ("x", "y"): 40.0, ("x",): 39.5, ("y",): 39.0}
        w53 = soup_week.decide(
            "2026-w53", private(["a"], {"a": 40.0}), KNOWN, last, scripted(scores), bar=0.5
        )
        self.assertAlmostEqual(w53["members"][0]["seat_weight"], 0.24)
        self.assertEqual(w53["members"][1]["seat_weight"], 0.0)
        self.assertEqual(w53["gated"], last["gated"])

    def test_fresh_weekly_seats_plus_nightly_joins_fit_within_the_pool_budget(self):
        roster = {
            1: {"hotkey": "hk-a"},
            2: {"hotkey": "hk-b"},
            3: {"hotkey": "hk-c"},
            9: {"hotkey": "hk-j"},
        }
        # 3 fresh seats cap at 0.80 total so a 0.20 nightly join still sums to 1.00
        weights = soup_week.weekly_seat_weights(
            ("a", "b", "c"), {"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 1.0, "b": 1.0, "c": 1.0}, age=0
        )
        decision = {
            "members": [],
            "week": {
                "week_id": "2026-w53",
                "members": [
                    {"hotkey": f"hk-{m}", "body_sha256": m, "seat_weight": weights[m]}
                    for m in ("a", "b", "c")
                ],
            },
            "joins": [{"hotkey": "hk-j", "body_sha256": "j", "rate": 1.0, "weight": 0.2}],
        }
        got = soup_round.soup_weights(decision, roster)
        self.assertAlmostEqual(sum(got.values()), 1.0)
        self.assertAlmostEqual(got[9], 0.2)

    def test_no_weekly_soup_yet_and_a_failing_candidate_seats_nobody(self):
        scores = {("a", "b"): 30.2, ("a",): 30.0, ("b",): 29.0}
        record = soup_week.decide(
            "2026-w48", private(["a", "b"], {"a": 30.0, "b": 29.0}), KNOWN, None, scripted(scores),
            bar=0.5, stock=30.0,
        )  # fmt: skip
        self.assertEqual((record["passed"], record["members"]), (False, []))
        self.assertIsNone(soup_week.soup_folder("/w", record))

    def test_a_passing_weeks_soup_is_saved_under_its_own_week(self):
        record = soup_week.decide(
            "2026-w48", private(["a"], {"a": 40.0}), KNOWN, None, scripted({("a",): 40.0}),
            bar=0.5, stock=30.0,
        )  # fmt: skip
        self.assertEqual(str(soup_week.soup_folder("/w", record)), "/w/2026-w48/soup")


class PruneTest(unittest.TestCase):
    """Old weeks' soup files go once a later week is recorded: only the current weekly soup's
    folder is ever read again, and each published week stays on the hub under its tag."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for week in ("2026-w48", "2026-w49", "2026-w50"):
            (self.root / week).mkdir()
            (self.root / week / "record.json").write_text("{}")
        for week in ("2026-w48", "2026-w49"):
            (self.root / week / "soup").mkdir()
            (self.root / week / "soup" / "model.safetensors").write_text("w")
        (self.root / "tmp" / "keep-2026-w51").mkdir(parents=True)
        (self.root / "cache").mkdir()

    def test_only_the_current_soups_folder_is_kept(self):
        record = {"week_id": "2026-w50", "kept_from": "2026-w49", "members": [{"body": "a"}]}
        removed = soup_week.prune(self.root, record)
        self.assertEqual(removed, ["2026-w48"])
        self.assertFalse((self.root / "2026-w48" / "soup").exists())
        self.assertTrue((self.root / "2026-w49" / "soup" / "model.safetensors").exists())
        # records, the answer cache and a soup being saved are never touched
        self.assertTrue((self.root / "2026-w48" / "record.json").exists())
        self.assertTrue((self.root / "tmp" / "keep-2026-w51").exists())
        self.assertTrue((self.root / "cache").exists())

    def test_a_new_soup_keeps_its_own_week_and_drops_the_rest(self):
        (self.root / "2026-w50" / "soup").mkdir()
        record = {"week_id": "2026-w50", "members": [{"body": "a"}]}
        self.assertEqual(soup_week.prune(self.root, record), ["2026-w48", "2026-w49"])
        self.assertTrue((self.root / "2026-w50" / "soup").exists())

    def test_nothing_goes_when_the_week_has_no_soup_or_its_folder_is_missing(self):
        self.assertEqual(soup_week.prune(self.root, {"week_id": "2026-w50", "members": []}), [])
        record = {"week_id": "2026-w51", "members": [{"body": "a"}]}  # w51/soup not saved
        self.assertEqual(soup_week.prune(self.root, record), [])
        self.assertTrue((self.root / "2026-w48" / "soup").exists())


class FakeCache:
    def __init__(self):
        self.rows = {}

    def get(self, key, ids):
        return {i: self.rows[key][i] for i in ids if i in self.rows.get(key, {})}


class RunWeekTest(unittest.TestCase):
    """The judge grades one missing model at a time and decides once everything is cached."""

    SCORES = {("release",): 30.0, ("a", "b"): 41.0, ("a",): 40.0, ("b",): 39.0}

    def run_week(self, *, chunk=2, stop=lambda: False, known_keys=None):
        cases = [{"id": f"i{n}"} for n in range(3)]
        cache, graded = FakeCache(), []
        by_key = {soup_week.soup_key(m, "s"): v for m, v in self.SCORES.items()}

        def grade(key, members):  # a chunk of the items the model has no answer for yet
            graded.append((key, members))
            have = cache.rows.setdefault(key, {})
            for case in [c for c in cases if c["id"] not in have][:chunk]:
                have[case["id"]] = {"id": case["id"], "key": key}

        record = soup_week.run_week(
            "2026-w48",
            private(["a", "b"], {"a": 40.0, "b": 39.0}),
            KNOWN,
            None,
            cases,
            cache,
            scope="s",
            score=lambda cases, rows: by_key[rows[0]["key"]],
            bar=0.5,
            grade=grade,
            stop=stop,
        )
        return record, graded

    def test_every_needed_model_is_graded_in_chunks_then_the_week_is_decided(self):
        record, graded = self.run_week()
        self.assertTrue(record["passed"])
        self.assertEqual([m["body_sha256"] for m in record["members"]], ["a", "b"])
        self.assertEqual(record["current_score"], 30.0)
        order = [members for _, members in graded]
        self.assertEqual(order[:2], [("release",), ("release",)])  # 3 items in chunks of 2
        self.assertEqual(sorted(set(order)), [("a",), ("a", "b"), ("b",), ("release",)])
        self.assertEqual(len(order), 8)

    def test_it_stops_between_models_when_asked_and_decides_nothing(self):
        calls = iter([False, False, True])
        record, graded = self.run_week(stop=lambda: next(calls))
        self.assertIsNone(record)
        self.assertEqual(len(graded), 2)

    def test_a_grading_that_makes_no_progress_is_an_error_not_a_loop(self):
        with self.assertRaises(RuntimeError):
            self.run_week(chunk=0)


class WeekReportTest(unittest.TestCase):
    """The week's private sealed-set report (ZIL-202), from cached answers only."""

    SCORES = {("release",): 46.0, ("a", "b"): 63.7, ("x", "y"): 61.6, ("a",): 62.0, ("b",): 55.0, ("x",): 60.0}  # fmt: skip

    def report(self, *, weekly=True, soup="8" * 64, graded=None, solo=None):
        cases = [{"id": f"i{n}"} for n in range(3)]
        cache = FakeCache()
        for members in graded or self.SCORES:
            key = soup_week.soup_key(members, "s")
            cache.rows[key] = {c["id"]: {"id": c["id"], "members": members} for c in cases}
        record = {"week_id": "2026-w49", "round_id": "d3-mini-2026-11-30", "soup_sha256": "8" * 64,
                  "members": [{"body_sha256": "a"}, {"body_sha256": "b"}]}  # fmt: skip
        last = {"week_id": "2026-w48", "members": [{"body_sha256": "x"}, {"body_sha256": "y"}]}
        nightly = {**private(["a", "b"], solo or {"a": 62.5, "b": 55.5, "y": 58.0}),
                   "soup_sha256": soup, "soup_score": 63.1}  # fmt: skip

        def score(cases, rows):
            return self.SCORES[rows[0]["members"]]

        def paired(rows_a, rows_b):
            a, b = score(cases, rows_a), score(cases, rows_b)
            return {
                "a": a,
                "b": b,
                "difference": b - a,
                "sd": 0.1,
                "without": {"f1": 0.5, "f2": b - a},
            }

        return soup_week.week_report(record, last if weekly else None, nightly, cases, cache,
                                     scope="s", score=score, paired=paired)  # fmt: skip

    def test_the_soup_is_compared_with_last_weeks_soup_stock_and_the_best_graded_body(self):
        report = self.report()
        self.assertEqual(report["score"], 63.7)
        rows = [
            (c["against"], c["members"], round(c["difference"], 6)) for c in report["comparisons"]
        ]
        self.assertEqual(
            rows,
            [
                ("last week", ["x", "y"], 2.1),
                ("stock", ["release"], 17.7),
                ("best single body", ["a"], 1.7),
            ],
        )

    def test_each_comparison_names_the_family_that_moves_it_most(self):
        comparison = self.report()["comparisons"][0]
        self.assertEqual(comparison["family"], {"name": "f1", "difference_without": 0.5})
        self.assertNotIn("without", comparison)

    def test_the_first_week_has_no_last_week_comparison(self):
        self.assertEqual([c["against"] for c in self.report(weekly=False)["comparisons"]],
                         ["stock", "best single body"])  # fmt: skip

    def test_a_body_not_fully_graded_is_not_the_best_body(self):
        graded = [m for m in self.SCORES if m != ("a",)]
        best = self.report(graded=graded)["comparisons"][-1]
        self.assertEqual((best["against"], best["members"]), ("best single body", ["b"]))

    def test_without_any_graded_body_there_is_no_body_comparison(self):
        graded = [("release",), ("a", "b"), ("x", "y")]
        self.assertEqual([c["against"] for c in self.report(graded=graded)["comparisons"]],
                         ["last week", "stock"])  # fmt: skip

    def test_the_nightly_score_is_shown_only_when_the_week_kept_the_rounds_soup(self):
        nightly = self.report()["nightly"]
        self.assertEqual((nightly["nightly"], nightly["sealed"]), (63.1, 63.7))
        self.assertAlmostEqual(nightly["gap"], 0.6)
        self.assertIsNone(self.report(soup="9" * 64)["nightly"])

    def test_a_week_without_a_soup_has_no_report(self):
        report = soup_week.week_report({"members": []}, None, {}, [], FakeCache(), scope="s",
                                       score=None, paired=None)  # fmt: skip
        self.assertIsNone(report)


class BaseKeyTest(unittest.TestCase):
    def test_a_kept_copy_of_an_admission_soup_has_its_own_key_and_folder(self):
        copy = "admission-" + "c" * 32
        other = "admission-" + "c" * 31 + "d"
        self.assertNotEqual(soup_week.soup_key((copy,), "s"), soup_week.soup_key((other,), "s"))
        self.assertTrue(soup_week.soup_key((copy,), "s").startswith("soup-"))
        got = soup_week.sources((copy,), "/state", "/chassis", rename=lambda folder: "r")
        self.assertEqual([(str(f), r) for f, r in got], [("/state/admission/" + "c" * 32, None)])


class SourcesTest(unittest.TestCase):
    def test_the_release_is_the_chassis_and_a_body_is_its_folder_with_its_rename(self):
        got = soup_week.sources(
            ("b1", "release"), "/state", "/chassis", rename=lambda folder: f"r:{folder.name}"
        )
        self.assertEqual(
            [(str(folder), rename) for folder, rename in got],
            [("/state/bodies/b1", "r:b1"), ("/chassis", None)],
        )


class WindowTest(unittest.TestCase):
    def test_the_judge_gives_way_at_its_utc_stop_time(self):
        self.assertTrue(soup_week.past("23:30", now=(23, 30)))
        self.assertFalse(soup_week.past("23:30", now=(9, 5)))
        self.assertFalse(soup_week.past(None, now=(23, 59)))


class WeekOfTest(unittest.TestCase):
    def test_the_week_is_named_after_its_monday_round(self):
        self.assertEqual(soup_week.week_of("2026-11-16"), ("2026-w47", "2026-11-16"))
        self.assertEqual(soup_week.week_of("2026-11-22"), ("2026-w47", "2026-11-16"))
        self.assertEqual(soup_week.week_of("2026-11-23"), ("2026-w48", "2026-11-23"))
        self.assertEqual(soup_week.week_of("2027-01-01"), ("2026-w53", "2026-12-28"))


class WeeksSettingTest(unittest.TestCase):
    def test_no_setting_means_no_weekly_judge(self):
        self.assertEqual(soup_week.weeks({}, "/v"), {})

    def test_a_pool_names_its_sealed_set_and_pass_bar(self):
        config = {"soup_weeks": {"d3-mini": {"sealed": "sealed/set.jsonl", "bar": 0.5}}}
        self.assertEqual(
            soup_week.weeks(config, "/v"),
            {"d3-mini": {"sealed": str(Path("/v/sealed/set.jsonl").resolve()), "bar": 0.5}},
        )

    def test_a_pool_may_name_the_repo_its_weekly_soup_is_published_to(self):
        entry = {"sealed": "s.jsonl", "bar": 0.5, "publish": "zils-ai/z3-mini-weekly"}
        got = soup_week.weeks({"soup_weeks": {"d3-mini": entry}}, "/v")["d3-mini"]
        self.assertEqual(got["publish"], "zils-ai/z3-mini-weekly")
        for repo in ("", "no-slash", 3, None):
            with self.subTest(repo=repo), self.assertRaises(ValueError):
                soup_week.weeks({"soup_weeks": {"d3-mini": {**entry, "publish": repo}}}, "/v")

    def test_anything_else_is_refused(self):
        for value in (
            [],
            {"d3-mini": {"sealed": "s.jsonl"}},
            {"d3-mini": {"sealed": "s.jsonl", "bar": -1}},
            {"d3-mini": {"sealed": "", "bar": 0.5}},
            {"d3-mini": {"sealed": "s.jsonl", "bar": 0.5, "weekday": 2}},
        ):
            with self.assertRaises(ValueError):
                soup_week.weeks({"soup_weeks": value}, "/v")


class EpochTest(unittest.TestCase):
    """The validator's pass starts Monday's judge once the Monday round is in, and only then."""

    POOL, MONDAY = "d3-mini", "d3-mini-2026-11-16"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.config = {"soup_weeks": {self.POOL: {"sealed": "sealed.jsonl", "bar": 0.5}}}
        self.started = []
        self.finish(self.POOL, self.MONDAY)

    def state(self, pool):
        return self.directory / "base-pools" / pool / "soup"

    def finish(self, pool, round_id):
        """A finished nightly round: its request, the pool's decision and the ledger line."""
        state = self.state(pool)
        state.mkdir(parents=True, exist_ok=True)
        nightly = {"round_id": round_id, "config": {"pool_id": pool}, "state_dir": str(state),
                   "runner": {"device": "cpu", "poll": 1, "runtime_python": "python"}}  # fmt: skip
        (state / f"request-{round_id}.json").write_text(json.dumps(nightly))
        (state / "decision.json").write_text(json.dumps({"round_id": round_id}))
        with (state / "uses.jsonl").open("a") as ledger:
            ledger.write(json.dumps({"round": round_id}) + "\n")

    def job(self, path, **job):
        me = os.getpid()  # a process that is certainly running: this one
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pid": me, "pid_started": soup_pool._started(me), **job}))

    def epoch(self, start=None):
        def record(pool, path):
            self.started.append((pool, path))
            return None

        return soup_week.epoch(self.config, self.directory, start=start or record)

    def test_the_judge_starts_on_the_monday_round_with_a_request_pinned_to_it(self):
        summary = self.epoch()
        self.assertEqual(summary, {self.POOL: {"week_id": "2026-w47", "started": True}})
        ((pool, path),) = self.started
        self.assertEqual(pool, self.POOL)
        self.assertEqual(path, self.state(self.POOL) / "weeks" / "request-2026-w47.json")
        request = json.loads(path.read_text())
        self.assertEqual(
            (request["week_id"], request["round_id"], request["bar"]),
            ("2026-w47", self.MONDAY, 0.5),
        )
        self.assertEqual(request["sealed"], str((self.directory / "sealed.jsonl").resolve()))
        self.assertEqual(request["runner"]["runtime_python"], "python")
        job = json.loads((self.state(self.POOL) / "weeks" / "job.json").read_text())
        self.assertEqual((job["week_id"], job["starts"]), ("2026-w47", 1))

    def test_a_recorded_week_is_not_judged_again(self):
        record = self.state(self.POOL) / "weeks" / "2026-w47" / "record.json"
        record.parent.mkdir(parents=True)
        record.write_text("{}")
        self.assertEqual(self.epoch(), {self.POOL: {"week_id": "2026-w47", "recorded": True}})
        self.assertEqual(self.started, [])

    def recorded_week(self, publish="zils-ai/z3-mini-weekly"):
        """The Monday week is judged; its record has a soup and the setting names a repo."""
        if publish:
            self.config["soup_weeks"][self.POOL]["publish"] = publish
        weeks = self.state(self.POOL) / "weeks"
        (weeks / "2026-w47").mkdir(parents=True)
        (weeks / "2026-w47" / "record.json").write_text(json.dumps({"members": [{"a": 1}]}))
        (weeks / "request-2026-w47.json").write_text(json.dumps({"week_id": "2026-w47"}))
        (weeks / "job.json").write_text(json.dumps({"week_id": "2026-w47", "starts": 1}))
        return weeks

    def test_an_unpublished_week_is_started_again_to_publish_it(self):
        weeks = self.recorded_week()
        summary = self.epoch()[self.POOL]
        self.assertEqual(summary, {"week_id": "2026-w47", "recorded": True, "publishing": True})
        self.assertEqual(self.started, [(self.POOL, weeks / "request-2026-w47.json")])
        request = json.loads((weeks / "request-2026-w47.json").read_text())
        self.assertEqual(request["publish"], "zils-ai/z3-mini-weekly")

    def test_a_published_week_or_no_repo_starts_nothing(self):
        weeks = self.recorded_week()
        (weeks / "2026-w47" / "published.json").write_text("{}")
        self.assertEqual(self.epoch()[self.POOL], {"week_id": "2026-w47", "recorded": True})
        self.config["soup_weeks"][self.POOL].pop("publish")
        (weeks / "2026-w47" / "published.json").unlink()
        self.assertEqual(self.epoch()[self.POOL], {"week_id": "2026-w47", "recorded": True})
        self.assertEqual(self.started, [])

    def test_publishing_waits_for_a_nightly_round_and_gives_up_after_its_tries(self):
        self.recorded_week()
        self.job(self.state("d3-lite") / "job.json", round_id="d3-lite-2026-11-17")
        self.assertIn("waiting", self.epoch()[self.POOL])
        (self.state("d3-lite") / "job.json").unlink()
        for _ in range(soup_week.MAX_STARTS):
            self.epoch()
        self.assertEqual(len(self.started), soup_week.MAX_STARTS)
        self.assertIn("not published", self.epoch()[self.POOL]["error"])

    def test_no_setting_starts_nothing(self):
        self.config = {}
        self.assertEqual(self.epoch(), {})
        self.assertEqual(self.started, [])

    def test_a_later_round_means_the_week_was_missed_and_last_weeks_soup_stays(self):
        self.finish(self.POOL, "d3-mini-2026-11-17")
        summary = self.epoch()
        self.assertIn("missed", summary[self.POOL])
        self.assertEqual(self.started, [])

    def test_a_round_whose_ledger_line_is_not_written_yet_is_not_judged(self):
        (self.state(self.POOL) / "uses.jsonl").write_text("")
        self.assertIn("waiting", self.epoch()[self.POOL])
        self.assertEqual(self.started, [])

    def test_a_running_judge_is_only_reported(self):
        self.job(self.state(self.POOL) / "weeks" / "job.json", week_id="2026-w47", starts=1)
        self.assertEqual(self.epoch()[self.POOL], {"week_id": "2026-w47", "running": True})
        self.assertEqual(self.started, [])

    def test_the_judge_waits_while_a_nightly_round_runs(self):
        self.job(self.state("d3-lite") / "job.json", round_id="d3-lite-2026-11-17")
        self.assertIn("waiting", self.epoch()[self.POOL])
        self.assertEqual(self.started, [])

    def test_the_judge_waits_for_another_pools_judge(self):
        self.job(self.state("d3-lite") / "weeks" / "job.json", week_id="2026-w47", starts=1)
        self.assertIn("waiting", self.epoch()[self.POOL])
        self.assertEqual(self.started, [])

    def test_a_judge_that_gave_way_is_started_again_up_to_a_limit(self):
        for starts in range(1, soup_week.MAX_STARTS + 1):
            self.epoch()
            self.assertEqual(len(self.started), starts)
        summary = self.epoch()
        self.assertIn("skipped", summary[self.POOL]["error"])
        self.assertEqual(len(self.started), soup_week.MAX_STARTS)

    def test_a_failure_is_reported_and_never_raised(self):
        def broken(pool, path):
            raise OSError("no such python")

        self.assertIn("OSError", self.epoch(start=broken)[self.POOL]["error"])
        self.config = {"soup_weeks": {self.POOL: {"sealed": "s.jsonl"}}}
        self.assertIn("ValueError", self.epoch()["error"])


class PublicWeekTest(unittest.TestCase):
    RECORD = {
        "week_id": "2026-w47", "round_id": "d3-mini-2026-11-16", "passed": True,
        "candidate": ["a"], "score": 58.05, "current_score": 46.6, "trace": [{"try": ["a"]}],
        "members": [{"hotkey": "hk-a", "body_sha256": "a", "rate": 1.0, "contribution": 0.66,
                     "seat_weight": 0.16}],
        "soup_sha256": "f" * 64, "temperature": 1.17, "gated": {}, "scope": "secret-scope",
        "sealed_sha256": "s" * 64, "items": 25008, "pool_id": "d3-mini",
    }  # fmt: skip

    def test_only_the_soup_and_its_seats_are_public(self):
        public = soup_week.public_week(self.RECORD)
        self.assertEqual(
            public,
            {"week_id": "2026-w47", "round_id": "d3-mini-2026-11-16", "soup_sha256": "f" * 64,
             "kept_from": None,
             "members": [{"hotkey": "hk-a", "body_sha256": "a", "rate": 1.0, "seat_weight": 0.16,
                          "contribution": 0.5}]},
        )  # fmt: skip

    def test_a_contribution_under_the_seat_bar_never_shows_at_the_bar(self):
        member = {**self.RECORD["members"][0], "contribution": 0.3876, "seat_weight": 0.0}
        public = soup_week.public_week({**self.RECORD, "members": [member]})
        self.assertEqual(public["members"][0]["contribution"], 0.0)

    def attach(self, record, now):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "base-pools" / "d3-mini" / "soup" / "weeks"
            if record is not None:
                root.mkdir(parents=True)
                (root / "week.json").write_text(json.dumps(record))
            config = {"soup_weeks": {"d3-mini": {"sealed": "s.jsonl", "bar": 0.5}}}
            return soup_week.attach(config, tmp, "d3-mini", {"pool_id": "d3-mini"}, now=now)

    def test_the_current_week_is_attached_to_the_nightly_decision_for_pay(self):
        monday = datetime.datetime(2026, 11, 16, 18, tzinfo=datetime.UTC).timestamp()
        got = self.attach(self.RECORD, monday + 6 * 86400)
        self.assertEqual(got["week"], soup_week.public_week(self.RECORD))

    def test_before_the_first_week_the_nightly_rules_stand(self):
        self.assertEqual(self.attach(None, 0), {"pool_id": "d3-mini"})

    def test_a_week_left_too_long_seats_nobody(self):
        monday = datetime.datetime(2026, 11, 16, tzinfo=datetime.UTC).timestamp()
        got = self.attach(self.RECORD, monday + (soup_week.MAX_WEEK_DAYS + 1) * 86400)
        self.assertEqual(got["week"]["members"], [])

    def test_a_pool_without_a_weekly_judge_is_untouched(self):
        decision = {"pool_id": "d3-lite"}
        self.assertIs(soup_week.attach({}, "/v", "d3-lite", decision, now=0), decision)


class ClosedSeatsTest(unittest.TestCase):
    """A seated body must stay public for its week (ZIL-205): each nightly round checks."""

    WEEK = {"week_id": "2026-w47", "members": [
        {"hotkey": "hk-a", "body_sha256": "a", "seat_weight": 0.16},
        {"hotkey": "hk-b", "body_sha256": "b", "seat_weight": 0.16},
        {"hotkey": "hk-h", "body_sha256": "h", "seat_weight": 0.0},
    ]}  # fmt: skip
    BODIES = {m: {"repo": f"miner/{m}", "revision": "r" * 40} for m in "abh"}

    def listed(self, gone=(), error=None):
        asked = []

        def check(repo, revision):
            asked.append(repo)
            name = repo.split("/")[1]
            if name in gone:
                raise error or urllib.error.HTTPError(repo, 404, "Not Found", None, None)
            return {}

        return check, asked

    def test_a_seated_body_that_cannot_be_listed_loses_its_seat(self):
        check, asked = self.listed(gone="a")
        got = soup_week.closed_seats(self.WEEK, self.BODIES, check, None)
        self.assertEqual(got, {"week_id": "2026-w47", "bodies": ["a"]})
        self.assertEqual(asked, ["miner/a", "miner/b"])  # an unpaid seat is not checked

    def test_private_or_gone_both_count(self):
        for error in (
            urllib.error.HTTPError("u", 401, "Unauthorized", None, None),
            ValueError("revision is not a commit of this repo"),
        ):
            check, _ = self.listed(gone="b", error=error)
            got = soup_week.closed_seats(self.WEEK, self.BODIES, check, None)
            self.assertEqual(got["bodies"], ["b"])

    def test_a_network_failure_keeps_the_seat(self):
        for error in (
            urllib.error.URLError("timed out"),
            urllib.error.HTTPError("u", 503, "Unavailable", None, None),
        ):
            check, _ = self.listed(gone="a", error=error)
            got = soup_week.closed_seats(self.WEEK, self.BODIES, check, None)
            self.assertEqual(got["bodies"], [])

    def test_a_closed_seat_stays_closed_for_the_week_and_a_new_week_starts_clean(self):
        check, asked = self.listed()
        before = {"week_id": "2026-w47", "bodies": ["a"]}
        self.assertEqual(
            soup_week.closed_seats(self.WEEK, self.BODIES, check, before)["bodies"], ["a"]
        )
        self.assertEqual(asked, ["miner/b"])
        old = {"week_id": "2026-w46", "bodies": ["a"]}
        self.assertEqual(soup_week.closed_seats(self.WEEK, self.BODIES, check, old)["bodies"], [])


class FakeHub:
    """Stands in for huggingface_hub.HfApi: records each commit and tag; a commit's oid is its number."""

    def __init__(self, fail=False):
        self.commits, self.tags, self.fail = [], [], fail

    def create_commit(self, *, repo_id, operations, commit_message):
        if self.fail:
            raise OSError("the hub is unreachable")
        files = {}
        for op in operations:
            source = op.path_or_fileobj
            files[op.path_in_repo] = (
                Path(source).read_bytes() if isinstance(source, str) else source
            )
        self.commits.append({"repo": repo_id, "files": files, "message": commit_message})
        return type("CommitInfo", (), {"oid": f"{len(self.commits):040x}"})()

    def create_tag(self, *, repo_id, tag, revision, exist_ok):
        self.tags.append((repo_id, tag, revision, exist_ok))


class PublishTest(unittest.TestCase):
    """The week's soup is published for miners to train from (ZIL-206)."""

    BODIES = {
        "a": {"hotkey": "hk-a", "repo": "miner/a", "revision": "1" * 40, "house": False},
        "b": {"hotkey": "hk-b", "repo": "miner/b", "revision": "2" * 40, "house": False},
    }

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        soup = self.root / "2026-w48" / "soup"
        soup.mkdir(parents=True)
        (soup / "model.safetensors").write_bytes(b"weights")
        (soup / "config.json").write_text("{}")
        (soup / "README.md").write_text("the chassis's own card")
        self.record = {
            "week_id": "2026-w48", "round_id": "d3-mini-2026-11-23", "passed": True,
            "pool_id": "d3-mini", "soup_sha256": "f" * 64, "temperature": 1.17,
            "members": [
                {"hotkey": "hk-a", "body_sha256": "a", "rate": 1.0, "contribution": 2.0,
                 "seat_weight": 0.16},
                {"hotkey": "hk-b", "body_sha256": "b", "rate": 1.0, "contribution": 0.2,
                 "seat_weight": 0.0},
            ],
            "trace": [{"secret": True}], "score": 61.66, "scope": "secret-scope",
        }  # fmt: skip

    def publish(self, record=None, hub=None):
        hub = hub or FakeHub()
        result = soup_week.publish(
            record or self.record, self.root, "zils-ai/z3-mini-weekly", bodies=self.BODIES, api=hub
        )
        return hub, result

    def test_the_soup_is_uploaded_in_one_commit_with_its_card_and_week_file_then_tagged(self):
        hub, result = self.publish()
        ((commit,),) = [hub.commits]
        files = commit["files"]
        self.assertEqual(commit["repo"], "zils-ai/z3-mini-weekly")
        self.assertEqual(files["model.safetensors"], b"weights")
        self.assertEqual(files["config.json"], b"{}")
        card = files["README.md"].decode()
        self.assertNotIn("chassis's own card", card)
        self.assertIn("license: apache-2.0", card)
        self.assertIn("2026-w48", card)
        self.assertIn("miner/a", card)
        week = json.loads(files[soup_week.WEEK_FILE])
        self.assertEqual(week["week_id"], "2026-w48")
        self.assertEqual(week["soup_sha256"], "f" * 64)
        self.assertEqual(week["temperature"], 1.17)
        self.assertEqual(
            week["members"][0],
            {"body_sha256": "a", "hotkey": "hk-a", "repo": "miner/a", "revision": "1" * 40},
        )
        for private in ("trace", "score", "scope", "contribution", "secret"):
            self.assertNotIn(private, files[soup_week.WEEK_FILE].decode())
        self.assertEqual(hub.tags, [("zils-ai/z3-mini-weekly", "2026-w48", "0" * 39 + "1", True)])
        self.assertEqual(result, {"repo": "zils-ai/z3-mini-weekly", "tag": "2026-w48",
                                  "revision": "0" * 39 + "1"})  # fmt: skip
        saved = json.loads((self.root / "2026-w48" / "published.json").read_text())
        self.assertEqual(saved, result)

    def test_a_published_week_is_not_uploaded_again(self):
        _, first = self.publish()
        hub, again = self.publish()
        self.assertEqual(hub.commits, [])
        self.assertEqual(again, first)

    def test_a_kept_soup_is_published_again_under_the_new_week(self):
        kept = {**self.record, "week_id": "2026-w49", "passed": False, "kept_from": "2026-w48"}
        hub, result = self.publish(kept)
        (commit,) = hub.commits
        self.assertEqual(commit["files"]["model.safetensors"], b"weights")
        self.assertEqual(json.loads(commit["files"][soup_week.WEEK_FILE])["kept_from"], "2026-w48")
        self.assertEqual(result["tag"], "2026-w49")
        self.assertTrue((self.root / "2026-w49" / "published.json").exists())

    def test_a_week_without_a_soup_publishes_nothing(self):
        hub, result = self.publish({**self.record, "members": []})
        self.assertIsNone(result)
        self.assertEqual(hub.commits, [])

    def test_a_failed_upload_records_nothing_so_it_is_tried_again(self):
        with self.assertRaises(OSError):
            self.publish(hub=FakeHub(fail=True))
        self.assertFalse((self.root / "2026-w48" / "published.json").exists())
        self.assertTrue(soup_week.unpublished(self.root, self.record))

    def judged(self, token=None):
        """A validator folder whose d3-mini weeks are this test's root, with the publish token."""
        directory = self.root / "validator"
        state = directory / "base-pools" / "d3-mini" / "soup"
        (state / "weeks").mkdir(parents=True)
        (state / "pool.json").write_text(json.dumps({"bodies": self.BODIES}))
        (self.root / "2026-w48").rename(state / "weeks" / "2026-w48")
        if token is not None:
            (directory / soup_week.PUBLISH_TOKEN).write_text(token + "\n")
        return state

    def test_the_upload_uses_only_the_validators_publish_token_file(self):
        state = self.judged(token="hf_weekly")
        hub, made = FakeHub(), []

        def api(**kwargs):
            made.append(kwargs)
            return hub

        request = {"publish": "zils-ai/z3-mini-weekly"}
        with mock.patch("huggingface_hub.HfApi", api):
            soup_week._publish(request, state, state / "weeks", self.record)
        self.assertEqual(made, [{"token": "hf_weekly"}])
        self.assertEqual(len(hub.commits), 1)
        self.assertTrue((state / "weeks" / "2026-w48" / "published.json").exists())

    def test_the_upload_runs_although_the_validator_is_in_hugging_face_offline_mode(self):
        """The validator service sets HF_HUB_OFFLINE so it never downloads models; the hub then
        refuses every request, uploads included (live 3 Dec 2026: "OfflineModeIsEnabled")."""
        from huggingface_hub import constants

        state = self.judged(token="hf_weekly")
        offline = []

        class Hub(FakeHub):
            def create_commit(self, *args, **kwargs):
                offline.append(constants.is_offline_mode())
                return super().create_commit(*args, **kwargs)

            def create_tag(self, *args, **kwargs):
                offline.append(constants.is_offline_mode())
                return super().create_tag(*args, **kwargs)

        request = {"publish": "zils-ai/z3-mini-weekly"}
        with (
            mock.patch.object(constants, "HF_HUB_OFFLINE", True),
            mock.patch("huggingface_hub.HfApi", lambda **kwargs: Hub()),
        ):
            soup_week._publish(request, state, state / "weeks", self.record)
            self.assertTrue(constants.is_offline_mode())  # model loading stays offline after
        self.assertEqual(offline, [False, False])
        self.assertTrue((state / "weeks" / "2026-w48" / "published.json").exists())

    def test_without_the_token_file_nothing_is_uploaded_and_the_week_stays_unpublished(self):
        state = self.judged()
        request = {"publish": "zils-ai/z3-mini-weekly"}
        with mock.patch("huggingface_hub.HfApi") as api:
            soup_week._publish(request, state, state / "weeks", self.record)
        api.assert_not_called()
        self.assertTrue(soup_week.unpublished(state / "weeks", self.record))

    def test_only_a_week_with_a_soup_and_no_upload_is_unpublished(self):
        self.assertTrue(soup_week.unpublished(self.root, self.record))
        self.assertFalse(soup_week.unpublished(self.root, {**self.record, "members": []}))
        self.publish()
        self.assertFalse(soup_week.unpublished(self.root, self.record))


class RereadTest(unittest.TestCase):
    def test_answers_written_by_another_process_are_seen_on_the_next_read(self):
        # the grading child appends to the cache files; a PredictionCache held open would not see it
        with tempfile.TemporaryDirectory() as root:
            cache = soup_week.Reread(root)
            self.assertEqual(cache.get("k", ["i1", "i2"]), {})
            soup_grade.PredictionCache(root).put("k", [{"id": "i1"}])
            self.assertEqual(cache.get("k", ["i1", "i2"]), {"i1": {"id": "i1"}})
            soup_grade.PredictionCache(root).put("k", [{"id": "i2"}])
            self.assertEqual(sorted(cache.get("k", ["i1", "i2"])), ["i1", "i2"])


if __name__ == "__main__":
    unittest.main()
