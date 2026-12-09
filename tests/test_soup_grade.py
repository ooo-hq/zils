"""Soup grading: per-key prediction cache, case-ordered rows and the seeded screen subset."""

import tempfile
import unittest
from pathlib import Path

from tests.test_base_metrics import exam, predictions
from zils import base_metrics, soup_grade


class FakeRunner:
    """Predicts the label for every case and records how many cases each call received."""

    def __init__(self):
        self.calls = []

    def __call__(self, cases):
        self.calls.append([c["id"] for c in cases])
        return list(reversed(predictions(cases)))  # order must not matter to grade()


class PredictionCacheTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.cases = exam()
        self.cache = soup_grade.PredictionCache(self.root)

    def test_second_grade_of_same_key_runs_nothing(self):
        runner = FakeRunner()
        first = soup_grade.grade("body-a", self.cases, self.cache, runner)
        second = soup_grade.grade("body-a", self.cases, self.cache, runner)
        self.assertEqual(first, second)
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(len(runner.calls[0]), len(self.cases))
        reopened = soup_grade.PredictionCache(self.root)
        third = soup_grade.grade("body-a", self.cases, reopened, runner)
        self.assertEqual(third, first)
        self.assertEqual(len(runner.calls), 1)

    def test_partial_cache_fills_only_the_rest(self):
        runner = FakeRunner()
        soup_grade.grade("body-a", self.cases[:10], self.cache, runner)
        soup_grade.grade("body-a", self.cases, self.cache, runner)
        self.assertEqual(runner.calls[1], [c["id"] for c in self.cases[10:]])

    def test_keys_are_separate(self):
        runner = FakeRunner()
        soup_grade.grade("body-a", self.cases, self.cache, runner)
        soup_grade.grade("soup-b", self.cases, self.cache, runner)
        self.assertEqual(len(runner.calls), 2)
        self.assertEqual(self.cache.get("soup-b", ["missing"]), {})

    def test_rows_in_case_order(self):
        shuffled = self.cases[::3] + self.cases[1::3] + self.cases[2::3]
        rows = soup_grade.grade("body-a", shuffled, self.cache, FakeRunner())
        self.assertEqual([r["id"] for r in rows], [c["id"] for c in shuffled])
        self.assertEqual(soup_grade.score(self.cases, rows), 100.0)

    def test_crash_truncated_last_line_is_ignored(self):
        runner = FakeRunner()
        soup_grade.grade("body-a", self.cases[:5], self.cache, runner)
        path = next(self.root.iterdir())
        with path.open("a") as handle:
            handle.write('{"id": "' + self.cases[5]["id"] + '", "probab')
        reopened = soup_grade.PredictionCache(self.root)
        self.assertEqual(len(reopened.get("body-a", [c["id"] for c in self.cases])), 5)
        rows = soup_grade.grade("body-a", self.cases, reopened, runner)
        self.assertEqual(runner.calls[1], [c["id"] for c in self.cases[5:]])
        self.assertEqual(len(rows), len(self.cases))
        again = soup_grade.PredictionCache(self.root)
        self.assertEqual(len(again.get("body-a", [c["id"] for c in self.cases])), len(self.cases))

    def test_runner_must_answer_every_case(self):
        with self.assertRaises(ValueError):
            soup_grade.grade("body-a", self.cases, self.cache, lambda cases: [])

    def test_unsafe_key_rejected(self):
        with self.assertRaises(ValueError):
            self.cache.put("../escape", [])


class ScoreTest(unittest.TestCase):
    def test_score_matches_base_metrics(self):
        cases = exam()
        rows = predictions(cases, choose=lambda case, i: "a")
        self.assertEqual(soup_grade.score(cases, rows), base_metrics.score(cases, rows)["score"])

    def test_screen_score_is_top_choice_accuracy(self):
        cases = exam()
        rows = predictions(cases, choose=lambda case, i: "a")
        self.assertEqual(soup_grade.screen_score(cases, rows), 0.5)


class ScreenSubsetTest(unittest.TestCase):
    def setUp(self):
        self.cases = exam(labels=["a", "b"] * 40)  # 10 families x 80 cases

    def test_deterministic_and_seed_dependent(self):
        first = soup_grade.screen_subset(self.cases, b"seed-1", size=50)
        self.assertEqual(first, soup_grade.screen_subset(self.cases, b"seed-1", size=50))
        self.assertEqual(
            first, soup_grade.screen_subset(list(reversed(self.cases)), b"seed-1", size=50)
        )
        self.assertNotEqual(first, soup_grade.screen_subset(self.cases, b"seed-2", size=50))
        self.assertEqual(len(first), 50)
        self.assertEqual(len(set(first)), 50)

    def test_stratified_by_family(self):
        chosen = set(soup_grade.screen_subset(self.cases, b"seed", size=50))
        families = {}
        for case in self.cases:
            if case["id"] in chosen:
                families[case["family"]] = families.get(case["family"], 0) + 1
        self.assertEqual(sorted(families.values()), [5] * 10)

    def test_small_bank_returns_everything(self):
        chosen = soup_grade.screen_subset(self.cases[:20], b"seed", size=300)
        self.assertEqual(sorted(chosen), sorted(c["id"] for c in self.cases[:20]))


if __name__ == "__main__":
    unittest.main()


class FirstSliceTest(unittest.TestCase):
    def setUp(self):
        self.cases = exam("noul", labels=["false", "true"] * 100)  # 10 families x 200 cases

    def ids(self, fraction, seed=b"seed", **kwargs):
        return [c["id"] for c in soup_grade.first_slice(self.cases, seed, fraction, **kwargs)]

    def test_a_slice_takes_the_same_share_of_every_family_and_label(self):
        chosen = soup_grade.first_slice(self.cases, b"seed", 0.2)
        self.assertEqual(len(chosen), 400)
        counts = {}
        for case in chosen:
            key = case["family"], case["label"]
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(set(counts.values()), {20})
        self.assertEqual(len(counts), 20)

    def test_slices_of_one_seed_nest_and_keep_case_order(self):
        small, large = self.ids(0.1), self.ids(0.3)
        self.assertLess(set(small), set(large))
        order = [c["id"] for c in self.cases]
        self.assertEqual(small, [i for i in order if i in set(small)])
        self.assertEqual(small, self.ids(0.1))
        self.assertNotEqual(small, self.ids(0.1, seed=b"other"))

    def test_a_slice_never_takes_fewer_than_the_floor_from_a_label(self):
        self.assertEqual(len(self.ids(0.01)), 20 * soup_grade.SLICE_FLOOR)
        self.assertEqual(len(self.ids(0.01, floor=500)), len(self.cases))  # all there is

    def test_a_choice_family_slice_always_holds_two_labels(self):
        # One label only would leave the family without a baseline to score against.
        cases = exam("choice", labels=["a"] * 78 + ["b"] * 2)
        for seed in (b"1", b"2", b"3"):
            small = soup_grade.first_slice(cases, seed, 0.1)
            large = {c["id"] for c in soup_grade.first_slice(cases, seed, 0.3)}
            self.assertLessEqual({c["id"] for c in small}, large)
            for family in {c["family"] for c in cases}:
                labels = {c["label"] for c in small if c["family"] == family}
                self.assertEqual(labels, {"a", "b"}, (seed, family))


class PairedOverTest(unittest.TestCase):
    def test_ahead_counts_redraws_over_the_bar(self):
        cases = exam("noul", labels=["false", "true"] * 40)
        worse = predictions(cases, lambda c, i: c["label"] if i % 4 else "true", 0.9)
        better = predictions(cases, confidence=0.9)

        def ahead(over):
            got = soup_grade.paired(
                cases, worse, better, secret=b"s", resamples=50, seed=1, over=over
            )
            return got["ahead"]

        self.assertEqual(ahead(0.0), 1.0)
        self.assertEqual(ahead(1000.0), 0.0)
