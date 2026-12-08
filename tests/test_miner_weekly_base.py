"""zils-miner weekly-base: download a pool's weekly soup and check its hash (ZIL-206)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from zils import miner, soup_week

SHA = "f" * 64


class WeeklyBaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "snapshot"
        self.folder.mkdir()
        week = {"pool_id": "d3-mini", "week_id": "2026-w51", "soup_sha256": SHA}
        (self.folder / soup_week.WEEK_FILE).write_text(json.dumps(week))
        self.downloads = []
        self.hashed = SHA

    def download(self, **kwargs):
        self.downloads.append(kwargs)
        return str(self.folder)

    def run_it(self, week=None, feed=None, feed_error=None):
        def fetch(url):
            if feed_error:
                raise feed_error
            return feed

        with mock.patch.object(miner.soup, "soup_hash", return_value=self.hashed):
            return miner.weekly_base(
                "d3-mini", week, "https://relay/v1/network/soup",
                download=self.download, fetch_feed=fetch,
            )  # fmt: skip

    def feed(self, sha=SHA, week_id="2026-w51"):
        """The hosted API's soup feed, carrying the validator's public week."""
        return {"tiers": [{"pool": "d3-mini", "week": {"week_id": week_id, "soup_sha256": sha}}]}

    def test_the_latest_week_is_main_and_matches_the_validators_week(self):
        path, checked = self.run_it(feed=self.feed())
        self.assertEqual(path, self.folder)
        self.assertEqual(self.downloads[0]["repo_id"], soup_week.WEEKLY_REPOS["d3-mini"])
        self.assertEqual(self.downloads[0]["revision"], "main")
        self.assertEqual(checked, "validator")

    def test_a_named_week_is_its_tag(self):
        self.run_it(week="2026-w51", feed=self.feed())
        self.assertEqual(self.downloads[0]["revision"], "2026-w51")

    def test_weights_that_do_not_hash_to_the_week_file_are_refused(self):
        self.hashed = "e" * 64
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.run_it(feed=self.feed())

    def test_a_week_file_the_validator_disagrees_with_is_refused(self):
        with self.assertRaisesRegex(ValueError, "validator"):
            self.run_it(feed=self.feed(sha="d" * 64))

    def test_an_older_week_or_no_feed_is_checked_against_its_week_file_only(self):
        _, checked = self.run_it(feed=self.feed(week_id="2026-w52"))
        self.assertEqual(checked, "week file")
        _, checked = self.run_it(feed_error=OSError("offline"))
        self.assertEqual(checked, "week file")
        _, checked = self.run_it(feed={"tiers": [{"pool": "d3-mini"}]})
        self.assertEqual(checked, "week file")

    def test_a_validators_own_feed_is_read_too(self):
        feed = {"kind": "soup", "pools": {"d3-mini": {"week": {"week_id": "2026-w51",
                                                               "soup_sha256": "d" * 64}}}}  # fmt: skip
        with self.assertRaisesRegex(ValueError, "validator"):
            self.run_it(feed=feed)

    def test_a_pool_without_a_weekly_repo_is_refused(self):
        with self.assertRaisesRegex(ValueError, "weekly"):
            miner.weekly_base("d3-nope", None, "u", download=self.download, fetch_feed=lambda u: {})

    def test_the_command_needs_no_wallet(self):
        with mock.patch.object(
            miner, "weekly_base", return_value=(self.folder, "validator")
        ) as run:
            miner.main(["weekly-base", "--pool", "d3-lite", "--week", "2026-w51"])
        args = run.call_args
        self.assertEqual(args.args[:2], ("d3-lite", "2026-w51"))


if __name__ == "__main__":
    unittest.main()


class WeeklyReposTest(unittest.TestCase):
    def test_every_pool_has_a_weekly_repo(self):
        self.assertEqual(
            soup_week.WEEKLY_REPOS,
            {
                "d3-lite": "zils-ai/z3-lite-weekly",
                "d3-mini": "zils-ai/z3-mini-weekly",
                "d3-flash": "zils-ai/z3-flash-weekly",
                "d3": "zils-ai/z3-weekly",
            },
        )
