from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import unittest

from tools.paired_decisions import paired_summary


def summarize(n, cells):
    return paired_summary(eligible=n, both_rejected=cells[0], newly_accepted=cells[1],
                          newly_rejected=cells[2], both_accepted=cells[3])


class PairedDecisionsTests(unittest.TestCase):
    def test_identical_margins_can_hide_changes(self):
        steady = summarize(8, [4, 0, 0, 4])
        flipped = summarize(8, [1, 3, 3, 1])
        for r in (steady, flipped):
            self.assertEqual((r["complete_before_accepted"], r["complete_after_accepted"]), (4, 4))
            self.assertEqual(r["eligible_acceptance_fraction_change_bounds"], [0, 0])
        self.assertEqual(steady["complete_fraction_changed"], 0)
        self.assertEqual(flipped["complete_fraction_changed"], .75)

    def test_asymmetric_and_missing(self):
        r = summarize(10, [2, 3, 1, 2])
        self.assertEqual((r["complete"], r["incomplete"]), (8, 2))
        self.assertEqual(r["complete_net_new_accepts"], 2)
        self.assertEqual(r["complete_acceptance_fraction_change"], .25)
        self.assertEqual(r["complete_fraction_changed"], .5)
        self.assertEqual(r["eligible_acceptance_fraction_change_bounds"], [0, .4])
        self.assertEqual(r["complete_before_acceptance_fraction"], 3/8)
        self.assertEqual(r["complete_after_acceptance_fraction"], 5/8)
        self.assertEqual(r["complete_rate_resolution"], 1/8)
        self.assertIsNone(r["incomplete_pattern"])

    def test_incomplete_patterns_must_reconcile(self):
        base = dict(eligible=10, both_rejected=2, newly_accepted=3, newly_rejected=1, both_accepted=2)
        for bad in [(1, 0, None), (1, 0, False), (1, 0, -1), (1, 0, 0)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                paired_summary(**base, before_only=bad[0], after_only=bad[1], neither_observed=bad[2])
        pattern = dict(before_only=1, after_only=0, neither_observed=1)
        self.assertEqual(paired_summary(**base, **pattern)["incomplete_pattern"], pattern)

    def test_no_complete_pairs(self):
        r = summarize(3, [0]*4)
        self.assertIsNone(r["complete_acceptance_fraction_change"])
        self.assertIsNone(r["complete_fraction_changed"])
        self.assertEqual(r["eligible_acceptance_fraction_change_bounds"], [-1, 1])

    def test_enumerated_bound_endpoints(self):
        states = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for n in (1, 2, 3):
            for obs in product([None, *states], repeat=n):
                r = summarize(n, [obs.count(s) for s in states])
                known = [s for s in obs if s is not None]
                before, after = (sum(s[i] for s in known) for i in (0, 1))
                self.assertEqual((r["complete_before_accepted"], r["complete_after_accepted"]),
                                 (before, after))
                feasible = [(after - before + sum(y-x for x, y in tail)) / n
                            for tail in product(states, repeat=obs.count(None))]
                self.assertEqual(r["eligible_acceptance_fraction_change_bounds"],
                                 [min(feasible), max(feasible)])

    def test_invalid_counts(self):
        for n, cells in [(0, [0]*4), (-2, [0]*4), (4, [-1, 0, 0, 0]), (3, [1]*4),
                         (True, [0]*4), (4, [1., 1, 1, 0]), (4, [False, 0, 0, 0])]:
            with self.subTest(n=n, cells=cells), self.assertRaises(ValueError):
                summarize(n, cells)

    def test_cli(self):
        tool = Path(__file__).resolve().parents[1] / "tools" / "paired_decisions.py"
        cmd = [sys.executable, "-B", str(tool), "--both-rejected", "2", "--newly-accepted", "3",
               "--newly-rejected", "1", "--both-accepted", "2", "--eligible"]
        for n, code in [("10", 0), ("7", 2)]:
            r = subprocess.run(cmd + [n], capture_output=True, text=True)
            self.assertEqual(r.returncode, code)
            if code:
                self.assertEqual(r.stdout, "")
            else:
                self.assertEqual(json.loads(r.stdout), summarize(10, [2, 3, 1, 2]))
        unsupported = subprocess.run(cmd + ["10", "--independent-trials"], capture_output=True, text=True)
        self.assertEqual(unsupported.returncode, 2)
        self.assertEqual(unsupported.stdout, "")

    def test_documented_cli_with_missing_pattern(self):
        tool = Path(__file__).resolve().parents[1] / "tools" / "paired_decisions.py"
        cmd = [sys.executable, "-B", str(tool), "--eligible", "10", "--both-rejected", "2",
               "--newly-accepted", "3", "--newly-rejected", "1", "--both-accepted", "2",
               "--before-only", "1", "--after-only", "0"]
        for tail, code in [(["--neither-observed", "1"], 0), ([], 2), (["--neither-observed", "2"], 2)]:
            proc = subprocess.run(cmd + tail, capture_output=True, text=True)
            self.assertEqual(proc.returncode, code)
            if code:
                self.assertEqual(proc.stdout, "")
            else:
                r = json.loads(proc.stdout)
                self.assertEqual(r["incomplete_pattern"], {"before_only": 1, "after_only": 0, "neither_observed": 1})
                self.assertEqual(r["complete_acceptance_fraction_change"], .25)


if __name__ == "__main__":
    unittest.main()
