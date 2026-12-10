# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""F1-T1/T2 tests: distribution-exact acceptance + adaptive draft length.

Standalone-runnable (python -B tests/test_adaptive.py -v) and pytest-compatible.
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from szl_specdecode._adaptive import (  # noqa: E402
    AdaptiveError,
    accept_probability,
    adaptive_draft_length,
    expected_accepted,
    residual_distribution,
    sample,
    selfcheck,
    validate_pair,
)

P = {"a": 0.5, "b": 0.3, "c": 0.2}
Q = {"a": 0.25, "b": 0.25, "c": 0.5}


class AcceptanceTests(unittest.TestCase):
    def test_accept_probability_caps_at_one(self):
        self.assertEqual(accept_probability(P, Q, "a"), 1.0)
        self.assertAlmostEqual(accept_probability(P, Q, "c"), 0.4)

    def test_support_violation_fail_closed(self):
        bad_q = {"a": 0.6, "b": 0.4}
        with self.assertRaises(AdaptiveError):
            validate_pair(P, bad_q)
        with self.assertRaises(AdaptiveError):
            accept_probability(P, bad_q, "c")

    def test_not_normalized_fail_closed(self):
        with self.assertRaises(AdaptiveError):
            validate_pair(P, {"a": 0.5, "b": 0.6, "c": 0.2})

    def test_residual_sums_to_one_and_nonnegative(self):
        r = residual_distribution(P, Q)
        self.assertAlmostEqual(sum(r.values()), 1.0)
        self.assertTrue(all(v >= 0 for v in r.values()))
        self.assertAlmostEqual(r["a"], 0.25 / 0.30, places=9)
        self.assertNotIn("c", r)

    def test_exact_marginal_seeded(self):
        rng = random.Random(2026)
        n = 20000
        counts = {"a": 0, "b": 0, "c": 0}
        for _ in range(n):
            tok, _path = sample(P, Q, rng)
            counts[tok] += 1
        for t in P:
            self.assertLessEqual(abs(counts[t] / n - P[t]), 0.02, "marginal drift for %r" % t)
        self.assertEqual(sum(counts.values()), n)

    def test_p_equals_q_all_draft(self):
        rng = random.Random(7)
        for _ in range(50):
            _tok, path = sample(P, dict(P), rng)
            self.assertEqual(path, "draft")


class AdaptiveLengthTests(unittest.TestCase):
    def test_expected_accepted_formula(self):
        self.assertAlmostEqual(expected_accepted(0.5, 3), 0.5 * (1 - 0.125) / 0.5)
        self.assertEqual(expected_accepted(1.0, 4), 4.0)
        self.assertEqual(expected_accepted(0.0, 4), 0.0)

    def test_adaptive_spot_check(self):
        k = adaptive_draft_length(0.7, 1.0, 4.0, 1, 8)
        utils = [expected_accepted(0.7, j) / (j * 1.0 + 4.0) for j in range(1, 9)]
        self.assertEqual(k, utils.index(max(utils)) + 1)
        self.assertEqual(k, 4)

    def test_monotonic_in_acceptance(self):
        prev = 0
        for a in (0.1, 0.3, 0.5, 0.7, 0.9):
            k = adaptive_draft_length(a, 1.0, 4.0, 1, 8)
            self.assertGreaterEqual(k, prev)
            prev = k

    def test_bad_inputs_fail_closed(self):
        with self.assertRaises(AdaptiveError):
            adaptive_draft_length(1.5, 1.0, 4.0)
        with self.assertRaises(AdaptiveError):
            adaptive_draft_length(0.5, 0.0, 4.0)
        with self.assertRaises(AdaptiveError):
            adaptive_draft_length(0.5, 1.0, 4.0, 3, 2)

    def test_selfcheck_ok(self):
        self.assertTrue(selfcheck()["ok"])


if __name__ == "__main__":
    unittest.main()
