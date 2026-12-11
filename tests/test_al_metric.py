# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
import unittest

from szl_specdecode.al_metric import (
    ALMetricHold,
    mean_acceptance_length_including_bonus,
)


def receipt(status, accepted, n_draft, bonus=7, emit=True):
    return {
        "status": status,
        "draft_tokens": list(range(n_draft)),
        "accepted_prefix_len": accepted,
        "bonus_token": bonus,
        "emit_bonus": emit,
    }


class TestALMetric(unittest.TestCase):
    def test_request_equal_mean_with_bonus(self):
        rows = [
            receipt("ACCEPTED_FULL", 3, 3),     # al 4
            receipt("ACCEPTED_PARTIAL", 1, 3),  # al 2
            receipt("REJECTED_ALL", 0, 3),       # al 1
        ]
        out = mean_acceptance_length_including_bonus(rows)
        self.assertEqual(out["status"], "OK")
        self.assertAlmostEqual(out["mean_al_including_bonus"], 7 / 3)
        self.assertAlmostEqual(out["mean_accepted_prefix"], 4 / 3)
        self.assertAlmostEqual(out["bonus_emission_rate"], 1.0)
        self.assertTrue(out["aggregate_valid"])
        self.assertIsNone(out["speedup_claim"])

    def test_no_bonus_when_emit_false(self):
        rows = [receipt("ACCEPTED_PARTIAL", 2, 3, bonus=None, emit=False)]
        out = mean_acceptance_length_including_bonus(rows)
        self.assertAlmostEqual(out["mean_al_including_bonus"], 2.0)
        self.assertAlmostEqual(out["bonus_emission_rate"], 0.0)

    def test_empty_is_unavailable_never_zero(self):
        out = mean_acceptance_length_including_bonus([])
        self.assertEqual(out["status"], "UNAVAILABLE")
        self.assertEqual(out["reason"], "NO_ELIGIBLE_RECEIPTS")
        self.assertIsNone(out["mean_al_including_bonus"])

    def test_strict_fails_closed_on_invalid(self):
        bad = receipt("ACCEPTED_FULL", 2, 3)  # full but accepted != len
        with self.assertRaises(ALMetricHold):
            mean_acceptance_length_including_bonus(
                [receipt("ACCEPTED_PARTIAL", 1, 3), bad], strict=True)

    def test_non_strict_never_silently_drops(self):
        bad = receipt("ACCEPTED_FULL", 2, 3)
        out = mean_acceptance_length_including_bonus(
            [receipt("ACCEPTED_PARTIAL", 1, 3), bad], strict=False)
        self.assertEqual(out["invalid_receipts"], 1)
        self.assertFalse(out["aggregate_valid"])
        self.assertAlmostEqual(out["mean_al_including_bonus"], 2.0)

    def test_status_consistency_enforced(self):
        for bad in (
            receipt("ACCEPTED_PARTIAL", 3, 3),   # partial but full length
            receipt("REJECTED_ALL", 1, 3),        # rejected but accepted
            receipt("WEIRD", 1, 3),                # unknown status
        ):
            with self.assertRaises(ALMetricHold):
                mean_acceptance_length_including_bonus([bad])

    def test_bonus_consistency_enforced(self):
        with self.assertRaises(ALMetricHold):
            mean_acceptance_length_including_bonus(
                [receipt("ACCEPTED_PARTIAL", 1, 3, bonus=None)])
        with self.assertRaises(ALMetricHold):
            mean_acceptance_length_including_bonus(
                [receipt("ACCEPTED_PARTIAL", 1, 3, emit=False, bonus=7)])

    def test_accepted_bounds_enforced(self):
        with self.assertRaises(ALMetricHold):
            mean_acceptance_length_including_bonus(
                [receipt("ACCEPTED_PARTIAL", 4, 3)])
        with self.assertRaises(ALMetricHold):
            mean_acceptance_length_including_bonus(
                [receipt("ACCEPTED_PARTIAL", True, 3)])

    def test_sequence_required(self):
        with self.assertRaises(ALMetricHold):
            mean_acceptance_length_including_bonus("nope")


if __name__ == "__main__":
    unittest.main()
