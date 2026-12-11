# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
import unittest

from szl_specdecode.hsm_plan import (
    Aborted,
    PlanHold,
    STATUS_ABORTED,
    STATUS_PLANNED,
    aligned_candidates,
    plan_hsgd,
    plan_hsm,
    sample_legal,
)
import random


class TestAlignment(unittest.TestCase):
    def test_paper_examples(self):
        # For t=5, j=2, K=2: h0[4], h1[3], h2[2]
        c = aligned_candidates(5, 2, 2)
        self.assertEqual([x.label for x in c], ["h0[4]", "h1[3]", "h2[2]"])
        # For t=1, j=2: only h0[0] survives
        c = aligned_candidates(1, 2, 2)
        self.assertEqual([x.label for x in c], ["h0[0]"])
        # For t=2, j=2, K=2: h0[1], h1[0]
        c = aligned_candidates(2, 2, 2)
        self.assertEqual([x.label for x in c], ["h0[1]", "h1[0]"])

    def test_lag_rule(self):
        # depth-j prediction at token t allows draft depth s only at
        # index t-1-s; s > j never appears.
        c = aligned_candidates(9, 1, 3)
        self.assertEqual([x.label for x in c], ["h0[8]", "h1[7]"])
        self.assertNotIn("h2[6]", [x.label for x in c])

    def test_target_mandatory(self):
        for t in range(1, 6):
            c = aligned_candidates(t, 2, 2)
            self.assertEqual(c[0].source_kind, "target")

    def test_invalid_alignment_input(self):
        for bad in ((0, 1, 2), (1, 0, 2), (1, 1, 0), ("1", 1, 2)):
            with self.assertRaises(PlanHold):
                aligned_candidates(*bad)


class TestSampleLegal(unittest.TestCase):
    def test_records_draw_and_lag(self):
        rng = random.Random("x")
        cands = aligned_candidates(5, 2, 2)
        out = sample_legal(cands, rng, 0, "uniform", "x", 5, 2)
        src, receipt = out
        self.assertIn(src.label, [c.label for c in cands])
        self.assertEqual(receipt.purpose, "hsm_source_select")
        self.assertEqual(receipt.candidates,
                         ("h0[4]", "h1[3]", "h2[2]"))
        self.assertEqual(receipt.lag, src.lag)

    def test_aborted_on_empty(self):
        out = sample_legal((), random.Random("x"), 0, "uniform", "x", 5, 2)
        self.assertIsInstance(out, Aborted)
        self.assertEqual(out.reason, "EMPTY_LEGAL_SET")


class TestPlanHSM(unittest.TestCase):
    def request(self, **over):
        base = {"token_count": 6, "mtp_steps": 2, "seed": "lap119",
                "flavor": "uniform"}
        base.update(over)
        return base

    def test_uniform_plan_planned_and_replayable(self):
        a = plan_hsm(self.request())
        b = plan_hsm(self.request())
        self.assertEqual(a["status"], STATUS_PLANNED)
        self.assertEqual(a["plan_digest"], b["plan_digest"])
        self.assertEqual(a["schema"], "szl.specdecode.hsm-plan.v1")

    def test_every_cell_has_target_available_and_valid_selection(self):
        plan = plan_hsm(self.request())
        for cell in plan["cells"]:
            self.assertIn("h0[%d]" % (cell["token_index"] - 1),
                          cell["available"])
            self.assertIn(cell["selected"], cell["available"])
            self.assertTrue(cell["supervised_target_unchanged"])

    def test_all_draws_recorded(self):
        plan = plan_hsm(self.request())
        self.assertEqual(len(plan["draws"]), len(plan["cells"]))
        for d in plan["draws"]:
            self.assertIn(d["purpose"],
                          ("hsm_source_select", "esr_replace"))
            self.assertEqual(d["seed"], "lap119")

    def test_esr_flavor_two_draws_on_replaced_cells(self):
        plan = plan_hsm(self.request(flavor="esr", esr_probability=1.0))
        self.assertEqual(plan["flavor"], "esr")
        replaced = [c for c in plan["cells"] if c["replacement_applied"]]
        self.assertTrue(replaced)

    def test_esr_probability_validated(self):
        for bad in (0.0, 1.5, True, "0.5"):
            with self.assertRaises(PlanHold):
                plan_hsm(self.request(flavor="esr", esr_probability=bad))
        with self.assertRaises(PlanHold):
            plan_hsm(self.request(flavor="uniform",
                                  esr_probability=0.5))

    def test_seed_change_changes_plan(self):
        a = plan_hsm(self.request())
        b = plan_hsm(self.request(seed="lap119-other"))
        self.assertNotEqual(a["plan_digest"], b["plan_digest"])

    def test_fail_closed_validation(self):
        for bad in (
            {"token_count": 0},
            {"token_count": True},
            {"mtp_steps": 0},
            {"mtp_steps": 17},
            {"seed": ""},
            {"flavor": "vibes"},
            {"depths": [0]},
            {"depths": [1, 1]},
        ):
            with self.assertRaises(PlanHold):
                plan_hsm(self.request(**bad))
        with self.assertRaises(PlanHold):
            plan_hsm(self.request(extra=1))
        with self.assertRaises(PlanHold):
            plan_hsm("not-a-mapping")

    def test_honesty_fields(self):
        plan = plan_hsm(self.request())
        self.assertIs(plan["tensors_touched"], False)
        self.assertIs(plan["training_performed"], False)
        self.assertIsNone(plan["speedup_claim"])
        self.assertEqual(plan["measured_effect"], "UNAVAILABLE")
        self.assertEqual(plan["admission"], "HOLD_UNSIGNED_ADVISORY")
        self.assertIn("single-paper", plan["single_paper_evidence"])


class TestPlanHSGD(unittest.TestCase):
    def test_detach_plan_replayable_and_forward_unchanged(self):
        req = {"token_count": 5, "mtp_steps": 2, "seed": "lap119",
               "detach_probability": 0.5}
        a = plan_hsgd(req)
        b = plan_hsgd(req)
        self.assertEqual(a["status"], STATUS_PLANNED)
        self.assertEqual(a["plan_digest"], b["plan_digest"])
        for cell in a["cells"]:
            self.assertIs(cell["forward_values_unchanged"], True)
            self.assertIs(cell["loss_targets_unchanged"], True)
        self.assertTrue(all(
            d["purpose"] == "hsgd_detach" for d in a["draws"]))

    def test_probability_validated(self):
        req = {"token_count": 5, "mtp_steps": 2, "seed": "s",
               "detach_probability": 0.5}
        for bad in (0.0, 1.5, True, None, "0.5"):
            req2 = dict(req)
            req2["detach_probability"] = bad
            with self.assertRaises(PlanHold):
                plan_hsgd(req2)
        with self.assertRaises(PlanHold):
            plan_hsgd({**req, "flavor": "uniform"})


if __name__ == "__main__":
    unittest.main()
