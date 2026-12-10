# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
import unittest

from szl_specdecode.route_plan import (
    POLICIES,
    ROUTES,
    RouteHold,
    plan_position_route,
)


class TestPaperSplit(unittest.TestCase):
    def request(self, **over):
        base = {"token_count": 5, "mtp_steps": 3, "seed": "lap120",
                "policy": "paper_split", "split_point": 1,
                "detach_probability": 0.5}
        base.update(over)
        return base

    def test_split_routes_early_hsgd_tail_hsm(self):
        plan = plan_position_route(self.request())
        self.assertEqual(plan["status"], "PLANNED")
        self.assertEqual(plan["schema"], "szl.specdecode.route-plan.v1")
        self.assertEqual(plan["routes_by_depth"],
                         {"1": "hsgd_detach", "2": "hsm_mix",
                          "3": "hsm_mix"})
        for dp in plan["depth_plans"]:
            if dp["depth"] <= 1:
                self.assertEqual(dp["route"], "hsgd_detach")
                self.assertEqual(dp["sub_plan_kind"], "hsgd")
            else:
                self.assertEqual(dp["route"], "hsm_mix")
                self.assertEqual(dp["sub_plan_kind"], "hsm")

    def test_upper_boundary_split_point_valid(self):
        plan = plan_position_route(self.request(split_point=2))
        self.assertEqual(plan["routes_by_depth"],
                         {"1": "hsgd_detach", "2": "hsgd_detach",
                          "3": "hsm_mix"})

    def test_split_fail_closed(self):
        for bad in (
            {"split_point": 0},
            {"split_point": 3},
            {"split_point": True},
            {"split_point": None},
            {"split_point": 1.0},
            {"split_point": "1"},
            {"mtp_steps": 1},
            {"p_hsm": 0.5},
        ):
            with self.assertRaises(RouteHold):
                plan_position_route(self.request(**bad))
        with self.assertRaises(RouteHold):
            plan_position_route(self.request(extra=1))
        with self.assertRaises(RouteHold):
            plan_position_route("not-a-mapping")

    def test_receipts_bound_to_child_digest_in_depth_order(self):
        plan = plan_position_route(self.request())
        self.assertEqual(len(plan["route_receipts"]), 3)
        depths = [r["depth"] for r in plan["route_receipts"]]
        self.assertEqual(depths, [1, 2, 3])
        by_depth = {dp["depth"]: dp for dp in plan["depth_plans"]}
        for r in plan["route_receipts"]:
            self.assertEqual(r["policy"], "paper_split")
            self.assertEqual(r["basis"], "fixed_split")
            self.assertIn(r["selected"], ROUTES)
            self.assertEqual(tuple(r["candidates"]), ROUTES)
            self.assertEqual(r["mtp_steps"], 3)
            self.assertEqual(r["planner_version"], "route-plan/1")
            self.assertEqual(r["child_plan_digest"],
                             by_depth[r["depth"]]["sub_plan_digest"])


class TestBernoulliRoute(unittest.TestCase):
    def request(self, **over):
        base = {"token_count": 4, "mtp_steps": 4, "seed": "lap120",
                "policy": "bernoulli_route", "p_hsm": 0.5,
                "detach_probability": 0.5}
        base.update(over)
        return base

    def test_deterministic_and_replayable(self):
        a = plan_position_route(self.request())
        b = plan_position_route(self.request())
        self.assertEqual(a["plan_digest"], b["plan_digest"])
        self.assertEqual(a["routes_by_depth"], b["routes_by_depth"])

    def test_seed_change_changes_plan(self):
        a = plan_position_route(self.request())
        b = plan_position_route(self.request(seed="lap120-b"))
        self.assertNotEqual(a["plan_digest"], b["plan_digest"])

    def test_extreme_probabilities(self):
        all_hsm = plan_position_route(self.request(p_hsm=1.0))
        self.assertEqual(set(all_hsm["routes_by_depth"].values()),
                         {"hsm_mix"})
        all_hsgd = plan_position_route(self.request(p_hsm=0.0))
        self.assertEqual(set(all_hsgd["routes_by_depth"].values()),
                         {"hsgd_detach"})

    def test_receipts_recorded_per_depth(self):
        plan = plan_position_route(self.request())
        self.assertEqual(len(plan["route_receipts"]), 4)
        for r in plan["route_receipts"]:
            self.assertEqual(r["basis"], "seeded_draw")
            self.assertEqual(r["algorithm"],
                             "random.Random.random<p_hsm")
            self.assertIn(r["selected"], ROUTES)
            self.assertTrue(r["child_plan_digest"])
        depths = [r["depth"] for r in plan["route_receipts"]]
        self.assertEqual(depths, [1, 2, 3, 4])

    def test_bernoulli_fail_closed(self):
        for bad in (
            {"p_hsm": True},
            {"p_hsm": 1.5},
            {"p_hsm": -0.001},
            {"p_hsm": 1.000001},
            {"p_hsm": float("nan")},
            {"p_hsm": float("inf")},
            {"p_hsm": -float("inf")},
            {"p_hsm": None},
            {"p_hsm": "0.5"},
            {"split_point": 1},
            {"policy": "vibes"},
        ):
            with self.assertRaises(RouteHold):
                plan_position_route(self.request(**bad))

    def test_common_fail_closed(self):
        for bad in (
            {"token_count": 0},
            {"token_count": True},
            {"mtp_steps": 0},
            {"mtp_steps": True},
            {"mtp_steps": 2.0},
            {"seed": ""},
            {"detach_probability": 0.0},
            {"detach_probability": True},
            {"detach_probability": None},
            {"detach_probability": float("nan")},
        ):
            with self.assertRaises(RouteHold):
                plan_position_route(self.request(**bad))

    def test_policies_constant(self):
        self.assertEqual(POLICIES, ("paper_split", "bernoulli_route"))
        self.assertEqual(len(ROUTES), 2)


class TestChildComposition(unittest.TestCase):
    def request(self):
        return {"token_count": 3, "mtp_steps": 2, "seed": "lap120",
                "policy": "paper_split", "split_point": 1,
                "detach_probability": 0.5}

    def test_child_seeds_derived_and_distinct(self):
        plan = plan_position_route(self.request())
        seeds = [dp["child_seed"] for dp in plan["depth_plans"]]
        self.assertEqual(len(set(seeds)), 2)
        for dp in plan["depth_plans"]:
            self.assertIn(dp["child_seed"],
                          ["route|lap120|paper_split|%d|hsm_mix"
                           % dp["depth"],
                           "route|lap120|paper_split|%d|hsgd_detach"
                           % dp["depth"]])

    def test_sub_plan_composition_counts_cells(self):
        plan = plan_position_route(self.request())
        for dp in plan["depth_plans"]:
            self.assertEqual(dp["sub_plan_cells"], 3)
            self.assertTrue(dp["sub_plan_digest"])


class TestHonesty(unittest.TestCase):
    def request(self):
        return {"token_count": 3, "mtp_steps": 2, "seed": "lap120",
                "policy": "paper_split", "split_point": 1,
                "detach_probability": 0.5}

    def test_honesty_fields(self):
        plan = plan_position_route(self.request())
        self.assertIs(plan["tensors_touched"], False)
        self.assertIs(plan["training_performed"], False)
        self.assertIs(plan["paper_contains_routing"], False)
        self.assertIs(plan["paper_reports_combined_training"], True)
        self.assertIs(plan["combined_training_is_joint_not_routed"],
                      True)
        self.assertEqual(plan["routing_paper_evidence"], "NONE")
        self.assertIsNone(plan["routing_benefit"])
        self.assertIs(plan["routing_benefit_measured"], False)
        self.assertEqual(plan["measurement_status"], "NOT_RUN")
        self.assertEqual(plan["routing_validation_status"], "UNTESTED")
        self.assertIs(plan["curriculum_schedule_defined"], False)
        self.assertEqual(plan["measured_effect"], "UNAVAILABLE")
        self.assertIsNone(plan["speedup_claim"])
        self.assertEqual(plan["admission"], "HOLD_UNSIGNED_ADVISORY")
        self.assertIn("single-paper",
                      plan["position_split_evidence"])
        self.assertIn("any routing policy",
                      plan["position_split_evidence"])




class TestLap121ReviewFixes(unittest.TestCase):
    """Pins the lap121 dual-review (kimi + mistral) fixes."""

    def test_paper_split_rejects_explicit_p_hsm_none(self):
        req = {"token_count": 5, "mtp_steps": 3, "seed": "lap121",
               "policy": "paper_split", "split_point": 1,
               "detach_probability": 0.5, "p_hsm": None}
        with self.assertRaises(RouteHold) as cm:
            plan_position_route(req)
        self.assertEqual(cm.exception.args[0], "P_HSM_UNEXPECTED")

    def test_bernoulli_rejects_explicit_split_point_none(self):
        req = {"token_count": 4, "mtp_steps": 4, "seed": "lap121",
               "policy": "bernoulli_route", "p_hsm": 0.5,
               "detach_probability": 0.5, "split_point": None}
        with self.assertRaises(RouteHold) as cm:
            plan_position_route(req)
        self.assertEqual(cm.exception.args[0],
                         "SPLIT_POINT_UNEXPECTED")

    def test_seed_budget_cap(self):
        base = {"token_count": 4, "mtp_steps": 3, "seed": "x" * 220,
                "policy": "bernoulli_route", "p_hsm": 0.5,
                "detach_probability": 0.5}
        plan = plan_position_route(dict(base))
        self.assertEqual(plan["status"], "PLANNED")
        for dp in plan["depth_plans"]:
            self.assertLessEqual(len(dp["child_seed"]), 256)
        base["seed"] = "x" * 221
        with self.assertRaises(RouteHold) as cm:
            plan_position_route(base)
        self.assertEqual(cm.exception.args[0], "SEED_INVALID")

    def test_child_non_planhold_exception_translated(self):
        import szl_specdecode.route_plan as rp
        req = {"token_count": 3, "mtp_steps": 2, "seed": "lap121",
               "policy": "paper_split", "split_point": 1,
               "detach_probability": 0.5}

        def boom(_request):
            raise KeyError("unexpected child schema")

        orig = rp.plan_hsm
        rp.plan_hsm = boom
        try:
            with self.assertRaises(RouteHold) as cm:
                plan_position_route(req)
        finally:
            rp.plan_hsm = orig
        self.assertEqual(cm.exception.args[0], "CHILD_PLAN_FAILED")

if __name__ == "__main__":
    unittest.main()
