# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
import unittest

from szl_specdecode.route_counterfactual import (
    CounterfactualHold,
    build_counterfactual_family,
)


def valid_request(**over):
    base = {"token_count": 4, "mtp_steps": 4, "seed": "lap120",
            "split_point": 2, "p_hsm": 0.5, "detach_probability": 0.5}
    base.update(over)
    return base


class TestFamilyStructure(unittest.TestCase):
    def test_arms_and_joint_present_all_not_run(self):
        m = build_counterfactual_family(valid_request())
        self.assertEqual(m["status"], "MANIFEST_PLANNED")
        self.assertEqual(m["schema"],
                         "szl.specdecode.route-counterfactual.v1")
        names = [a["arm"] for a in m["arms"]]
        self.assertEqual(names, ["pure_hsgd", "pure_hsm",
                                 "fixed_split", "bernoulli_seeded"])
        for a in m["arms"] + [m["paper_combined_joint"]]:
            self.assertEqual(a["result_slot"]["status"], "NOT_RUN")
            self.assertIsNone(a["result_slot"]["result"])
            self.assertTrue(a.get("plan_digest")
                            or a.get("hsm_full_plan_digest"))

    def test_matched_budgets_across_arms(self):
        m = build_counterfactual_family(valid_request())
        for a in m["arms"] + [m["paper_combined_joint"]]:
            self.assertEqual(a["token_count"], 4)
            self.assertEqual(a["mtp_steps"], 4)
            self.assertEqual(a["seed"], "lap120")

    def test_pure_arms_are_pure(self):
        m = build_counterfactual_family(valid_request())
        by = {a["arm"]: a for a in m["arms"]}
        self.assertEqual(
            set(by["pure_hsm"]["routes_by_depth"].values()), {"hsm_mix"})
        self.assertEqual(
            set(by["pure_hsgd"]["routes_by_depth"].values()),
            {"hsgd_detach"})

    def test_fixed_split_arm_matches_split_point(self):
        m = build_counterfactual_family(valid_request())
        by = {a["arm"]: a for a in m["arms"]}
        self.assertEqual(by["fixed_split"]["routes_by_depth"],
                         {"1": "hsgd_detach", "2": "hsgd_detach",
                          "3": "hsm_mix", "4": "hsm_mix"})

    def test_joint_arm_is_joint_not_routed(self):
        m = build_counterfactual_family(valid_request())
        joint = m["paper_combined_joint"]
        self.assertEqual(
            set(joint["routes_by_depth"].values()),
            {"joint_both_methods"})
        self.assertTrue(joint["hsm_full_plan_digest"])
        self.assertTrue(joint["hsgd_full_plan_digest"])

    def test_deterministic_manifest(self):
        a = build_counterfactual_family(valid_request())
        b = build_counterfactual_family(valid_request())
        self.assertEqual(a["manifest_digest"], b["manifest_digest"])

    def test_manifest_changes_with_split_point(self):
        a = build_counterfactual_family(valid_request())
        b = build_counterfactual_family(valid_request(split_point=1))
        self.assertNotEqual(a["manifest_digest"],
                            b["manifest_digest"])


class TestSensitivity(unittest.TestCase):
    def test_adjacent_split_flips_are_exact(self):
        m = build_counterfactual_family(valid_request())
        flips = m["route_sensitivity"]["split"]["adjacent_flips"]
        self.assertEqual(len(flips), 2)
        self.assertEqual(flips[0]["between_split_points"], [1, 2])
        self.assertEqual(flips[0]["flip_depths"], [2])
        self.assertEqual(flips[0]["hamming_distance"], 1)
        self.assertEqual(flips[1]["between_split_points"], [2, 3])
        self.assertEqual(flips[1]["flip_depths"], [3])
        self.assertEqual(flips[1]["hamming_distance"], 1)
        self.assertEqual(m["route_sensitivity"]["split"]
                         ["split_points_tested"], [1, 2, 3])

    def test_bernoulli_replays_three_seeds(self):
        m = build_counterfactual_family(valid_request())
        sens = m["route_sensitivity"]["bernoulli"]
        self.assertEqual(len(sens["bernoulli_replays"]), 3)
        for r in sens["bernoulli_replays"]:
            self.assertIn(r["derived_seed"],
                          ["lap120#s1", "lap120#s2", "lap120#s3"])
            self.assertTrue(r["plan_digest"])
            self.assertTrue(0 <= r["hamming_vs_base"] <= 4)
        self.assertTrue(sens["base_routes_by_depth"])

    def test_route_counts_sum_to_k(self):
        m = build_counterfactual_family(valid_request())
        for a in m["arms"]:
            routes = list(a["routes_by_depth"].values())
            counts = sum(routes.count(r)
                         for r in ("hsm_mix", "hsgd_detach"))
            self.assertEqual(counts, 4)


class TestFailClosed(unittest.TestCase):
    def test_invalid_requests(self):
        for bad in (
            {"split_point": 0},
            {"split_point": 4},
            {"split_point": True},
            {"split_point": None},
            {"mtp_steps": 1},
            {"mtp_steps": 0},
            {"p_hsm": 1.5},
            {"p_hsm": None},
            {"detach_probability": 0.0},
            {"token_count": 0},
            {"seed": ""},
            {"extra": 1},
        ):
            with self.assertRaises(CounterfactualHold):
                build_counterfactual_family(valid_request(**bad))
        with self.assertRaises(CounterfactualHold):
            build_counterfactual_family("not-a-mapping")


class TestHonesty(unittest.TestCase):
    def test_honesty_fields(self):
        m = build_counterfactual_family(valid_request())
        self.assertEqual(m["experiments_run"], 0)
        self.assertEqual(m["measurement_status"], "NOT_RUN")
        self.assertIs(m["results_all_not_run"], True)
        self.assertIs(m["metrics_symbolic_only"], True)
        self.assertIs(m["tensors_touched"], False)
        self.assertIs(m["training_performed"], False)
        self.assertIs(
            m["paper_contains_routing_or_counterfactual_manifest"],
            False)
        self.assertEqual(m["routing_paper_evidence"], "NONE")
        self.assertIsNone(m["speedup_claim"])
        self.assertEqual(m["admission"], "HOLD_UNSIGNED_ADVISORY")
        self.assertIn("no such experiment has been run",
                      m["single_paper_evidence"])




class TestLap121ReviewFixes(unittest.TestCase):
    """Pins the lap121 dual-review (kimi + mistral) fixes."""

    def test_seed_budget_leaves_suffix_room(self):
        m = build_counterfactual_family(valid_request(seed="x" * 217))
        self.assertEqual(m["status"], "MANIFEST_PLANNED")
        replays = (m["route_sensitivity"]["bernoulli"]
                   ["bernoulli_replays"])
        for r in replays:
            self.assertLessEqual(len(r["derived_seed"]), 220)
        with self.assertRaises(CounterfactualHold) as cm:
            build_counterfactual_family(
                valid_request(seed="x" * 218))
        self.assertEqual(cm.exception.args[0], "SEED_INVALID")

    def test_joint_arm_child_failure_translated(self):
        import szl_specdecode.route_counterfactual as rc
        from szl_specdecode.hsm_plan import PlanHold

        def boom(_request):
            raise PlanHold("CHILD_BROKE")

        orig = rc.plan_hsm
        rc.plan_hsm = boom
        try:
            with self.assertRaises(CounterfactualHold) as cm:
                build_counterfactual_family(valid_request())
        finally:
            rc.plan_hsm = orig
        self.assertEqual(cm.exception.args[0], "CHILD_PLAN_FAILED")

if __name__ == "__main__":
    unittest.main()
