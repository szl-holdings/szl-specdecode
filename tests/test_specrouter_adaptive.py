# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""specrouter v0.2.0 test rail — routed adaptive planning + attested receipts.

Standalone-runnable (python -B tests/test_specrouter_adaptive.py -v) and
pytest-compatible. Fail-closed: any failure exits non-zero.

Regime honesty (LAP182): acceptance here uses PARALLEL-DRAFT /
SEQUENTIAL-VERIFY semantics — the regime the repo's E[A_k] math models.
All k planned positions are drafted and PAID; the verifier accepts the
longest accepted prefix; position p counts only if every earlier position
accepted. v0.2's first bench counted independent per-position accepts,
which is a different (parallel-accept) regime and inflated deep-k numbers;
that defect is disclosed in the PR and fixed here.
"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from szl_specdecode._adaptive import AdaptiveError, adaptive_draft_length  # noqa: E402
from szl_specdecode.specrouter import DraftHead  # noqa: E402
from szl_specdecode.specrouter_adaptive import (  # noqa: E402
    GENESIS,
    RoutedDraftPlanner,
    simulate_planned,
    verify_decision_chain,
)

HEAVY = DraftHead(
    head_id="heavy-early",
    family="static-heavy",
    position_prior=[0.85, 0.80, 0.75, 0.55, 0.40, 0.30, 0.25, 0.20],
    cost_per_step=2.0,
)
LIGHT = DraftHead(
    head_id="light-late",
    family="static-light",
    position_prior=[0.50, 0.48, 0.45, 0.45, 0.42, 0.40, 0.38, 0.35],
    cost_per_step=1.0,
)

HEAVY_TRUE = [0.90, 0.88, 0.85, 0.30, 0.20, 0.15, 0.10, 0.10]
LIGHT_TRUE = [0.40, 0.40, 0.40, 0.80, 0.85, 0.88, 0.90, 0.92]


def oracle(p, hid, r):
    """Early-dominant oracle, seeded per (position, head, round): deterministic.

    Draw only happens for positions the acceptance chain REACHES
    (sequential-verify semantics)."""
    rng = random.Random(f"{p}|{hid}|{r}")
    base = HEAVY_TRUE[p] if hid == "heavy-early" else LIGHT_TRUE[p]
    return 1 if rng.random() < base else 0


class PlannerTests(unittest.TestCase):
    def test_plan_shape_and_bounds(self):
        pl = RoutedDraftPlanner([HEAVY, LIGHT])
        plan = pl.plan_round()
        self.assertTrue(pl.k_min <= plan["k"] <= pl.k_max)
        self.assertEqual(len(plan["assignment"]), pl.k_max)
        self.assertIn(plan["mode"], ("routed", "static:heavy-early", "static:light-late"))
        self.assertIsInstance(plan["explored"], bool)
        self.assertIn("a_hat", plan)
        self.assertIn("utility", plan)

    def test_adaptive_length_responds_to_regime(self):
        """High blended acceptance should plan LONGER than low acceptance."""
        hi = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0, k_min=1, k_max=8)
        lo = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=8.0, k_min=1, k_max=8)
        # identical heads; drive them apart with observation telemetry
        ks_hi, ks_lo = [], []
        for r in range(1200):
            for pl, accept, ks in (
                (hi, lambda p, h, rr: oracle(p, h, rr), ks_hi),
                (lo, lambda p, h, rr: 1 if random.Random(f"lo|{p}|{rr}").random() < 0.10 else 0, ks_lo),
            ):
                plan = pl.plan_round()
                ks.append(plan["k"])
                drafted, accepted = {}, {}
                alive = True
                for p in range(plan["k"]):
                    if not alive:
                        break
                    drafted[p] = 1
                    a = max(0, min(1, accept(p, plan["assignment"][p], r)))
                    accepted[p] = a
                    alive = a == 1
                pl.observe_round(plan, drafted, accepted)
        self.assertGreaterEqual(hi.a_hat, lo.a_hat + 0.2)
        # compare MEAN planned length over the last 50 rounds: single calls
        # can be exploration rolls, so the honest comparison is the trend.
        mean_hi = sum(ks_hi[-50:]) / 50.0
        mean_lo = sum(ks_lo[-50:]) / 50.0
        self.assertGreaterEqual(
            mean_hi, mean_lo,
            f"higher acceptance must not plan shorter (hi {mean_hi:.1f} vs lo {mean_lo:.1f})",
        )

    def test_chain_verifies_and_tamper_fails(self):
        pl = RoutedDraftPlanner([HEAVY, LIGHT])
        for r in range(10):
            plan = pl.plan_round()
            pl.observe_round(
                plan,
                {p: 1 for p in range(plan["k"])},
                {p: oracle(p, plan["assignment"][p], r) for p in range(plan["k"])},
            )
        ok, reason = verify_decision_chain(pl.decision_chain(), GENESIS)
        self.assertTrue(ok, reason)
        # tamper: flip one decision bit -> whole chain fails
        chain = pl.decision_chain()
        chain[3]["decision"]["k"] = chain[3]["decision"]["k"] + 1
        ok2, reason2 = verify_decision_chain(chain, GENESIS)
        self.assertFalse(ok2)
        self.assertIn("DIGEST_MISMATCH", reason2)
        # reorder: parent link breaks
        chain2 = pl.decision_chain()
        chain2[2], chain2[3] = chain2[3], chain2[2]
        ok3, reason3 = verify_decision_chain(chain2, GENESIS)
        self.assertFalse(ok3)

    def test_receipt_content_free_and_chain_verified(self):
        pl = RoutedDraftPlanner([HEAVY, LIGHT])
        for r in range(5):
            plan = pl.plan_round()
            pl.observe_round(
                plan,
                {p: 1 for p in range(plan["k"])},
                {p: oracle(p, plan["assignment"][p], r) for p in range(plan["k"])},
            )
        rec = pl.receipt()
        self.assertTrue(rec["chain_verified"])
        blob = repr(rec) + repr(pl.decision_chain())
        for banned in ("prompt", "token_text", "message", "completion"):
            self.assertNotIn(banned, blob, f"receipt must be content-free: {banned!r}")
        self.assertEqual(rec["spec"], "szl.specrouter.attested/0.2.0")
        self.assertEqual(rec["rounds_planned"], rec["rounds_observed"])
        self.assertGreaterEqual(rec["explored_rounds"], 0)
        self.assertIn("mode_counts", rec)

    def test_fail_closed_corrupt_telemetry_refused(self):
        pl = RoutedDraftPlanner([HEAVY, LIGHT])
        plan = pl.plan_round()
        out = pl.observe_round(plan, {0: 1, 1: 1}, {0: 5, 1: 1})
        self.assertEqual(out[0][1], "CORRUPT_TELEMETRY_REFUSED")
        self.assertIsNone(pl.a_hat, "planner-level a_hat must not ingest corrupt data")
        self.assertGreaterEqual(pl.telemetry_refusals, 1)

    def test_fail_closed_constructors_and_costs(self):
        with self.assertRaises(ValueError):
            RoutedDraftPlanner([])
        with self.assertRaises(AdaptiveError):
            RoutedDraftPlanner([HEAVY], cost_verify=-1.0)
        with self.assertRaises(AdaptiveError):
            RoutedDraftPlanner([HEAVY], k_min=0, k_max=8)
        with self.assertRaises(AdaptiveError):
            RoutedDraftPlanner([HEAVY], k_min=4, k_max=2)

    def test_integrated_chain_utility_beats_all_statics(self):
        """Routed+adaptive planner beats EVERY single-head static plan —
        prior-driven adaptive-k AND the strongest oracle-tuned fixed-k —
        under parallel-draft/sequential-verify cost accounting
        (accepted prefix tokens per total draft cost), which is exactly
        the regime the repo's E[A_k] objective models."""
        COST_VERIFY = 1.0
        ROUNDS = 1500
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=COST_VERIFY)
        m = simulate_planned(pl, oracle, rounds=ROUNDS)
        planner_utility = m["utility"]

        def chain_static(head, k0):
            acc = cost = 0.0
            for r in range(ROUNDS):
                alive = True
                for p in range(k0):
                    cost += head.cost_per_step
                    if alive:
                        a = oracle(p, head.head_id, r)
                        acc += a
                        alive = a == 1
                cost += COST_VERIFY
            return acc / cost

        best_static = 0.0
        for head in (HEAVY, LIGHT):
            a0 = sum(head.prior_at(p, 8) for p in range(8)) / 8.0
            k0 = adaptive_draft_length(a0, head.cost_per_step, COST_VERIFY, 1, 8)
            best_static = max(best_static, chain_static(head, k0))
            for k in range(1, 9):  # oracle-tuned fixed-k upper bound
                best_static = max(best_static, chain_static(head, k))
        self.assertGreater(
            planner_utility,
            best_static,
            f"routed-adaptive chain utility {planner_utility:.4f} must beat "
            f"best static {best_static:.4f} (incl. oracle-tuned fixed-k)",
        )
        self.assertEqual(m["drafted_tokens"] > 0, True)

    def test_exploration_recovers_from_estimate_lockin(self):
        """Pure-greedy argmax locks in forever on an unlucky early EWMA
        (observed live in LAP182: p1 froze at 0.614 vs truth 0.88 and k
        collapsed to 1 for 2,000 rounds). The seeded epsilon-decay
        schedule must re-sample the starved window and recover."""
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0)
        ks = []
        for r in range(400):
            plan = pl.plan_round()
            ks.append(plan["k"])
            drafted, accepted = {}, {}
            alive = True
            for p in range(plan["k"]):
                if not alive:
                    break
                drafted[p] = 1
                a = oracle(p, plan["assignment"][p], r)
                accepted[p] = a
                alive = a == 1
            pl.observe_round(plan, drafted, accepted)
        p1_heavy = pl.router.bandits[1].stats["heavy-early"]
        p1_est = p1_heavy.estimate(HEAVY.prior_at(1, 8))
        self.assertGreaterEqual(
            p1_est, 0.80,
            f"exploration must recover p1 estimate (got {p1_est:.3f} vs truth 0.88)",
        )
        self.assertGreaterEqual(
            max(ks[-30:]), 3, "planner must plan deeper than k=1-2 once estimates recover"
        )
        self.assertGreaterEqual(pl.explored_rounds, 1)

    def test_static_fallback_mode_when_uniform_family_wins(self):
        """The planner subsumes static plans: when a uniform family's
        modeled utility beats the routed one, the plan itself switches to
        that static mode (attested). Pure prior math, deterministic."""
        A = DraftHead(head_id="A", family="fam-a", position_prior=[0.50] * 8, cost_per_step=2.0)
        B = DraftHead(head_id="B", family="fam-b", position_prior=[0.34] * 8, cost_per_step=1.0)
        pl = RoutedDraftPlanner([A, B], cost_verify=1.0)
        plan = pl.plan_round()
        self.assertEqual(
            plan["mode"], "static:B",
            f"uniform cheap family must win on priors here (got {plan['mode']})",
        )
        self.assertEqual(plan["assignment"][0], "B")
        rec = pl.receipt()
        self.assertIn("static:B", rec["mode_counts"])


if __name__ == "__main__":
    unittest.main()
