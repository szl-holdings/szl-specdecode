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

import json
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
        # v0.2.2 (kimi-v2 N3): mode attests the actual decision path —
        # eps=1.0 on round 0 makes the first plan an exploration, and its
        # mode is the explore-prefixed greedy winner, never a bare lie.
        bases = ("routed", "static:heavy-early", "static:light-late")
        self.assertTrue(
            plan["mode"] in bases or (plan["mode"].startswith("explore:") and plan["mode"][8:] in bases),
            f"mode must be a base mode or explore-prefixed base (got {plan['mode']})",
        )
        self.assertIsInstance(plan["explored"], bool)
        self.assertEqual(plan["explored"], plan["mode"].startswith("explore:"))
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
        # v0.2.3 (kimi-v3 V3-5): STRICT inequality — the docstring claims
        # the hi regime plans LONGER, and >= let an inert planner pass.
        mean_hi = sum(ks_hi[-50:]) / 50.0
        mean_lo = sum(ks_lo[-50:]) / 50.0
        self.assertGreater(
            mean_hi, mean_lo,
            f"higher acceptance must plan LONGER, not merely not-shorter (hi {mean_hi:.1f} vs lo {mean_lo:.1f})",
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
        export = pl.decision_chain()
        self.assertEqual(export["anchor"], GENESIS)
        ok, reason = verify_decision_chain(export["records"], export["anchor"])
        self.assertTrue(ok, reason)
        # tamper: flip one decision bit -> whole chain fails
        chain = export["records"]
        chain[3]["decision"]["k"] = chain[3]["decision"]["k"] + 1
        ok2, reason2 = verify_decision_chain(chain, export["anchor"])
        self.assertFalse(ok2)
        self.assertIn("DIGEST_MISMATCH", reason2)
        # reorder: parent link breaks
        chain2 = pl.decision_chain()["records"]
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
        self.assertEqual(rec["spec"], "szl.specrouter.attested/0.2.4")
        self.assertEqual(rec["rounds_planned"], rec["rounds_observed"])
        self.assertGreaterEqual(rec["explored_rounds"], 0)
        self.assertIn("mode_counts", rec)
        self.assertIn("voided_rounds", rec)  # v0.2.3 (kimi-v3 V3-3)
        self.assertIn("refusal_reason_counts", rec)  # v0.2.3 (kimi-v3 V3-1)
        self.assertEqual(rec["chain_anchor"], GENESIS)
        self.assertFalse(rec["chain_truncated"])

    def test_fail_closed_corrupt_telemetry_refused(self):
        pl = RoutedDraftPlanner([HEAVY, LIGHT])
        plan = pl.plan_round()
        out = pl.observe_round(plan, {0: 1, 1: 1}, {0: 5, 1: 1})
        self.assertEqual(out[0][1], "CORRUPT_TELEMETRY_REFUSED")
        self.assertIsNone(pl.a_hat, "planner-level a_hat must not ingest corrupt data")
        self.assertGreaterEqual(pl.telemetry_refusals, 1)

    def test_partial_corrupt_round_does_not_contaminate_a_hat(self):
        """v0.2.1 regression (LAP183 audit F2): a round where ONE cell is
        corrupt must contribute NOTHING to planner-level a_hat, even when
        the raw aggregate happens to pass the sanity check. v0.2.0 summed
        raw values, so accepted {0:2, 1:0} over drafted {0:1, 1:1} slipped
        past a_total<=d_total and set a_hat from contaminated data."""
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0, k_min=2, k_max=2)
        plan = pl.plan_round()
        out = pl.observe_round(plan, {0: 1, 1: 1}, {0: 2, 1: 0})
        self.assertEqual(out[0][1], "CORRUPT_TELEMETRY_REFUSED")
        # v0.2.2 (kimi-v2 N2): valid cells of a voided round are ok=False —
        # ok=True is reserved for router-validated ingestion.
        self.assertFalse(out[1][0], "voided-valid cells must not claim ingestion success")
        self.assertEqual(out[1][1], "VALID_BUT_ROUND_VOIDED")
        self.assertIsNone(pl.a_hat, "a partial-corrupt round must void the aggregate")
        # v0.2.3 (kimi-v3 V3-3): one refused EVENT (the corrupt cell) +
        # one VOIDED round — separate, comparable counters.
        self.assertEqual(pl.telemetry_refusals, 1)
        self.assertEqual(pl.voided_rounds, 1)
        self.assertEqual(pl.refusal_reason_counts.get("CORRUPT_TELEMETRY_REFUSED"), 1)
        # positive control: a clean round updates a_hat normally
        clean = pl.observe_round(plan, {0: 1, 1: 1}, {0: 1, 1: 0})
        self.assertTrue(all(ok for ok, _ in clean.values()))
        self.assertIsNotNone(pl.a_hat)

    def test_chain_anchor_keeps_trimmed_chain_verifiable(self):
        """v0.2.1 regression (LAP183 audit F3): past MAX_CHAIN_RECORDS
        decisions the bounded chain must STILL verify — against the
        committed anchor. v0.2.0 trimmed silently and verification broke
        (first retained record's parent != GENESIS)."""
        from szl_specdecode.specrouter_adaptive import MAX_CHAIN_RECORDS

        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0, k_min=1, k_max=2)
        for _ in range(MAX_CHAIN_RECORDS + 10):
            pl.plan_round()
        self.assertEqual(len(pl.chain), MAX_CHAIN_RECORDS)
        self.assertNotEqual(pl.chain_anchor, GENESIS)
        rec = pl.receipt()
        self.assertTrue(rec["chain_verified"], rec["chain_verify_reason"])
        self.assertTrue(rec["chain_truncated"])
        export = pl.decision_chain()
        self.assertEqual(export["anchor"], pl.chain_anchor)
        ok, reason = verify_decision_chain(export["records"], export["anchor"])
        self.assertTrue(ok, reason)
        # tamper inside the retained window still fails
        records = pl.decision_chain()["records"]
        records[0]["decision"]["k"] += 1
        ok2, reason2 = verify_decision_chain(records, export["anchor"])
        self.assertFalse(ok2)
        self.assertIn("DIGEST_MISMATCH", reason2)

    def test_malformed_telemetry_refused_never_crashes(self):
        """v0.2.1 regression (LAP183 audit F7): malformed telemetry must be
        a recorded refusal — never an exception (v0.2.0 raised TypeError on
        string counts) and never a silent drop (v0.2.0's max(0, ...) clamp
        skipped negative drafted values without recording anything).
        Whole-round void semantics (F2): any refusal voids the ENTIRE
        round — the router ingests nothing from it, so every router cell
        stays at n=0. v0.2.3 (kimi-v3 V3-3) accounting: telemetry_refusals
        counts refused EVENTS; voided_rounds counts VOIDED rounds, one
        per refused round regardless of what it carried; every refusal
        records its reason. v0.2.2 (kimi-v2 N2/N5): voided-valid cells
        report ok=False (ingestion-reserved contract); a malformed plan
        is a refusal, never a KeyError."""
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0, k_min=2, k_max=2)
        plan = pl.plan_round()
        before = pl.telemetry_refusals
        out = pl.observe_round(plan, {0: "5", 1: 1}, {0: 1, 1: 1})  # string count: refused
        self.assertEqual(pl.telemetry_refusals, before + 1)  # one refused event
        self.assertEqual(pl.voided_rounds, 1)  # one voided round
        self.assertFalse(out[0][0], "malformed drafted count must be reported refused")
        self.assertIn("MALFORMED", out[0][1])
        self.assertFalse(out[1][0], "the clean cell is voided with the round, NOT ingested")
        self.assertEqual(out[1][1], "VALID_BUT_ROUND_VOIDED")
        out = pl.observe_round(plan, {0: -1, 1: 1}, {0: 1, 1: 1})  # negative: refused, not silent
        self.assertEqual(pl.telemetry_refusals, before + 2)
        self.assertEqual(pl.voided_rounds, 2)
        out = pl.observe_round(plan, {True: 1}, {True: 1})  # bool position: refused, not p1
        self.assertEqual(pl.telemetry_refusals, before + 3)
        self.assertEqual(pl.voided_rounds, 3, "a refused round with nothing ingestable still voids once")
        self.assertNotIn(1, out, "a bool position is not reportable as key 1")
        out = pl.observe_round(plan, {0: 1}, {0: None})  # None accepted: refused
        self.assertEqual(pl.telemetry_refusals, before + 4)
        self.assertEqual(pl.voided_rounds, 4)
        self.assertIsNone(pl.a_hat)
        # kimi-v2 N2 mixed case: malformed position PLUS valid cells —
        # the valid cells are voided (ok=False), void recorded, router untouched.
        # (A string position avoids the bool/1 dict-key collision.)
        out = pl.observe_round(plan, {"x": 1, 0: 1, 1: 1}, {0: 1, 1: 1})
        self.assertEqual(pl.telemetry_refusals, before + 5)
        self.assertEqual(pl.voided_rounds, 5)
        self.assertEqual(out[0], (False, "VALID_BUT_ROUND_VOIDED"))
        self.assertEqual(out[1], (False, "VALID_BUT_ROUND_VOIDED"))
        self.assertNotIn("x", out, "a malformed position is not reportable as a key")
        self.assertIsNone(pl.a_hat)
        # kimi-v2 N5: a malformed PLAN is a recorded refusal, never a crash
        out = pl.observe_round({}, {0: 1}, {0: 1})  # no k/assignment
        self.assertEqual(out, {})
        self.assertEqual(pl.telemetry_refusals, before + 6)
        self.assertEqual(pl.refusal_reason_counts.get("PLAN_MALFORMED_REFUSED"), 1)
        out = pl.observe_round({"k": 2, "assignment": {0: "heavy-early"}}, {0: 1, 1: 1}, {0: 1, 1: 1})
        self.assertEqual(out, {0: (False, "PLAN_MALFORMED_REFUSED"), 1: (False, "PLAN_MALFORMED_REFUSED")})
        self.assertEqual(pl.telemetry_refusals, before + 7)
        out = pl.observe_round({"k": True, "assignment": {0: "heavy-early"}}, {0: 1}, {0: 1})
        self.assertEqual(pl.telemetry_refusals, before + 8)
        # kimi-v3 V3-2: plan SEMANTIC validation — unknown head and
        # out-of-bounds k are PLAN_MALFORMED, never fed to the router
        out = pl.observe_round({"k": 2, "assignment": {0: "heavy-early", 1: "ghost-head"}},
                               {0: 1, 1: 1}, {0: 1, 1: 1})
        self.assertEqual(out, {0: (False, "PLAN_MALFORMED_REFUSED"), 1: (False, "PLAN_MALFORMED_REFUSED")})
        self.assertEqual(pl.telemetry_refusals, before + 9)
        out = pl.observe_round({"k": 9, "assignment": {p: "heavy-early" for p in range(9)}},
                               {0: 1}, {0: 1})
        self.assertEqual(pl.telemetry_refusals, before + 10)
        self.assertEqual(pl.refusal_reason_counts.get("PLAN_MALFORMED_REFUSED"), 5)
        self.assertEqual(pl.voided_rounds, 10, "every refused round voids exactly once")
        # router cells untouched by any of it (whole-round void)
        for b in pl.router.bandits.values():
            for st in b.stats.values():
                self.assertEqual(st.n, 0, "malformed rounds must not ingest data")

    def test_static_fallback_uses_live_estimates_not_priors(self):
        """v0.2.1 (LAP183 audit F12): the static-fallback candidate must be
        evaluated with LIVE per-position estimates, and the fallback must
        win with mature telemetry present — not only on the zero-telemetry
        prior path covered by the pre-existing test.

        v0.2.2 (kimi-v2 N3): exploration disabled by construction
        (k_min == k_max) so the greedy selection is pinned deterministically
        — the old test asserted the mode of a plan whose k came from the
        exploration draw. Window k=4: routed pays A's cost-1.0 tail on its
        all-A incumbent assignment, static:B pays 0.5/step with a LIVE
        mature 0.7067 estimate at p0, so the fallback must win. The a_hat
        pin ((0.7067 + 3*0.34)/4 = 0.4317) fails if statics were scored on
        priors alone (0.34)."""
        A = DraftHead(head_id="A", family="fam-a", position_prior=[0.80] * 8, cost_per_step=1.0)
        B = DraftHead(head_id="B", family="fam-b", position_prior=[0.34] * 8, cost_per_step=0.5)
        pl = RoutedDraftPlanner([A, B], cost_verify=1.0, k_min=4, k_max=4)
        # mature telemetry: A is bad everywhere; B is good at p0 only.
        for _ in range(10):
            pl.router.observe_round({p: "A" for p in range(8)}, {p: 1 for p in range(8)}, {p: 0 for p in range(8)})
            pl.router.observe_round({0: "B"}, {0: 1}, {0: 1})
        self.assertGreaterEqual(pl.router.bandits[0].stats["B"].n, 10)
        plan = pl.plan_round()
        self.assertFalse(plan["explored"], "k_min == k_max disables exploration")
        self.assertEqual(
            plan["mode"], "static:B",
            f"live-estimate fallback must win here (got {plan['mode']})",
        )
        self.assertEqual(plan["assignment"][0], "B")
        expected_a_hat = (10 + 8 * 0.34) / 18  # B@p0 live posterior: (10 + 8*prior)/(10+8)
        self.assertAlmostEqual(
            plan["a_hat"], (expected_a_hat + 3 * 0.34) / 4, places=4,
            msg="static fallback must score LIVE estimates, not priors",
        )
        self.assertIn("static:B", pl.receipt()["mode_counts"])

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
        plan = None
        for _ in range(200):
            candidate = pl.plan_round()
            if not candidate["explored"]:
                plan = candidate
                break
        self.assertIsNotNone(plan, "exploration must eventually release the greedy plan")
        self.assertEqual(
            plan["mode"], "static:B",
            f"uniform cheap family must win on priors here (got {plan['mode']})",
        )
        self.assertEqual(plan["assignment"][0], "B")
        rec = pl.receipt()
        self.assertIn("static:B", rec["mode_counts"])
        self.assertTrue(all(m == "static:B" or m.startswith("explore:") for m in rec["mode_counts"]),
                        "every mode must be a true path: base or explore-prefixed")

    def test_exploration_attested_in_mode(self):
        """v0.2.2 (LAP183 kimi-v2 N3): an explored decision's mode carries
        the explore: prefix — the attested mode names the path that
        actually produced k, not the greedy winner that was overridden."""
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0)  # k_max > k_min
        first = pl.plan_round()
        self.assertTrue(first["explored"], "eps=1.0 on round 0 must explore")
        self.assertTrue(first["mode"].startswith("explore:"), first["mode"])
        self.assertTrue(pl.explored_rounds >= 1)
        self.assertIn(first["mode"], pl.receipt()["mode_counts"])

    def test_constructor_fails_closed_on_nan_inf_bool_bounds(self):
        """v0.2.2 (LAP183 kimi-v2 N4): NaN/inf cost_verify passed the old
        `cost_verify < 0` check (NaN < 0 is False) and NaN-poisoned every
        utility; bool/float k bounds passed the range check."""
        for bad_cost in (float("nan"), float("inf"), -1.0, True):
            with self.assertRaises(AdaptiveError, msg=f"cost_verify={bad_cost!r}"):
                RoutedDraftPlanner([HEAVY], cost_verify=bad_cost)
        for kw in (dict(k_min=True, k_max=8), dict(k_min=1, k_max=True),
                   dict(k_min=1.0, k_max=8), dict(k_min=1, k_max=8.0)):
            with self.assertRaises(AdaptiveError, msg=str(kw)):
                RoutedDraftPlanner([HEAVY], **kw)
        # kimi-v3 V3-4: NaN margin must fail closed at the constructor
        # boundary (NaN hysteresis comparisons are all False, silently
        # disabling challenger switching forever).
        with self.assertRaises(ValueError):
            RoutedDraftPlanner([HEAVY], margin=float("nan"))


    def test_json_roundtripped_plan_observes(self):
        """v0.2.4 (LAP183 kimi-v4b V4-1): the attested decision chain
        stores plan assignment keys as strings, so a plan recovered from
        its own JSON (`json.loads(json.dumps(plan))`) has "0"-style keys.
        v0.2.3 refused that as PLAN_MALFORMED — the chain could not
        observe its own attested plans. Canonical int or exact
        decimal-string keys must observe; bool, float-string ("01",
        "1.0", " 1"), duplicate, or non-scalar keys must still refuse."""
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0)
        plan = pl.plan_round()  # eps=1.0 on round 0: explored plan, k >= 1
        rt = json.loads(json.dumps(plan))  # assignment keys are now str
        self.assertTrue(all(isinstance(key, str) for key in rt["assignment"]))
        out = pl.observe_round(rt, {0: 1, 1: 1}, {0: 1, 1: 1})
        self.assertEqual(
            pl.telemetry_refusals, 0,
            f"a JSON-round-tripped plan must observe, not refuse: {out}",
        )
        # non-canonical / dangerous keys still fail closed
        bad = dict(plan, assignment={"01": "heavy-early"})
        pl.observe_round(bad, {0: 1}, {0: 1})
        self.assertEqual(pl.refusal_reason_counts.get("PLAN_MALFORMED_REFUSED"), 1)
        bad = dict(plan, assignment={"0": "heavy-early", 0: "light-late"})  # duplicate
        pl.observe_round(bad, {0: 1}, {0: 1})
        self.assertEqual(pl.refusal_reason_counts.get("PLAN_MALFORMED_REFUSED"), 2)
        bad = dict(plan, assignment={True: "heavy-early"})
        pl.observe_round(bad, {0: 1}, {0: 1})
        self.assertEqual(pl.refusal_reason_counts.get("PLAN_MALFORMED_REFUSED"), 3)

    def test_missing_accepted_refused_not_crash(self):
        """v0.2.4 (LAP183 kimi-v4b V4-2): a reached position missing from
        `accepted` was `.get(p, 0)`-validated then KeyErrored in the
        a_total aggregation AFTER the router had already ingested the
        clean cells. Now: MALFORMED_ACCEPTED_REFUSED, round voided, and
        NO router mutation (the KeyError happened post-router)."""
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0)
        plan = pl.plan_round()
        k = plan["k"]
        drafted = {p: 1 for p in range(k)}
        accepted = {p: 1 for p in range(k - 1)}  # last reached position missing
        out = pl.observe_round(plan, drafted, accepted)
        self.assertIn((False, "MALFORMED_ACCEPTED_REFUSED"), list(out.values()))
        self.assertEqual(pl.telemetry_refusals, 1)
        self.assertEqual(pl.voided_rounds, 1)
        self.assertIsNone(pl.a_hat, "voided round must not touch a_hat")
        for p in range(k):
            for hid in ("heavy-early", "light-late"):
                st = pl.router.bandits[p].stats[hid]
                self.assertEqual(st.n, 0, f"no ingestion at p{p}/{hid}")
        # empty accepted for a fully reached plan: every position refused
        pl2 = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0)
        plan2 = pl2.plan_round()
        out2 = pl2.observe_round(plan2, {p: 1 for p in range(plan2["k"])}, {})
        self.assertEqual(pl2.telemetry_refusals, plan2["k"])
        self.assertEqual(
            pl2.refusal_reason_counts.get("MALFORMED_ACCEPTED_REFUSED"), plan2["k"]
        )
        self.assertIsNone(pl2.a_hat)

    def test_planner_fractional_counts_refused(self):
        """v0.2.4 (LAP183 kimi-v4b V4-4): fractional token counts must be
        refused at the planner boundary too, never ingested by the
        router underneath."""
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=1.0)
        plan = pl.plan_round()
        k = plan["k"]
        drafted = {p: 1 for p in range(k)}
        accepted_frac = {p: 0.5 for p in range(k)}
        pl.observe_round(plan, drafted, accepted_frac)
        self.assertEqual(
            pl.refusal_reason_counts.get("MALFORMED_ACCEPTED_REFUSED"), k
        )
        for p in range(k):
            for hid in ("heavy-early", "light-late"):
                self.assertEqual(pl.router.bandits[p].stats[hid].n, 0)
        # and a clean integer round after the refusal ingests normally
        clean = pl.plan_round()
        pl.observe_round(clean, {0: 1}, {0: 1})
        self.assertEqual(pl.telemetry_refusals, k)  # unchanged by clean round
        self.assertIsNotNone(pl.a_hat)


if __name__ == "__main__":
    unittest.main()
