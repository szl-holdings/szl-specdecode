# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""specrouter v0.1.1 test rail — 13 fail-closed tests, no deps.

Standalone-runnable (python -B tests/test_specrouter.py -v) and pytest-compatible.
All assertions are fail-closed: any failure exits non-zero.

v0.1.1 (LAP182 repair of merged v0.1.0) adds two regression tests:
- test_zero_data_no_incumbent_flip: v0.1.0 scored route() challenges raw
  but initialization cost-adjusted, so a zero-telemetry incumbent could
  be flipped by a challenger on raw priors alone (observed live: p3
  flipped light->heavy with n=0 in both cells within 5 rounds).
- test_partial_assignment_no_phantom_refusals: v0.1.0's observe_round
  iterated range(max_draft_len), manufacturing a NO_ASSIGNMENT refusal
  for every undrafted position on every partial round (13,975 phantom
  refusals in one 2,000-round harness).
"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from szl_specdecode.specrouter import DraftHead, SpecRouter, simulate  # noqa: E402

HEAVY = DraftHead(
    head_id="heavy-early",
    family="static-heavy (HCSpec tier-1 analog: dual-layer dual-path)",
    position_prior=[0.85, 0.80, 0.75, 0.55, 0.40, 0.30, 0.25, 0.20],
    cost_per_step=2.0,
)
LIGHT = DraftHead(
    head_id="light-late",
    family="static-light (HCSpec tier-2 analog: single-layer)",
    position_prior=[0.50, 0.48, 0.45, 0.45, 0.42, 0.40, 0.38, 0.35],
    cost_per_step=1.0,
)
PARALLEL = DraftHead(
    head_id="parallel-one-shot",
    family="parallel (DART/P-EAGLE analog: single forward pass)",
    position_prior=[0.60, 0.60, 0.58, 0.52, 0.48, 0.45, 0.42, 0.40],
    cost_per_step=0.6,
)


def oracle_mixed(p, hid, r, noise=0.0, rng=None):
    """Early-dominant oracle: heavy best early, light best late.

    Draws are seeded per (position, head, round): deterministic and
    reproducible for receipts, but varied across rounds (no degenerate
    single-draw oracle).
    """
    rng = rng or random.Random(f"{p}|{hid}|{r}")
    base = {
        "heavy-early": [0.90, 0.88, 0.85, 0.30, 0.20, 0.15, 0.10, 0.10][p],
        "light-late": [0.40, 0.40, 0.40, 0.80, 0.85, 0.88, 0.90, 0.92][p],
        "parallel-one-shot": [0.55, 0.55, 0.55, 0.50, 0.48, 0.46, 0.44, 0.42][p],
    }[hid]
    if noise:
        base = min(1.0, max(0.0, base + rng.uniform(-noise, noise)))
    return 1 if rng.random() < base else 0


class SpecRouterTests(unittest.TestCase):
    def test_prior_fallback_and_registry(self):
        r = SpecRouter([HEAVY, LIGHT, PARALLEL])
        a = r.route_round()
        self.assertEqual(a[0], "heavy-early")
        self.assertEqual(len(a), 8)

    def test_converges_and_beats_static(self):
        adaptive = SpecRouter([HEAVY, LIGHT, PARALLEL])
        m = simulate(adaptive, lambda p, h, r: oracle_mixed(p, h, r), rounds=2000)
        static_heavy = SpecRouter([HEAVY])
        mh = simulate(static_heavy, lambda p, h, r: oracle_mixed(p, h, r), rounds=2000)
        static_light = SpecRouter([LIGHT])
        ml = simulate(static_light, lambda p, h, r: oracle_mixed(p, h, r), rounds=2000)
        static_par = SpecRouter([PARALLEL])
        mp = simulate(static_par, lambda p, h, r: oracle_mixed(p, h, r), rounds=2000)
        best_static = max(mh["accept_rate"], ml["accept_rate"], mp["accept_rate"])
        self.assertGreater(
            m["accept_rate"],
            best_static + 0.05,
            f"adaptive {m['accept_rate']:.3f} must beat best static {best_static:.3f} by >5pts",
        )
        inc = {p: b.incumbent for p, b in adaptive.bandits.items()}
        self.assertEqual(inc[0], "heavy-early")
        self.assertEqual(inc[7], "light-late")

    def test_regime_change_adapts(self):
        r = SpecRouter([HEAVY, LIGHT])

        def flipped(p, hid, rnd):
            if hid == "heavy-early":
                thr = [0.30, 0.28, 0.25, 0.20, 0.15, 0.12, 0.10, 0.10][p]
                return 1 if random.Random(1000 + rnd * 7 + p).random() < thr else 0
            thr = [0.85, 0.84, 0.82, 0.80, 0.78, 0.76, 0.74, 0.72][p]
            return 1 if random.Random(2000 + rnd * 7 + p).random() < thr else 0

        simulate(r, lambda p, h, rr: oracle_mixed(p, h, rr), rounds=600)
        before = {p: b.incumbent for p, b in r.bandits.items()}
        simulate(r, flipped, rounds=1500)
        after = {p: b.incumbent for p, b in r.bandits.items()}
        self.assertEqual(before[0], "heavy-early")
        self.assertEqual(after[0], "light-late", "regime flip must adapt")

    def test_fail_closed_corrupt_telemetry(self):
        r = SpecRouter([HEAVY, LIGHT])
        a = r.route_round()
        # accepted > drafted, negative, drafted=0 -> all refused
        out = r.observe_round(a, {0: 1, 1: 1, 2: 0}, {0: 5, 1: -1, 2: 0})
        self.assertEqual(out[0][1], "CORRUPT_TELEMETRY_REFUSED")
        self.assertEqual(out[1][1], "CORRUPT_TELEMETRY_REFUSED")
        self.assertEqual(out[2][1], "CORRUPT_TELEMETRY_REFUSED")
        for b in r.bandits.values():
            for st in b.stats.values():
                self.assertEqual(st.n, 0, "no cell may ingest corrupt data")
        self.assertTrue(r.refusals)
        self.assertIn("CORRUPT_TELEMETRY_REFUSED", r.refusals[0])
        # router still routes (prior fallback), never crashes
        self.assertIn(r.route_round()[0], ("heavy-early", "light-late"))

    def test_fail_closed_unknown_head(self):
        r = SpecRouter([HEAVY, LIGHT])
        out = r.observe_round({0: "ghost-head"}, {0: 1}, {0: 1})
        self.assertEqual(out[0][1], "UNKNOWN_HEAD:ghost-head")

    def test_fail_closed_constructors(self):
        for bad in ([], [HEAVY, HEAVY]):
            with self.assertRaises(ValueError):
                SpecRouter(bad)

    def test_hysteresis_no_thrash(self):
        rng = random.Random(42)
        r = SpecRouter([HEAVY, LIGHT, PARALLEL], margin=0.10)
        simulate(r, lambda p, h, rr: oracle_mixed(p, h, rr, noise=0.05, rng=rng), rounds=3000)
        total_switches = sum(len(b.switch_events) for b in r.bandits.values())
        self.assertLessEqual(
            total_switches, 3 * 8, f"hysteresis violated: {total_switches} switches over 3000 rounds"
        )

    def test_receipt_deterministic_and_content_free(self):
        r1 = SpecRouter([HEAVY, LIGHT])
        simulate(r1, lambda p, h, rr: oracle_mixed(p, h, rr), rounds=200)
        h1 = r1.receipt()["content_sha256"]
        h2 = r1.receipt()["content_sha256"]
        self.assertEqual(h1, h2, "receipt hash must be deterministic for identical state")
        blob = repr(r1.receipt())
        for banned in ("prompt", "token_text", "message", "completion"):
            self.assertNotIn(banned, blob, f"receipt must be content-free: found {banned!r}")
        self.assertEqual(r1.receipt()["spec"], "szl.specrouter/0.1.5")

    def test_update_rejected_increments_per_cell(self):
        r = SpecRouter([HEAVY, LIGHT])
        a = r.route_round()
        r.observe_round(a, {0: 1}, {0: 3})
        st = list(r.bandits[0].stats.values())
        self.assertTrue(all(s.n == 0 for s in st))
        self.assertEqual(sum(s.rejected_updates for s in st), 1)

    def test_simulate_metrics_shape(self):
        r = SpecRouter([HEAVY, LIGHT, PARALLEL])
        m = simulate(r, lambda p, h, rr: oracle_mixed(p, h, rr), rounds=50)
        self.assertGreaterEqual(m["accept_rate"], 0.0)
        self.assertLessEqual(m["accept_rate"], 1.0)
        self.assertGreater(m["accepted_tokens"], 0)

    def test_zero_data_no_incumbent_flip(self):
        """v0.1.1 regression A: with NO telemetry, incumbents must stay at
        the cost-adjusted prior-best forever. v0.1.0 flipped zero-data
        incumbents on raw prior comparisons (route/init metric mismatch)."""
        r = SpecRouter([HEAVY, LIGHT, PARALLEL])
        initial = r.route_round()
        for _ in range(50):
            after = r.route_round()
        self.assertEqual(initial, after, "zero-data routing must be stationary")
        for b in r.bandits.values():
            self.assertEqual(b.switch_events, [], "no switch may occur without telemetry")
        self.assertEqual(r.refusals, [])

    def test_partial_assignment_no_phantom_refusals(self):
        """v0.1.1 regression B: observing a partial round must not
        manufacture refusals for positions that were simply not drafted."""
        r = SpecRouter([HEAVY, LIGHT])
        out = r.observe_round({0: "heavy-early"}, {0: 1}, {0: 1})
        self.assertEqual(sorted(out.keys()), [0])
        self.assertEqual(out[0], (True, "OK"))
        self.assertEqual(r.refusals, [], "undrafted positions are not refusals")
        self.assertEqual(r.bandits[0].stats["heavy-early"].n, 1)
        # explicit None still fails closed, as do bad positions
        out2 = r.observe_round({0: None}, {0: 1}, {0: 1})
        self.assertEqual(out2[0][1], "NO_ASSIGNMENT")
        out3 = r.observe_round({99: "heavy-early"}, {99: 1}, {99: 1})
        self.assertEqual(out3[99][1], "POSITION_OUT_OF_RANGE")

    def test_scheduled_probe_routes_least_sampled_challenger(self):
        """v0.1.1 fix D: every PROBE_INTERVAL-th round, positions with
        telemetry route their least-sampled challenger (bounded discovery);
        the incumbent itself is untouched — a probe is not a switch."""
        from szl_specdecode.specrouter import PROBE_INTERVAL

        r = SpecRouter([HEAVY, LIGHT])
        # warm: 64 route_round calls with all-accept telemetry
        for _ in range(PROBE_INTERVAL):
            a = r.route_round()
            r.observe_round(a, {p: 1 for p in a}, {p: 1 for p in a})
        self.assertEqual(r.bandits[0].stats["light-late"].n, 0, "no challenger data yet")
        # the 65th call is a probe round (rounds counted from 1)
        probe = r.route_round()
        self.assertEqual(probe[0], "light-late", "probe must route the unsampled challenger")
        self.assertEqual(r.probe_rounds, 1)
        # incumbent untouched by the probe
        self.assertEqual(r.bandits[0].incumbent, "heavy-early")
        self.assertEqual(r.bandits[0].switch_events, [])
        # next round: incumbent resumes
        nxt = r.route_round()
        self.assertEqual(nxt[0], "heavy-early")
        # zero-telemetry router never probes (fail-closed stationary)
        r2 = SpecRouter([HEAVY, LIGHT])
        for _ in range(PROBE_INTERVAL + 2):
            r2.route_round()
        self.assertEqual(r2.probe_rounds, 0)
        self.assertIn("probe_rounds", r2.receipt())

    def test_drafthead_construction_fails_closed(self):
        """v0.1.2 (LAP183 audit F8): malformed heads must be refused at
        construction — NaN/out-of-range priors and non-finite costs must
        never reach an argmax. (Rail-red note: construction itself must
        happen INSIDE assertRaises — building the malformed heads in a
        list literal raised before the assertion could wrap it.)"""
        bad = [
            ("prior>1", dict(position_prior=[0.5, 1.5])),
            ("prior<0", dict(position_prior=[0.5, -0.1])),
            ("prior NaN", dict(position_prior=[0.5, float("nan")])),
            ("prior bool", dict(position_prior=[0.5, True])),
            ("empty prior", dict(position_prior=[])),
            ("cost NaN", dict(position_prior=[0.5], cost_per_step=float("nan"))),
            ("cost negative", dict(position_prior=[0.5], cost_per_step=-1.0)),
        ]
        for label, kw in bad:
            kw.setdefault("cost_per_step", 1.0)
            with self.assertRaises(ValueError, msg=label):
                SpecRouter([DraftHead(head_id="h", family="f", **kw)])

    def test_probe_only_discovery_converges_from_wrong_incumbent(self):
        """v0.1.2 (LAP183 audit F6): a WRONG prior-best incumbent whose
        challenger receives telemetry ONLY through scheduled probes must
        still be discovered and switched away from. Deterministic."""
        WRONG = DraftHead(
            head_id="wrong-prior-best",
            family="fam-w",
            position_prior=[0.80] * 8,  # prior says: route me everywhere
            cost_per_step=1.0,
        )
        RIGHT = DraftHead(
            head_id="right-but-undersampled",
            family="fam-r",
            position_prior=[0.50] * 8,  # prior pessimistic; truth says: route me
            cost_per_step=1.0,
        )
        r = SpecRouter([WRONG, RIGHT])
        self.assertEqual(r.route_round()[0], "wrong-prior-best", "prior-best must start incumbent")
        from szl_specdecode.specrouter import PROBE_INTERVAL  # noqa: E402

        def truth(p, hid, rnd):
            thr = 0.40 if hid == "wrong-prior-best" else 0.90
            return 1 if random.Random(f"F6|{p}|{hid}|{rnd}").random() < thr else 0

        for rnd in range(400):
            if r.bandits[0].incumbent == "right-but-undersampled":
                # flip moment: all challenger data so far is probe-sourced
                # (pre-flip, route() only ever returns the incumbent), so
                # the per-cell sample count must be probe-bounded — a
                # constant-routing discovery would show ~round-count here.
                flip_n = r.bandits[0].stats["right-but-undersampled"].n
                self.assertLessEqual(
                    flip_n, PROBE_INTERVAL,
                    "challenger discovery data must be probe-bounded, not constant routing",
                )
                break
            a = r.route_round()
            drafted = {p: 1 for p in a}
            accepted = {p: truth(p, hid, rnd) for p, hid in a.items()}
            r.observe_round(a, drafted, accepted)
        else:
            self.fail("probe-only discovery must flip the incumbent within 400 rounds")
        self.assertEqual(
            r.bandits[0].incumbent, "right-but-undersampled",
            "probe-only challenger telemetry must discover the better head",
        )
        self.assertGreaterEqual(r.probe_rounds, 8, "maturity required at least 8 probe samples")
        # NOTE (rail-red fix): after the flip the challenger IS the incumbent,
        # and routing to the now-known-better head every round is correct
        # convergence — its lifetime sample count legitimately grows. The
        # probe-boundedness invariant is asserted above AT the flip.
        # once every challenger is mature, probes stop (steady state)
        probes_before = r.probe_rounds
        for _ in range(PROBE_INTERVAL * 2):
            r.route_round()
        self.assertEqual(r.probe_rounds, probes_before, "probes stop at convergence")

    def test_router_update_malformed_never_crashes_never_ingests(self):
        """v0.1.3 (LAP183 kimi-v2 N1): the BASE router's ingestion path is
        fail-closed — v0.1.2 raised TypeError on a string count and INGESTED
        NaN/inf samples (NaN < 0 is False), permanently poisoning
        sum_accept/ewma. Malformed counts must be a recorded refusal."""
        r = SpecRouter([HEAVY, LIGHT])
        r.observe_round({0: "heavy-early"}, {0: 1}, {0: 1})  # seed telemetry
        st = r.bandits[0].stats["heavy-early"]
        n_before, rej_before = st.n, st.rejected_updates
        out = r.observe_round({0: "heavy-early"}, {0: "5"}, {0: 1})  # string: refused
        self.assertFalse(out[0][0])
        self.assertEqual(out[0][1], "MALFORMED_TELEMETRY_REFUSED")
        out = r.observe_round({0: "heavy-early"}, {0: 1}, {0: float("nan")})  # NaN: refused
        self.assertEqual(out[0][1], "MALFORMED_TELEMETRY_REFUSED")
        out = r.observe_round({0: "heavy-early"}, {0: float("inf")}, {0: 1})  # inf: refused
        self.assertEqual(out[0][1], "MALFORMED_TELEMETRY_REFUSED")
        out = r.observe_round({0: "heavy-early"}, {0: True}, {0: 1})  # bool: refused
        self.assertEqual(out[0][1], "MALFORMED_TELEMETRY_REFUSED")
        self.assertEqual(st.n, n_before, "malformed counts must never be ingested")
        self.assertEqual(st.rejected_updates, rej_before + 4)
        # value-level corruption still refused distinctly
        out = r.observe_round({0: "heavy-early"}, {0: 1}, {0: 2})
        self.assertEqual(out[0][1], "CORRUPT_TELEMETRY_REFUSED")

    def test_router_constructor_fails_closed_margin_and_depth(self):
        """v0.1.4 (LAP183 kimi-v3 V3-4): NaN margin silently disabled
        challenger switching forever (NaN comparisons are all False);
        bool/float max_draft_len crashed later in range()."""
        with self.assertRaises(ValueError):
            SpecRouter([HEAVY], margin=float("nan"))
        with self.assertRaises(ValueError):
            SpecRouter([HEAVY], margin=True)
        with self.assertRaises(ValueError):
            SpecRouter([HEAVY], margin=-0.5)
        with self.assertRaises(ValueError):
            SpecRouter([HEAVY], max_draft_len=2.5)
        with self.assertRaises(ValueError):
            SpecRouter([HEAVY], max_draft_len=True)
        with self.assertRaises(ValueError):
            SpecRouter([HEAVY], max_draft_len=0)


    def test_router_fractional_counts_refused(self):
        """v0.1.5 (LAP183 kimi-v4b V4-4): token counts are INTEGERS by
        contract — v0.1.4 silently ingested fractional counts (0.5, 1.0,
        2.0) and let non-token semantics poison rate estimates."""
        r = SpecRouter([HEAVY, LIGHT])
        r.observe_round({0: "heavy-early"}, {0: 1}, {0: 1})  # seed
        st = r.bandits[0].stats["heavy-early"]
        n_before, rej_before = st.n, st.rejected_updates
        for bad in (0.5, 1.0, 2.0, float("nan")):
            out = r.observe_round({0: "heavy-early"}, {0: bad}, {0: 1})
            self.assertFalse(out[0][0], f"fractional drafted {bad!r} must be refused")
            self.assertEqual(out[0][1], "MALFORMED_TELEMETRY_REFUSED")
            out = r.observe_round({0: "heavy-early"}, {0: 1}, {0: bad})
            self.assertEqual(out[0][1], "MALFORMED_TELEMETRY_REFUSED")
        self.assertEqual(st.n, n_before, "fractional counts must never be ingested")
        self.assertEqual(st.rejected_updates, rej_before + 8)
        # int 1 stays valid (bool is NOT an int here: True rejected above)
        out = r.observe_round({0: "heavy-early"}, {0: 1}, {0: 1})
        self.assertTrue(out[0][0])
        self.assertEqual(st.n, n_before + 1)

    def test_observe_round_transactional_no_partial_ingestion(self):
        """v0.1.5 (LAP183 kimi-v4b V4-3): v0.1.4 mutated cells
        sequentially, so a round whose SECOND cell was corrupt had
        already ingested its FIRST cell — partial ingestion. Round
        updates must be all-or-nothing: one bad cell refuses the whole
        round, no estimate anywhere mutates, yet the per-head refusal
        COUNTER still records the refused cell."""
        r = SpecRouter([HEAVY, LIGHT])
        out = r.observe_round(
            {0: "heavy-early", 1: "heavy-early"},
            {0: 1, 1: 1},
            {0: 1, 1: 2},  # p1 corrupt: accepted > drafted
        )
        self.assertFalse(out[0][0], "clean cell of a refused round is not ingested")
        self.assertEqual(
            out[0][1], "VALID_BUT_ROUND_VOIDED",
            "a non-ingested cell must not report OK (manufactured green)",
        )
        self.assertFalse(out[1][0])
        self.assertEqual(out[1][1], "CORRUPT_TELEMETRY_REFUSED")
        for p in range(2):
            for h in ("heavy-early", "light-late"):
                st = r.bandits[p].stats[h]
                self.assertEqual(st.n, 0, f"no partial ingestion at p{p}/{h}")
                self.assertEqual(st.sum_accept, 0.0, f"no estimate mutation at p{p}/{h}")
        # the corrupt cell's refusal is still COUNTED per-head
        self.assertEqual(
            r.bandits[1].stats["heavy-early"].rejected_updates, 1,
            "refusal counter records the refused cell even transactionally",
        )
        # and the clean rerun ingests both cells (all-or-nothing commits)
        out = r.observe_round(
            {0: "heavy-early", 1: "heavy-early"}, {0: 1, 1: 1}, {0: 1, 1: 1}
        )
        self.assertTrue(all(ok for ok, _ in out.values()))
        self.assertEqual(r.bandits[0].stats["heavy-early"].n, 1)
        self.assertEqual(r.bandits[1].stats["heavy-early"].n, 1)


if __name__ == "__main__":
    unittest.main()
