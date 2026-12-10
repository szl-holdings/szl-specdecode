# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""specrouter v0.1.0 test rail — 10 fail-closed tests, no deps.

Standalone-runnable (python -B tests/test_specrouter.py -v) and pytest-compatible.
All assertions are fail-closed: any failure exits non-zero.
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
        self.assertEqual(r1.receipt()["spec"], "szl.specrouter/0.1.0")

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


if __name__ == "__main__":
    unittest.main()
