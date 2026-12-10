# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""LAP183 (audit F11): planner-RNG seed sweep — variance disclosure.

The LAP182 of-record bench is ONE deterministic trace (planner seed 0).
F11's valid core: a single trace has no variance bounds, so the +8.1%
gain could in principle be a lucky draw. This sweep re-runs the planner
across seeds 0..4 against the SAME oracle draws (common random numbers:
oracle draws are keyed per (position, head, round), independent of the
planner RNG) and reports the honest spread of planner utility and gain
over the strongest oracle-tuned static (heavy-early:fixed-k2, 0.3359,
seed-independent because static plans never touch the planner RNG).

Standalone: python -B bench_seed_sweep.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_attested_planner import (  # noqa: E402
    COST_VERIFY,
    HEAVY,
    LIGHT,
    ROUNDS,
    chain_static,
    oracle,
)
from szl_specdecode.specrouter_adaptive import RoutedDraftPlanner, simulate_planned  # noqa: E402


def main():
    best_u, _, _ = max(
        (chain_static(h, k) for h in (HEAVY, LIGHT) for k in range(1, 9)),
        key=lambda t: t[0],
    )
    rows = []
    for seed in range(5):
        pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=COST_VERIFY, seed=seed)
        m = simulate_planned(pl, oracle, rounds=ROUNDS)
        rows.append(
            {
                "seed": seed,
                "utility": round(m["utility"], 6),
                "accepted_tokens": m["accepted_tokens"],
                "draft_cost": round(m["draft_cost"], 1),
                "gain_pct": round(100.0 * (m["utility"] / best_u - 1.0), 2),
                "telemetry_refusals": pl.telemetry_refusals,
                "explored_rounds": pl.explored_rounds,
            }
        )
    us = [r["utility"] for r in rows]
    out = {
        "spec": "szl.specrouter.attested/0.2.1 seed-sweep (LAP183 F11)",
        "rounds": ROUNDS,
        "best_static": round(best_u, 6),
        "planner_utilities": rows,
        "min_utility": min(us),
        "max_utility": max(us),
        "spread_pct": round(100.0 * (max(us) / min(us) - 1.0), 2),
        "min_gain_pct": min(r["gain_pct"] for r in rows),
        "all_seeds_beat_best_static": all(u > best_u for u in us),
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
