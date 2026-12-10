# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Reproducible headline bench for the receipt (deterministic seeds)."""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from szl_specdecode.specrouter import DraftHead, SpecRouter, simulate  # noqa: E402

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
PARALLEL = DraftHead(
    head_id="parallel-one-shot",
    family="parallel",
    position_prior=[0.60, 0.60, 0.58, 0.52, 0.48, 0.45, 0.42, 0.40],
    cost_per_step=0.6,
)


def oracle_mixed(p, hid, r):
    rng = random.Random(f"{p}|{hid}|{r}")
    base = {
        "heavy-early": [0.90, 0.88, 0.85, 0.30, 0.20, 0.15, 0.10, 0.10][p],
        "light-late": [0.40, 0.40, 0.40, 0.80, 0.85, 0.88, 0.90, 0.92][p],
        "parallel-one-shot": [0.55, 0.55, 0.55, 0.50, 0.48, 0.46, 0.44, 0.42][p],
    }[hid]
    return 1 if rng.random() < base else 0


def main() -> None:
    res = {}
    for name, heads in [
        ("adaptive_router", [HEAVY, LIGHT, PARALLEL]),
        ("static_heavy_only", [HEAVY]),
        ("static_light_only", [LIGHT]),
        ("static_parallel_only", [PARALLEL]),
    ]:
        r = SpecRouter(heads)
        m = simulate(r, lambda p, h, rr: oracle_mixed(p, h, rr), rounds=2000)
        res[name] = {
            "accept_rate": round(m["accept_rate"], 4),
            "incumbents": {p: b.incumbent for p, b in r.bandits.items()},
            "switches": sum(len(b.switch_events) for b in r.bandits.values()),
        }
    best_static = max(
        res["static_heavy_only"]["accept_rate"],
        res["static_light_only"]["accept_rate"],
        res["static_parallel_only"]["accept_rate"],
    )
    res["adaptive_gain_pts_over_best_static"] = round(
        100 * (res["adaptive_router"]["accept_rate"] - best_static), 2
    )
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
