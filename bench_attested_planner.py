# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""LAP182 bench: routed ADAPTIVE attested planner vs every static plan.

Parallel-draft / sequential-verify semantics (the regime the repo's E[A_k]
math models): all k planned positions are drafted and PAID in parallel;
the verifier accepts the longest accepted prefix; position p counts only
if every earlier position accepted. Telemetry feeds only reached
positions (conditional acceptance).

Static baselines — the STRONGEST possible set:
- per family, the prior-driven adaptive k (what an operator deploys
  without telemetry): adaptive_draft_length on the family prior mean;
- per family, EVERY fixed k in 1..8 (oracle-tuned upper bound).

Deterministic: seeded per-(position, head, round) oracle draws and a
seeded planner RNG. Standalone: python -B bench_attested_planner.py.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from szl_specdecode._adaptive import adaptive_draft_length  # noqa: E402
from szl_specdecode.specrouter import DraftHead  # noqa: E402
from szl_specdecode.specrouter_adaptive import (  # noqa: E402
    RoutedDraftPlanner,
    simulate_planned,
    verify_decision_chain,
    GENESIS,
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
COST_VERIFY = 1.0
ROUNDS = 2000


def oracle(p, hid, r):
    rng = random.Random(f"{p}|{hid}|{r}")
    base = HEAVY_TRUE[p] if hid == "heavy-early" else LIGHT_TRUE[p]
    return 1 if rng.random() < base else 0


def chain_static(head, k0):
    """Single-family static plan under chain semantics: accepted-prefix
    tokens per total draft cost."""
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
    return acc / cost, acc, cost


def main():
    pl = RoutedDraftPlanner([HEAVY, LIGHT], cost_verify=COST_VERIFY)
    m = simulate_planned(pl, oracle, rounds=ROUNDS)

    statics = {}
    best_name, best_u = None, -1.0
    for head in (HEAVY, LIGHT):
        a0 = sum(head.prior_at(p, 8) for p in range(8)) / 8.0
        k0 = adaptive_draft_length(a0, head.cost_per_step, COST_VERIFY, 1, 8)
        u, acc, cost = chain_static(head, k0)
        statics[f"{head.head_id}:adaptive-k{k0}"] = round(u, 6)
        if u > best_u:
            best_name, best_u = f"{head.head_id}:adaptive-k{k0}", u
        for k in range(1, 9):
            u, acc, cost = chain_static(head, k)
            statics[f"{head.head_id}:fixed-k{k}"] = round(u, 6)
            if u > best_u:
                best_name, best_u = f"{head.head_id}:fixed-k{k}", u

    receipt = pl.receipt()
    export = pl.decision_chain()
    ok, reason = verify_decision_chain(export["records"], export["anchor"])
    incumbents = {p: b.incumbent for p, b in pl.router.bandits.items()}
    estimates = {}
    for p in range(8):
        hid = incumbents[p]
        prior = HEAVY.prior_at(p, 8) if hid == "heavy-early" else LIGHT.prior_at(p, 8)
        estimates[str(p)] = {
            "head": hid,
            "estimate": round(pl.router.bandits[p].stats[hid].estimate(prior), 4),
            "true": HEAVY_TRUE[p] if hid == "heavy-early" else LIGHT_TRUE[p],
            "n": pl.router.bandits[p].stats[hid].n,
        }
    out = {
        "rounds": ROUNDS,
        "regime": "parallel-draft / sequential-verify (chain prefix)",
        "planner_utility_accepted_per_cost": round(m["utility"], 6),
        "best_static": {"plan": best_name, "utility": round(best_u, 6)},
        "gain_pct_over_best_static": round(100.0 * (m["utility"] / best_u - 1.0), 2),
        "all_statics": statics,
        "k_distinct": sorted({pl.chain[i]["decision"]["k"] for i in range(len(pl.chain))}),
        "mode_counts": pl.mode_counts,
        "explored_rounds": pl.explored_rounds,
        "probe_rounds_router": pl.router.probe_rounds,
        "converged_incumbents": incumbents,
        "estimates_vs_truth": estimates,
        "a_hat_final": round(pl.a_hat, 6) if pl.a_hat is not None else None,
        "chain_len": len(pl.chain),
        "chain_verified": ok,
        "chain_verify_reason": reason,
        "chain_head": pl.chain_head,
        "telemetry_refusals": pl.telemetry_refusals,
        "accepted_tokens": m["accepted_tokens"],
        "draft_cost": round(m["draft_cost"], 1),
        "receipt_content_sha256": receipt["content_sha256"],
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
