# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""LAP190 bench: RCCP CalibratedPlanner vs v0.2.4 RoutedDraftPlanner vs static.

Paired-seed common-random-numbers (CRN) design: for each (seed, regime)
one accept stream u_{r,p,head} is pre-drawn ONCE from
random.Random(seed*1000 + regime_index) BEFORE any arm runs; every arm
consumes the SAME matrix, accepting iff u < true_rate(regime, p, head).
Only the ENVIRONMENT is shared — each planner draws exploration from its
own seeded rng. Arms per (seed, regime):

  (a) static-heavy-fixed-k2 : heavy head on all positions, k=2 always;
  (b) v0.2.4                : RoutedDraftPlanner(seed=seed), own
                              plan_round/observe_round;
  (c) rccp                  : RoutedDraftPlanner(seed=seed) wrapped in
                              CalibratedPlanner(confidence=0.95, seed=seed).

Parallel-draft / sequential-verify semantics exactly as simulate_planned:
all k positions drafted and PAID; the verifier walks the prefix; telemetry
feeds only reached positions. Regimes: heavy_early, reversed (adversarial
to the heads' position_prior — priors are identical across arms so the
planners must LEARN the reversal), abrupt (rates swap at half), and
negative_control (both heads 0.35 everywhere).

HONESTY: all utilities are MODELED utility only (accepted tokens per
modeled true cost). No speedup claim is made or implied; no GPU kernel
claim. RCCP is PROPOSE-ONLY: the verifier still accepts/rejects every
token, so the output distribution is unchanged. The falsifier verdict is
claimed ON FULL RUNS ONLY (seeds >= 100 and rounds >= 2000); anything
smaller prints SMOKE_ONLY.

Standalone: python -B bench_calibrated_planner.py [--seeds 5] [--rounds 500]
"""

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from szl_specdecode.reachability import CalibratedPlanner  # noqa: E402
from szl_specdecode.specrouter import DraftHead  # noqa: E402
from szl_specdecode.specrouter_adaptive import RoutedDraftPlanner  # noqa: E402

COST_VERIFY = 1.0
K_MIN = 1
K_MAX = 8
DEEP_POSITION = 5  # deep cells: positions >= 5
REGIMES = ["heavy_early", "reversed", "abrupt", "negative_control"]
ARMS = ["static-heavy-fixed-k2", "v0.2.4", "rccp"]


def make_heads():
    """Fresh heads per arm (dataclasses are mutable-safe but be explicit).

    Priors are IDENTICAL across arms and regimes, including reversed:
    the planners must learn the reversal from telemetry."""
    return [
        DraftHead(
            head_id="heavy",
            family="heavy-early",
            position_prior=[0.8, 0.8, 0.8, 0.8, 0.3, 0.3, 0.3, 0.3],
            cost_per_step=0.6,
        ),
        DraftHead(
            head_id="light",
            family="light-late",
            position_prior=[0.5, 0.5, 0.5, 0.5, 0.8, 0.8, 0.8, 0.8],
            cost_per_step=0.1,
        ),
    ]


def true_rate(regime, p, head, r, rounds):
    """True conditional acceptance rate for (position, head) under regime."""
    early = p < 4
    if regime == "negative_control":
        return 0.35
    if regime == "heavy_early":
        if head == "heavy":
            return 0.92 if early else 0.15
        return 0.45 if early else 0.91
    if regime == "reversed":
        if head == "heavy":
            return 0.45 if early else 0.91
        return 0.92 if early else 0.15
    if regime == "abrupt":
        # heavy_early rates for rounds < half, then the late-rates swap:
        # heavy 0.92 <-> 0.15 and light 0.45 <-> 0.91 at the switch.
        if r < rounds // 2:
            if head == "heavy":
                return 0.92 if early else 0.15
            return 0.45 if early else 0.91
        if head == "heavy":
            return 0.15 if early else 0.92
        return 0.91 if early else 0.45
    raise ValueError(f"unknown regime: {regime}")


def pre_draw_stream(seed, regime_index, rounds):
    """One shared accept stream per (seed, regime): u[r][p][head].

    Drawn ONCE before any arm runs, from random.Random(seed*1000+regime_index).
    Every arm accepts iff u < true_rate(...). This is the paired-seed CRN
    design: identical environment noise across arms."""
    rng = random.Random(seed * 1000 + regime_index)
    stream = []
    for _r in range(rounds):
        row = []
        for _p in range(K_MAX):
            row.append({"heavy": rng.random(), "light": rng.random()})
        stream.append(row)
    return stream


def run_arm(arm, seed, regime, regime_index, rounds, stream):
    """Simulate one arm under parallel-draft/sequential-verify semantics."""
    heads = make_heads()
    head_map = {h.head_id: h for h in heads}
    if arm == "static-heavy-fixed-k2":
        planner = None
    elif arm == "v0.2.4":
        planner = RoutedDraftPlanner(
            heads, cost_verify=COST_VERIFY, k_min=K_MIN, k_max=K_MAX, seed=seed
        )
    elif arm == "rccp":
        wrapped = RoutedDraftPlanner(
            heads, cost_verify=COST_VERIFY, k_min=K_MIN, k_max=K_MAX, seed=seed
        )
        planner = CalibratedPlanner(wrapped, confidence=0.95, seed=seed)
    else:
        raise ValueError(f"unknown arm: {arm}")

    accepted_tokens = 0
    drafted_tokens = 0
    true_cost = 0.0
    deep_reached = 0
    k_sum = 0

    for r in range(rounds):
        if planner is None:
            plan = {"k": 2, "assignment": {0: "heavy", 1: "heavy"}}
        else:
            plan = planner.plan_round()
        k = plan["k"]
        k_sum += k
        drafted = {}
        accepted = {}
        chain_alive = True
        for p in range(k):
            hid = plan["assignment"][p]
            drafted_tokens += 1
            true_cost += head_map[hid].cost_per_step
            if not chain_alive:
                continue  # paid (parallel draft) but never verified
            u = stream[r][p][hid]
            a = 1 if u < true_rate(regime, p, hid, r, rounds) else 0
            drafted[p] = 1
            accepted[p] = a
            accepted_tokens += a
            if p >= DEEP_POSITION:
                deep_reached += 1
            chain_alive = a == 1
        true_cost += COST_VERIFY
        if planner is not None:
            planner.observe_round(plan, drafted, accepted)

    return {
        "accepted_tokens": accepted_tokens,
        "drafted_tokens": drafted_tokens,
        "true_cost": true_cost,
        "utility": accepted_tokens / max(1e-9, true_cost),
        "accept_rate": accepted_tokens / max(1, drafted_tokens),
        "deep_reached": deep_reached,
        "mean_k": k_sum / max(1, rounds),
    }


def mean_std(values):
    if not values:
        return 0.0, 0.0
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def ratio(num, den):
    return num / den if den > 1e-12 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument(
        "--regimes",
        type=str,
        default=",".join(REGIMES),
        help="comma-separated subset of " + ",".join(REGIMES),
    )
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--json", type=str, default=None, help="optional JSON out path")
    args = ap.parse_args()
    if args.kmax != K_MAX:
        # heads' priors and the stream are built for k_max=8; fail closed.
        ap.error(f"--kmax must be {K_MAX} for this bench's head priors")
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    for r in regimes:
        if r not in REGIMES:
            ap.error(f"unknown regime {r!r}; choose from {REGIMES}")
    seeds = list(range(args.seeds))

    # results[regime][arm] = list of per-seed metric dicts
    results = {regime: {arm: [] for arm in ARMS} for regime in regimes}
    # paired per-seed utilities for the falsifier (rccp - v0.2.4 relative)
    paired_losses = {regime: [] for regime in regimes}

    for regime in regimes:
        regime_index = REGIMES.index(regime)
        for seed in seeds:
            stream = pre_draw_stream(seed, regime_index, args.rounds)
            per_arm = {}
            for arm in ARMS:
                m = run_arm(arm, seed, regime, regime_index, args.rounds, stream)
                results[regime][arm].append(m)
                per_arm[arm] = m
            base = per_arm["v0.2.4"]["utility"]
            if base > 1e-12:
                loss_pct = 100.0 * (1.0 - per_arm["rccp"]["utility"] / base)
                paired_losses[regime].append(loss_pct)

    # ---- aggregate + print table --------------------------------------
    out = {
        "bench": "lap190-rccp-paired-crn",
        "seeds": args.seeds,
        "rounds": args.rounds,
        "regimes": regimes,
        "kmax": args.kmax,
        "semantics": "parallel-draft / sequential-verify (chain prefix)",
        "honesty": "modeled utility only; no speedup claim; propose-only",
        "crn": "one shared u_{r,p,head} stream per (seed, regime); "
        "planner exploration rngs are per-arm seeded",
        "results": {},
        "ratios": {},
    }

    print(
        f"LAP190 RCCP paired-seed CRN bench | seeds={args.seeds} "
        f"rounds={args.rounds} kmax={args.kmax}"
    )
    print("modeled utility only (accepted_tokens / true_cost); no speedup claim")
    header = (
        f"{'regime':<17}{'arm':<24}{'utility':>18}{'accepted':>12}"
        f"{'drafted':>10}{'cost':>12}{'acc_rate':>10}{'deep':>10}{'mean_k':>8}"
    )
    print(header)
    print("-" * len(header))

    for regime in regimes:
        out["results"][regime] = {}
        for arm in ARMS:
            runs = results[regime][arm]
            agg = {}
            for key in (
                "accepted_tokens",
                "drafted_tokens",
                "true_cost",
                "utility",
                "accept_rate",
                "deep_reached",
                "mean_k",
            ):
                mean, std = mean_std([run[key] for run in runs])
                agg[key] = {"mean": mean, "std": std}
            out["results"][regime][arm] = agg
            print(
                f"{regime:<17}{arm:<24}"
                f"{agg['utility']['mean']:>9.4f}+-{agg['utility']['std']:<6.4f}"
                f"{agg['accepted_tokens']['mean']:>12.1f}"
                f"{agg['drafted_tokens']['mean']:>10.1f}"
                f"{agg['true_cost']['mean']:>12.1f}"
                f"{agg['accept_rate']['mean']:>10.4f}"
                f"{agg['deep_reached']['mean']:>10.1f}"
                f"{agg['mean_k']['mean']:>8.3f}"
            )
        u = {
            arm: out["results"][regime][arm]["utility"]["mean"] for arm in ARMS
        }
        d = {
            arm: out["results"][regime][arm]["deep_reached"]["mean"] for arm in ARMS
        }
        ratios = {
            "utility_rccp_over_v02": ratio(u["rccp"], u["v0.2.4"]),
            "utility_rccp_over_static": ratio(u["rccp"], u["static-heavy-fixed-k2"]),
            "utility_v02_over_static": ratio(u["v0.2.4"], u["static-heavy-fixed-k2"]),
            "deep_reached_rccp_over_v02": ratio(d["rccp"], d["v0.2.4"]),
            "deep_reached_rccp_over_static": ratio(
                d["rccp"], d["static-heavy-fixed-k2"]
            ),
        }
        out["ratios"][regime] = ratios
        print(
            f"  ratios {regime}: U rccp/v02={ratios['utility_rccp_over_v02']:.4f} "
            f"rccp/static={ratios['utility_rccp_over_static']:.4f} "
            f"v02/static={ratios['utility_v02_over_static']:.4f} | "
            f"deep rccp/v02={ratios['deep_reached_rccp_over_v02']:.4f} "
            f"rccp/static={ratios['deep_reached_rccp_over_static']:.4f}"
        )

    # ---- pre-registered falsifier: FULL RUNS ONLY ----------------------
    full_run = args.seeds >= 100 and args.rounds >= 2000
    all_losses = [x for regime in regimes for x in paired_losses[regime]]
    out["paired_utility_loss_pct_vs_v02"] = {
        regime: paired_losses[regime] for regime in regimes
    }
    if full_run and all_losses:
        median_loss = statistics.median(all_losses)
        verdict = "ABANDON" if median_loss > 2.0 else "KEEP"
        line = (
            f"FALSIFIER_CHECK: median paired utility loss vs v0.2 = "
            f"{median_loss:.4f}% (>2% => ABANDON) verdict={verdict}"
        )
        out["falsifier"] = {
            "claimed": True,
            "median_paired_utility_loss_pct": median_loss,
            "verdict": verdict,
        }
    else:
        line = "SMOKE_ONLY: falsifier verdict NOT claimed"
        out["falsifier"] = {
            "claimed": False,
            "reason": "requires seeds>=100 and rounds>=2000",
            "median_paired_utility_loss_pct": (
                statistics.median(all_losses) if all_losses else None
            ),
        }
    print(line)
    out["verdict_line"] = line

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, allow_nan=True))
        print(f"wrote {args.json}")
    else:
        print(json.dumps(out, indent=1, allow_nan=True))


if __name__ == "__main__":
    main()