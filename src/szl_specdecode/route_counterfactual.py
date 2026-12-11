# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Planning-only route counterfactual family (LAP120, kimi proposal).

Emits a deterministic experiment manifest for paired route
counterfactuals: pure HSGD, pure HSM, fixed-split routing, seeded
Bernoulli routing, and a paper-style combined-training silhouette,
all on matched token/depth/seed budgets, with explicit NOT_RUN
result slots and a route-sensitivity certificate (adjacent split
points, derived Bernoulli seeds, Hamming distances, digest-verified
provenance). Nothing is trained, measured, or executed; every metric
reported is a symbolic property of the assignment (route counts, flip
depths, Hamming distance), never an acceptance-length or speedup
claim. Fails closed on any missing or ambiguous configuration.

Not in arXiv 2611.34092; this is the estate's extension. The
position split that motivates routing is single-paper evidence.
Advisory, unsigned, never promotes.
"""
from __future__ import annotations

import json
from hashlib import sha3_256

from szl_specdecode.hsm_plan import (
    CANONICAL_AL_DEFINITION,
    PlanHold,
    plan_hsgd,
    plan_hsm,
)
from szl_specdecode.route_plan import (
    MAX_SEED_LEN as ROUTE_MAX_SEED_LEN,
    PLANNER_VERSION,
    plan_position_route,
)

DOMAIN = b"szl.specdecode.route-counterfactual.v1"
STATUS = "MANIFEST_PLANNED"
NOT_RUN = "NOT_RUN"
DERIVED_SEED_SUFFIXES = ("#s1", "#s2", "#s3")
# plan_position_route caps seeds at ROUTE_MAX_SEED_LEN (its
# own child-seed overhead budget). The bernoulli sensitivity
# replays append up to 3 suffix chars before calling
# plan_position_route, so the base seed must leave that
# budget free: overflow seeds are rejected up front instead
# of crashing mid-build (lap121 review, mistral finding).
MAX_SEED_LEN = ROUTE_MAX_SEED_LEN - 3


class CounterfactualHold(ValueError):
    """Fail-closed reason code; never include generated text in
    exceptions."""


def _digest(*parts: bytes) -> str:
    h = sha3_256()
    h.update(DOMAIN)
    for p in parts:
        h.update(b"\x1f")
        h.update(p)
    return h.hexdigest()


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _validate(request) -> dict:
    if not isinstance(request, dict):
        raise CounterfactualHold("REQUEST_NOT_MAPPING")
    allowed = {"token_count", "mtp_steps", "seed", "split_point",
               "p_hsm", "detach_probability"}
    extra = set(request) - allowed
    if extra:
        raise CounterfactualHold("REQUEST_UNKNOWN_FIELDS")
    n = request.get("token_count")
    if (isinstance(n, bool) or not isinstance(n, int)
            or not 1 <= n <= 1_000_000):
        raise CounterfactualHold("TOKEN_COUNT_INVALID")
    k = request.get("mtp_steps")
    if (isinstance(k, bool) or not isinstance(k, int) or not 2 <= k <= 16):
        raise CounterfactualHold("MTP_STEPS_INVALID")
    seed = request.get("seed")
    if (not isinstance(seed, str) or not 1 <= len(seed) <= MAX_SEED_LEN
            or seed != seed.strip()):
        raise CounterfactualHold("SEED_INVALID")
    sp = request.get("split_point")
    if (isinstance(sp, bool) or not isinstance(sp, int)
            or not 1 <= sp <= k - 1):
        raise CounterfactualHold("SPLIT_POINT_INVALID")
    p_hsm = request.get("p_hsm")
    if (isinstance(p_hsm, bool) or not isinstance(p_hsm, (int, float))
            or not 0.0 <= p_hsm <= 1.0):
        raise CounterfactualHold("P_HSM_INVALID")
    p = request.get("detach_probability")
    if (isinstance(p, bool) or not isinstance(p, (int, float))
            or not 0.0 < p <= 1.0):
        raise CounterfactualHold("DETACH_PROBABILITY_INVALID")
    return {"token_count": n, "mtp_steps": k, "seed": seed,
            "split_point": sp, "p_hsm": p_hsm,
            "detach_probability": p}


def _route_arm(name, description, request) -> dict:
    plan = plan_position_route(dict(request))
    return {
        "arm": name,
        "description": description,
        "token_count": plan["token_count"],
        "mtp_steps": plan["mtp_steps"],
        "seed": plan["seed"],
        "policy": plan["policy"],
        "routes_by_depth": plan["routes_by_depth"],
        "plan_digest": plan["plan_digest"],
        "result_slot": {"status": NOT_RUN, "result": None},
    }


def _route_counts(routes_by_depth) -> dict:
    counts = {r: 0 for r in ("hsgd_detach", "hsm_mix")}
    for v in routes_by_depth.values():
        counts[v] += 1
    return counts


def _hamming(a, b) -> int:
    keys = set(a) | set(b)
    return sum(1 for k in keys if a.get(k) != b.get(k))


def _joint_arm(base) -> dict:
    """Paper-style combined-training silhouette: HSM and HSGD applied
    jointly at all depths (the paper's combined experiment trains both
    methods together; it does not route). Symbolic only."""
    try:
        hsm_full = plan_hsm({
            "token_count": base["token_count"],
            "mtp_steps": base["mtp_steps"],
            "seed": base["seed"],
            "flavor": "uniform",
            "depths": list(range(1, base["mtp_steps"] + 1)),
        })
        hsgd_full = plan_hsgd({
            "token_count": base["token_count"],
            "mtp_steps": base["mtp_steps"],
            "seed": base["seed"],
            "detach_probability": base["detach_probability"],
            "depths": list(range(1, base["mtp_steps"] + 1)),
        })
    except PlanHold:
        # Fail-closed: child failures surface as
        # CounterfactualHold reason codes, never raw PlanHold
        # (lap121 review, mistral finding).
        raise CounterfactualHold("CHILD_PLAN_FAILED")
    except Exception:
        raise CounterfactualHold("CHILD_PLAN_FAILED")
    return {
        "arm": "paper_combined_joint",
        "description": (
            "Paper-style combined training: HSM and HSGD applied "
            "jointly at every depth. This is the paper's combined "
            "setting, not a routed policy; single-paper evidence."),
        "token_count": base["token_count"],
        "mtp_steps": base["mtp_steps"],
        "seed": base["seed"],
        "routes_by_depth": {str(j): "joint_both_methods"
                            for j in range(1, base["mtp_steps"] + 1)},
        "hsm_full_plan_digest": hsm_full["plan_digest"],
        "hsgd_full_plan_digest": hsgd_full["plan_digest"],
        "result_slot": {"status": NOT_RUN, "result": None},
    }


def _clean_request(base, policy, extra) -> dict:
    """Build a minimal, valid plan_position_route request: never
    leaks split_point into bernoulli requests or p_hsm into
    paper_split requests (meditation point 7)."""
    req = {"token_count": base["token_count"],
           "mtp_steps": base["mtp_steps"],
           "seed": base["seed"],
           "detach_probability": base["detach_probability"],
           "policy": policy}
    req.update(extra)
    return req


def _split_sensitivity(base) -> dict:
    k = base["mtp_steps"]
    sp = base["split_point"]
    tested = sorted({s for s in (sp - 1, sp, sp + 1)
                     if 1 <= s <= k - 1})
    replays = []
    for s in tested:
        plan = plan_position_route(
            _clean_request(base, "paper_split", {"split_point": s}))
        replays.append({
            "split_point": s,
            "routes_by_depth": plan["routes_by_depth"],
            "route_counts": _route_counts(plan["routes_by_depth"]),
            "plan_digest": plan["plan_digest"],
        })
    flips = []
    for a, b in zip(replays, replays[1:]):
        differing = sorted(int(d) for d in a["routes_by_depth"]
                           if a["routes_by_depth"][d]
                           != b["routes_by_depth"][d])
        flips.append({
            "between_split_points":
                [a["split_point"], b["split_point"]],
            "flip_depths": differing,
            "hamming_distance": len(differing),
        })
    return {"split_points_tested": tested,
            "split_replays": replays, "adjacent_flips": flips}


def _bernoulli_sensitivity(base) -> dict:
    replays = []
    for suf in DERIVED_SEED_SUFFIXES:
        plan = plan_position_route(_clean_request(
            base, "bernoulli_route",
            {"seed": base["seed"] + suf, "p_hsm": base["p_hsm"]}))
        replays.append({
            "derived_seed": base["seed"] + suf,
            "routes_by_depth": plan["routes_by_depth"],
            "route_counts": _route_counts(plan["routes_by_depth"]),
            "plan_digest": plan["plan_digest"],
        })
    base_plan = plan_position_route(_clean_request(
        base, "bernoulli_route", {"p_hsm": base["p_hsm"]}))
    for r in replays:
        r["hamming_vs_base"] = _hamming(
            r["routes_by_depth"], base_plan["routes_by_depth"])
    return {"derived_seed_suffixes": list(DERIVED_SEED_SUFFIXES),
            "base_routes_by_depth": base_plan["routes_by_depth"],
            "bernoulli_replays": replays}


def build_counterfactual_family(request) -> dict:
    """Deterministic paired-counterfactual manifest. All arms share
    identical token_count, mtp_steps, and seed; they differ only in
    the intended routing intervention. Every result slot is NOT_RUN;
    no experiment is executed or claimed."""
    base = _validate(request)
    token_shared = {"token_count": base["token_count"],
                    "mtp_steps": base["mtp_steps"],
                    "seed": base["seed"],
                    "detach_probability": base["detach_probability"]}
    arms = [
        _route_arm("pure_hsgd",
                    "All depths HSGD detach-mask training.",
                    {**token_shared, "policy": "bernoulli_route",
                     "p_hsm": 0.0}),
        _route_arm("pure_hsm",
                    "All depths HSM mixing.",
                    {**token_shared, "policy": "bernoulli_route",
                     "p_hsm": 1.0}),
        _route_arm("fixed_split",
                    "Depths 1..split_point HSGD, deeper depths HSM.",
                    {**token_shared, "policy": "paper_split",
                     "split_point": base["split_point"]}),
        _route_arm("bernoulli_seeded",
                    "Per-depth seeded Bernoulli routing.",
                    {**token_shared, "policy": "bernoulli_route",
                     "p_hsm": base["p_hsm"]}),
    ]
    joint = _joint_arm(base)
    split_sens = _split_sensitivity(base)
    bern_sens = _bernoulli_sensitivity(base)
    honesty = _honesty_fields()
    manifest = {
        "schema": DOMAIN.decode("ascii"),
        "planner_version": PLANNER_VERSION,
        "status": STATUS,
        "token_count": base["token_count"],
        "mtp_steps": base["mtp_steps"],
        "seed": base["seed"],
        "split_point": base["split_point"],
        "p_hsm": base["p_hsm"],
        "detach_probability": base["detach_probability"],
        "arms": arms,
        "paper_combined_joint": joint,
        "route_sensitivity": {
            "split": split_sens,
            "bernoulli": bern_sens,
            "metrics_symbolic_only": True,
        },
    }
    manifest["manifest_digest"] = _digest(
        b"manifest", _canonical({x: manifest[x] for x in
                                  ("schema", "planner_version",
                                   "status", "token_count", "mtp_steps",
                                   "seed", "split_point", "p_hsm",
                                   "detach_probability", "arms",
                                   "paper_combined_joint",
                                   "route_sensitivity")}).encode("utf-8"),
        b"honesty", _canonical(honesty).encode("utf-8"))
    manifest.update(honesty)
    return manifest


def _honesty_fields() -> dict:
    return {
        "admission": "HOLD_UNSIGNED_ADVISORY",
        "experiments_run": 0,
        "measurement_status": "NOT_RUN",
        "results_all_not_run": True,
        "metrics_symbolic_only": True,
        "tensors_touched": False,
        "training_performed": False,
        "forward_or_backward_performed": False,
        "gradients_modified": False,
        "paper_contains_routing_or_counterfactual_manifest": False,
        "routing_paper_evidence": "NONE",
        "measured_effect": "UNAVAILABLE",
        "acceptance_length_measured": "UNAVAILABLE",
        "speedup_claim": None,
        "energy": "UNAVAILABLE",
        "single_paper_evidence": (
            "All effect sizes cited by arXiv 2611.34092 are single-paper "
            "evidence on NVIDIA models and require replication before "
            "being treated as rules. The paired arms exist so a future "
            "owner-approved experiment could differ only in the routing "
            "intervention; no such experiment has been run."),
        "canonical_al_definition": CANONICAL_AL_DEFINITION,
        "credit": "Stephen Lutar",
    }
