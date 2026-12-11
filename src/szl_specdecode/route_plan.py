# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Symbolic position-routed speculative training planner (LAP120).

Novel composition beyond arXiv 2611.34092: the paper reports that its
two training-only methods split by draft position (HSGD helps early
positions, HSM helps the tail) but never routes between them. This
module plans exactly that routing: each MTP draft depth is assigned a
training-side route, and the routed depth then receives its HSM or
HSGD sub-plan from the LAP119 planners. Every routing decision is a
recorded, replayable draw (bernoulli_route policy) or a fixed,
receipted split (paper_split policy), and every receipt is bound to
the digest of the child sub-plan it produced, so the full routed
assignment is an auditable, byte-replayable artifact.

This is a static per-depth position router, not a curriculum: no
step, stage, or schedule dimension exists. PLANNING CUT ONLY: no
tensors, no forward or backward, no training, no measurement. The
position split is single-paper evidence; no routing policy has paper
evidence; the routing benefit is NOT RUN, UNTESTED, and unclaimed.
Routing is this estate's extension and is not attributed to the
paper or NVIDIA. Advisory, unsigned, never promotes.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from hashlib import sha3_256
from typing import Optional, Tuple

from szl_specdecode.hsm_plan import (
    CANONICAL_AL_DEFINITION,
    PlanHold,
    plan_hsgd,
    plan_hsm,
)

DOMAIN = b"szl.specdecode.route-plan.v1"
PLANNER_VERSION = "route-plan/1"

# Child planners cap the seed at 256 chars (hsm_plan).
# _child_seed adds up to 36 chars of overhead for policy
# "bernoulli_route", depth "16", route "hsgd_detach":
# "route|" + seed + "|" + policy + "|" + depth + "|" + route.
# Seeds beyond this budget are rejected up front so the
# planner never accepts a seed its own children must reject
# (lap121 review, mistral finding).
MAX_SEED_LEN = 220

ROUTES = ("hsgd_detach", "hsm_mix")
POLICIES = ("paper_split", "bernoulli_route")
STATUS_PLANNED = "PLANNED"


class RouteHold(ValueError):
    """Fail-closed reason code; never include generated text in
    exceptions."""


@dataclass(frozen=True)
class RouteReceipt:
    """Mandatory record of one routing decision, bound to the child
    sub-plan it produced (LAP119 must-fix doctrine extended to
    routing: every draw is receipted and context-complete)."""
    draw_id: int
    depth: int
    policy: str
    mtp_steps: int
    seed: str
    candidates: Tuple[str, ...]
    selected: Optional[str]
    draw_index: Optional[int]
    algorithm: str
    basis: str              # "fixed_split" | "seeded_draw"
    child_plan_digest: str

    def to_dict(self) -> dict:
        return {
            "draw_id": self.draw_id, "depth": self.depth,
            "policy": self.policy, "mtp_steps": self.mtp_steps,
            "planner_version": PLANNER_VERSION, "seed": self.seed,
            "candidates": list(self.candidates),
            "selected": self.selected, "draw_index": self.draw_index,
            "algorithm": self.algorithm, "basis": self.basis,
            "child_plan_digest": self.child_plan_digest,
        }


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


def _validate_common(request) -> dict:
    if not isinstance(request, dict):
        raise RouteHold("REQUEST_NOT_MAPPING")
    allowed = {"token_count", "mtp_steps", "seed", "policy",
               "split_point", "p_hsm", "detach_probability"}
    extra = set(request) - allowed
    if extra:
        raise RouteHold("REQUEST_UNKNOWN_FIELDS")
    n = request.get("token_count")
    if (isinstance(n, bool) or not isinstance(n, int)
            or not 1 <= n <= 1_000_000):
        raise RouteHold("TOKEN_COUNT_INVALID")
    k = request.get("mtp_steps")
    if (isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 16):
        raise RouteHold("MTP_STEPS_INVALID")
    seed = request.get("seed")
    if (not isinstance(seed, str) or not 1 <= len(seed) <= MAX_SEED_LEN
            or seed != seed.strip()):
        raise RouteHold("SEED_INVALID")
    p = request.get("detach_probability")
    if (isinstance(p, bool) or not isinstance(p, (int, float))
            or not 0.0 < p <= 1.0):
        raise RouteHold("DETACH_PROBABILITY_INVALID")
    policy = request.get("policy")
    if policy not in POLICIES:
        raise RouteHold("POLICY_INVALID")
    return {"token_count": n, "mtp_steps": k, "seed": seed,
            "detach_probability": p, "policy": policy}


def _route_decisions(request, base) -> list:
    """Decide the route for each depth 1..K (no child plans yet).
    Returns a list of decision dicts in ascending depth order."""
    k = base["mtp_steps"]
    policy = base["policy"]
    decisions = []
    if policy == "paper_split":
        sp = request.get("split_point")
        if (isinstance(sp, bool) or not isinstance(sp, int)
                or not 1 <= sp <= k - 1):
            raise RouteHold("SPLIT_POINT_INVALID")
        if "p_hsm" in request:
            raise RouteHold("P_HSM_UNEXPECTED")
        for j in range(1, k + 1):
            decisions.append({
                "depth": j, "route": "hsgd_detach" if j <= sp
                else "hsm_mix", "draw_index": None,
                "algorithm": "fixed_split:j<=split_point",
                "basis": "fixed_split"})
        return decisions
    # bernoulli_route
    if "split_point" in request:
        raise RouteHold("SPLIT_POINT_UNEXPECTED")
    p_hsm = request.get("p_hsm")
    if (isinstance(p_hsm, bool) or not isinstance(p_hsm, (int, float))
            or not 0.0 <= p_hsm <= 1.0):
        raise RouteHold("P_HSM_INVALID")
    rng = random.Random("route|" + base["seed"])
    for j in range(1, k + 1):
        use_hsm = rng.random() < p_hsm
        decisions.append({
            "depth": j, "route": "hsm_mix" if use_hsm
            else "hsgd_detach", "draw_index": j,
            "algorithm": "random.Random.random<p_hsm",
            "basis": "seeded_draw"})
    return decisions


def _child_seed(seed, policy, depth, route) -> str:
    """Deterministic per-depth child seed (kimi must-fix 5): each
    child planner gets its own derived seed; no shared streams."""
    return "route|" + seed + "|" + policy + "|" + str(depth) + "|" + route


def _sub_plan(route, base, policy, depth) -> dict:
    seed = _child_seed(base["seed"], policy, depth, route)
    try:
        if route == "hsm_mix":
            return plan_hsm({
                "token_count": base["token_count"],
                "mtp_steps": base["mtp_steps"],
                "seed": seed,
                "flavor": "uniform",
                "depths": [depth],
            })
        if route == "hsgd_detach":
            return plan_hsgd({
                "token_count": base["token_count"],
                "mtp_steps": base["mtp_steps"],
                "seed": seed,
                "detach_probability": base["detach_probability"],
                "depths": [depth],
            })
    except PlanHold:
        raise RouteHold("CHILD_PLAN_FAILED")
    except Exception:
        # Fail-closed: any child failure, not just PlanHold,
        # must surface as a domain hold with a reason code
        # (lap121 review, kimi finding).
        raise RouteHold("CHILD_PLAN_FAILED")
    raise RouteHold("ROUTE_UNKNOWN")


def plan_position_route(request) -> dict:
    """Deterministic position-routed training plan. Routes each MTP
    depth to an HSM or HSGD sub-plan, receipts every routing decision
    bound to its child plan digest, and digests the composed
    assignment including honesty metadata. Advisory only; nothing is
    trained or executed and no routing benefit is measured or claimed."""
    base = _validate_common(request)
    decisions = _route_decisions(request, base)
    depth_plans = []
    receipts = []
    for i, dec in enumerate(decisions):
        sub = _sub_plan(dec["route"], base, base["policy"], dec["depth"])
        receipt = RouteReceipt(
            draw_id=i + 1, depth=dec["depth"], policy=base["policy"],
            mtp_steps=base["mtp_steps"], seed=base["seed"],
            candidates=ROUTES, selected=dec["route"],
            draw_index=dec["draw_index"], algorithm=dec["algorithm"],
            basis=dec["basis"], child_plan_digest=sub["plan_digest"])
        receipts.append(receipt)
        depth_plans.append({
            "depth": dec["depth"],
            "route": dec["route"],
            "child_seed": _child_seed(base["seed"], base["policy"],
                                      dec["depth"], dec["route"]),
            "sub_plan_kind": sub["plan_kind"],
            "sub_plan_digest": sub["plan_digest"],
            "sub_plan_cells": len(sub["cells"]),
        })
    honesty = _honesty_fields()
    plan = {
        "schema": DOMAIN.decode("ascii"),
        "planner_version": PLANNER_VERSION,
        "plan_kind": "position_route",
        "status": STATUS_PLANNED,
        "policy": base["policy"],
        "token_count": base["token_count"],
        "mtp_steps": base["mtp_steps"],
        "seed": base["seed"],
        "split_point": request.get("split_point"),
        "p_hsm": request.get("p_hsm"),
        "detach_probability": base["detach_probability"],
        "depth_plans": depth_plans,
        "route_receipts": [r.to_dict() for r in receipts],
        "routes_by_depth": {str(dp["depth"]): dp["route"]
                            for dp in depth_plans},
    }
    plan["plan_digest"] = _digest(
        b"plan", _canonical({x: plan[x] for x in
                             ("schema", "planner_version", "plan_kind",
                              "status", "policy", "token_count",
                              "mtp_steps", "seed", "split_point", "p_hsm",
                              "detach_probability", "depth_plans",
                              "route_receipts", "routes_by_depth")
                             }).encode("utf-8"),
        b"honesty", _canonical(honesty).encode("utf-8"))
    plan.update(honesty)
    return plan


def _honesty_fields() -> dict:
    return {
        "admission": "HOLD_UNSIGNED_ADVISORY",
        "tensors_touched": False,
        "training_performed": False,
        "forward_or_backward_performed": False,
        "gradients_modified": False,
        "paper_exact_esr": False,
        "paper_exact_hsgd": False,
        "paper_contains_routing": False,
        "paper_reports_combined_training": True,
        "combined_training_is_joint_not_routed": True,
        "routing_paper_evidence": "NONE",
        "routing_benefit": None,
        "routing_benefit_measured": False,
        "measurement_status": "NOT_RUN",
        "routing_validation_status": "UNTESTED",
        "curriculum_schedule_defined": False,
        "measured_effect": "UNAVAILABLE",
        "acceptance_length_measured": "UNAVAILABLE",
        "speedup_claim": None,
        "energy": "UNAVAILABLE",
        "position_split_evidence": (
            "The early-HSGD / tail-HSM position split is single-paper "
            "evidence from arXiv 2611.34092 on NVIDIA models and "
            "requires replication before being treated as a rule. It "
            "motivates but does not evidence any routing policy."),
        "single_paper_evidence": (
            "All effect sizes cited by arXiv 2611.34092 are single-paper "
            "evidence on NVIDIA models and require replication before "
            "being treated as rules. No AL value is an expected value "
            "for this estate."),
        "canonical_al_definition": CANONICAL_AL_DEFINITION,
        "credit": "Stephen Lutar",
    }
