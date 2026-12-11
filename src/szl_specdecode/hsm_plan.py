# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Symbolic HSM/HSGD training planners with SHA3 provenance receipts.

Absorb of "Improving Tail-Augmented Speculative Drafting with Hidden
State Mixing and Gradient Detach" (Galron*, Karimi Mahabadi*,
Ashkenazi* et al., NVIDIA, arXiv:2611.34092). The paper's two
training-only methods are absorbed here at the PLANNING cut only:
this module computes and receipts the *plan* of which aligned hidden
state source each token position would sample (HSM) and which
inter-step / embedding edges would have gradients blocked (HSGD).
It never touches tensors, never runs a forward or backward pass,
never trains, distills, drafts, or verifies anything, and predicts no
acceptance-length or speedup outcome. Every pseudo-random draw is
seeded and recorded so the plan is byte-replayable.

Alignment rule (paper, generalized): for prediction token x_t at MTP
depth j, the target state h0[t-1] is always a legal source; a prior
draft state at source depth k (1 <= k <= min(j, K)) is legal only at
state index t-1-k, because a depth-k draft state has consumed k
recurrent draft transitions relative to the target stream. Sources
with a negative state index are unavailable. All numbers reported by
the paper are single-paper evidence on NVIDIA models and require
replication before being treated as rules.

LAP119 labor chain: study and module design by kimi-k3.1-pro:cloud on
the device ouroboros rail; meditation/witness audit by
nemotron-3-ultra:cloud (verdict: implementable strict stdlib
fail-closed; must-fixes applied: mandatory provenance receipts per
draw, explicit Aborted return for empty legal sets, single-paper
evidence demoted, no permanent-rule language); reconciled by the
orchestrating seat. Advisory, unsigned, never promotes.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from hashlib import sha3_256
from typing import Optional, Tuple

DOMAIN = b"szl.specdecode.hsm-plan.v1"

FLAVORS = ("uniform", "esr")
STATUS_PLANNED = "PLANNED"
STATUS_ABORTED = "ABORTED"
CANONICAL_AL_DEFINITION = (
    "mean acceptance length = accepted_prefix_len + (1 if bonus token "
    "emitted else 0), averaged with one weight per request"
)


class PlanHold(ValueError):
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


@dataclass(frozen=True)
class StateRef:
    """Symbolic reference to one aligned hidden-state source."""
    source_kind: str          # "target" | "draft"
    source_depth: int         # 0 for target, k >= 1 for draft depth
    state_index: int          # t-1-k
    prediction_token_index: int

    @property
    def label(self) -> str:
        if self.source_kind == "target":
            return "h0[%d]" % self.state_index
        return "h%d[%d]" % (self.source_depth, self.state_index)

    @property
    def lag(self) -> int:
        return self.source_depth


@dataclass(frozen=True)
class ProvenanceReceipt:
    """Mandatory record of one pseudo-random draw (nemotron must-fix)."""
    draw_id: int
    purpose: str              # "hsm_source_select" | "esr_replace" | "hsgd_detach"
    token_index: Optional[int]
    prediction_depth: Optional[int]
    flavor: str
    seed: str
    draw_index: int
    algorithm: str
    candidates: Tuple[str, ...]
    selected: Optional[str]
    lag: Optional[int]

    def to_dict(self) -> dict:
        return {
            "draw_id": self.draw_id, "purpose": self.purpose,
            "token_index": self.token_index,
            "prediction_depth": self.prediction_depth,
            "flavor": self.flavor, "seed": self.seed,
            "draw_index": self.draw_index, "algorithm": self.algorithm,
            "candidates": list(self.candidates), "selected": self.selected,
            "lag": self.lag,
        }


@dataclass(frozen=True)
class Aborted:
    """Explicit fail-closed return for an empty legal set (must-fix)."""
    reason: str
    token_index: int
    prediction_depth: int


def _validate_common(request) -> dict:
    if not isinstance(request, dict):
        raise PlanHold("REQUEST_NOT_MAPPING")
    allowed = {"token_count", "mtp_steps", "flavor", "seed",
               "esr_probability", "detach_probability", "depths"}
    extra = set(request) - allowed
    if extra:
        raise PlanHold("REQUEST_UNKNOWN_FIELDS")
    n = request.get("token_count")
    if (isinstance(n, bool) or not isinstance(n, int)
            or not 1 <= n <= 1_000_000):
        raise PlanHold("TOKEN_COUNT_INVALID")
    k = request.get("mtp_steps")
    if (isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 16):
        raise PlanHold("MTP_STEPS_INVALID")
    seed = request.get("seed")
    if (not isinstance(seed, str) or not 1 <= len(seed) <= 256
            or seed != seed.strip()):
        raise PlanHold("SEED_INVALID")
    depths = request.get("depths")
    if depths is None:
        depths = list(range(1, k + 1))
    if (not isinstance(depths, list) or not depths
            or any(isinstance(d, bool) or not isinstance(d, int)
                   or not 1 <= d <= k for d in depths)
            or len(set(depths)) != len(depths)):
        raise PlanHold("DEPTHS_INVALID")
    return {"token_count": n, "mtp_steps": k, "seed": seed,
            "depths": tuple(depths)}


def aligned_candidates(t: int, j: int, k_steps: int) -> Tuple[StateRef, ...]:
    """Legal aligned sources for predicting token x_t at depth j.
    The target state h0[t-1] is mandatory; draft depth s is legal only
    at index t-1-s when that index is nonnegative and s <= min(j, K)."""
    if (isinstance(t, bool) or not isinstance(t, int) or t < 1
            or isinstance(j, bool) or not isinstance(j, int) or j < 1
            or isinstance(k_steps, bool) or not isinstance(k_steps, int)
            or k_steps < 1):
        raise PlanHold("ALIGNMENT_INPUT_INVALID")
    cands = [StateRef("target", 0, t - 1, t)]
    for s in range(1, min(j, k_steps) + 1):
        i = t - 1 - s
        if i >= 0:
            cands.append(StateRef("draft", s, i, t))
    return tuple(cands)


def sample_legal(candidates: Tuple[StateRef, ...], rng: random.Random,
                 draw_id: int, flavor: str, seed: str, t: int, j: int):
    """Select one aligned source with a recorded, replayable draw.
    Returns (StateRef, ProvenanceReceipt) or Aborted on an empty set."""
    if not candidates:
        return Aborted("EMPTY_LEGAL_SET", t, j)
    labels = tuple(c.label for c in candidates)
    idx = rng.randrange(len(candidates))
    chosen = candidates[idx]
    receipt = ProvenanceReceipt(
        draw_id=draw_id, purpose="hsm_source_select", token_index=t,
        prediction_depth=j, flavor=flavor, seed=seed,
        draw_index=idx, algorithm="random.Random.randrange",
        candidates=labels, selected=chosen.label, lag=chosen.lag)
    return chosen, receipt


def plan_hsm(request) -> dict:
    """Deterministic HSM sampling plan over the requested depths.
    Uniform flavor draws one source per cell; ESR flavor first draws a
    replace decision per cell, and only replaced cells draw a source
    (kept cells use the newest legal draft state when one exists, else
    the target state). Advisory only; nothing is trained or executed."""
    base = _validate_common(request)
    if "detach_probability" in request:
        raise PlanHold("HSM_UNEXPECTED_FIELDS")
    flavor = request.get("flavor", "uniform")
    if flavor not in FLAVORS:
        raise PlanHold("FLAVOR_INVALID")
    n, k, seed, depths = (base["token_count"], base["mtp_steps"],
                          base["seed"], base["depths"])
    if flavor == "esr":
        p = request.get("esr_probability")
        if (isinstance(p, bool) or not isinstance(p, (int, float))
                or not 0.0 < p <= 1.0):
            raise PlanHold("ESR_PROBABILITY_INVALID")
    else:
        if request.get("esr_probability") is not None:
            raise PlanHold("ESR_PROBABILITY_UNEXPECTED")
    rng = random.Random("hsm|" + seed)
    cells = []
    draws = []
    aborted = None
    draw_id = 0
    for j in depths:
        for t in range(1, n + 1):
            cands = aligned_candidates(t, j, k)
            if flavor == "uniform":
                pick = sample_legal(cands, rng, draw_id, flavor, seed, t, j)
                if isinstance(pick, Aborted):
                    aborted = pick
                    break
                src, receipt = pick
                replaced = True
                draw_id += 1
                draws.append(receipt)
            else:
                draw_id += 1
                replace = rng.random() < request["esr_probability"]
                draws.append(ProvenanceReceipt(
                    draw_id=draw_id, purpose="esr_replace", token_index=t,
                    prediction_depth=j, flavor=flavor, seed=seed,
                    draw_index=int(replace), algorithm="random.Random.random",
                    candidates=("keep", "replace"),
                    selected="replace" if replace else "keep", lag=None))
                if replace:
                    draw_id += 1
                    pick = sample_legal(cands, rng, draw_id, flavor,
                                       seed, t, j)
                    if isinstance(pick, Aborted):
                        aborted = pick
                        break
                    src, receipt = pick
                    replaced = True
                    draws.append(receipt)
                else:
                    draft_cands = [c for c in cands
                                   if c.source_kind == "draft"]
                    src = draft_cands[-1] if draft_cands else cands[0]
                    replaced = False
            cells.append({
                "token_index": t, "prediction_depth": j,
                "available": [c.label for c in cands],
                "available_count": len(cands),
                "selected": src.label, "selected_kind": src.source_kind,
                "selected_lag": src.lag, "replacement_applied": replaced,
                "supervised_target_unchanged": True,
            })
        if aborted:
            break
    status = STATUS_ABORTED if aborted else STATUS_PLANNED
    plan = {
        "schema": DOMAIN.decode("ascii"),
        "plan_kind": "hsm",
        "status": status,
        "flavor": flavor,
        "token_count": n,
        "mtp_steps": k,
        "depths": list(depths),
        "seed": seed,
        "cells": cells,
        "draws": [d.to_dict() for d in draws],
        "aborted_reason": aborted.reason if aborted else None,
    }
    plan["plan_digest"] = _digest(
        b"plan", _canonical({x: plan[x] for x in
                              ("schema", "plan_kind", "status", "flavor",
                               "token_count", "mtp_steps", "depths",
                               "seed", "cells", "draws",
                               "aborted_reason")}).encode("utf-8"))
    plan.update(_honesty_fields())
    return plan


def plan_hsgd(request) -> dict:
    """Deterministic HSGD detach-mask plan: for each (depth, token)
    cell, one recorded draw decides whether the inter-step gradient
    edge and the token-embedding input edge are detached during
    training. Forward values and loss targets are unchanged by
    construction; this module plans, it does not train."""
    base = _validate_common(request)
    n, k, seed, depths = (base["token_count"], base["mtp_steps"],
                          base["seed"], base["depths"])
    if request.get("flavor") is not None or request.get(
            "esr_probability") is not None:
        raise PlanHold("HSGD_UNEXPECTED_FIELDS")
    p = request.get("detach_probability")
    if (isinstance(p, bool) or not isinstance(p, (int, float))
            or not 0.0 < p <= 1.0):
        raise PlanHold("DETACH_PROBABILITY_INVALID")
    rng = random.Random("hsgd|" + seed)
    cells = []
    draws = []
    draw_id = 0
    for j in depths:
        for t in range(1, n + 1):
            draw_id += 1
            detach = rng.random() < p
            draws.append(ProvenanceReceipt(
                draw_id=draw_id, purpose="hsgd_detach", token_index=t,
                prediction_depth=j, flavor="hsgd", seed=seed,
                draw_index=0 if detach else 1, algorithm="random.Random.random",
                candidates=("detach", "flow"), selected="detach" if detach
                else "flow", lag=j - 1 if j > 1 else None))
            cells.append({
                "token_index": t, "prediction_depth": j,
                "detach_inter_step_edge": detach,
                "detach_embedding_input_edge": detach,
                "forward_values_unchanged": True,
                "loss_targets_unchanged": True,
            })
    plan = {
        "schema": DOMAIN.decode("ascii"),
        "plan_kind": "hsgd",
        "status": STATUS_PLANNED,
        "token_count": n,
        "mtp_steps": k,
        "depths": list(depths),
        "seed": seed,
        "detach_probability": p,
        "cells": cells,
        "draws": [d.to_dict() for d in draws],
        "aborted_reason": None,
    }
    plan["plan_digest"] = _digest(
        b"plan", _canonical({x: plan[x] for x in
                             ("schema", "plan_kind", "status",
                              "token_count", "mtp_steps", "depths", "seed",
                              "detach_probability", "cells", "draws",
                              "aborted_reason")}).encode("utf-8"))
    plan.update(_honesty_fields())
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
        "measured_effect": "UNAVAILABLE",
        "acceptance_length_measured": "UNAVAILABLE",
        "speedup_claim": None,
        "energy": "UNAVAILABLE",
        "single_paper_evidence": (
            "All effect sizes cited by arXiv 2611.34092 are single-paper "
            "evidence on NVIDIA models and require replication before "
            "being treated as rules."),
        "canonical_al_definition": CANONICAL_AL_DEFINITION,
        "credit": "Stephen Lutar",
    }
