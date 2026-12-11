# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""reachability.py — RCCP: Reachability-Calibrated Conformal Planning (LAP190).

Version: szl.specdecode.reachability/0.1.0

Stacks ON TOP of specrouter_adaptive.py v0.2.4 (RoutedDraftPlanner) and
specrouter.py v0.1.5 (SpecRouter); neither is modified. RCCP is
PROPOSE-ONLY: it chooses which head proposes which draft position and how
many positions to draft; the verifier still accepts/rejects every token,
so the output distribution is unchanged.

Defect attacked (LAP183/LAP189 audit of the merged planner): positions
5-7 had n=16/6/3 observations with point estimates 0.7167/0.38/0.35
against truth 0.88/0.90/0.92. Greedy point-estimate planning cannot
distinguish a genuinely bad deep window from a starved one (prior-bound
cells look bad), so deep cells stay starved: exploration recovery is
CONDITIONAL on chain reach, which rarely happens deep. RCCP plans with
Jeffreys LOWER confidence bounds (starved cells keep uninformative, wide prior-anchored
lower bounds; mature cells get tight conservative ones), prices
exploration by expected information value (interval-width reduction where
the chain can actually reach), and attests the calibration state in the
decision chain.

Honesty notes (estate doctrine):
- Utility is MODELED utility only (exact chain expectation under Jeffreys
  lower bounds divided by modeled cost). No speedup claim is made or
  implied; no GPU kernel claim.
- Receipts are content-free: no prompts, no tokens, no model weights.
- The decision chain is tamper-EVIDENT, not tamper-RESISTANT: any edit to
  a record breaks every later digest, but there is no signer identity or
  signature; anyone can construct a self-consistent chain for fabricated
  decisions.
- audit_coverage is a pure DIAGNOSTIC: it never gates a plan.
- Unreached-but-paid positions are CENSORED, never acceptance failures.

Falsifier (pre-registered): >2% median utility loss vs v0.2 over 100
paired seeds = abandon RCCP.

Pure python stdlib only (hashlib, json, math, random, typing,
collections). No scipy, no numpy.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import deque
from typing import Dict, List, Optional, Tuple

from szl_specdecode._adaptive import AdaptiveError
from szl_specdecode.specrouter import (
    DEFAULT_MIN_SAMPLES,
    _canonical,
)
from szl_specdecode.specrouter_adaptive import (
    EXPLORATION_FLOOR,
    GENESIS,
    MAX_CHAIN_RECORDS,
    RoutedDraftPlanner,
    _decision_digest,
    verify_decision_chain,
)

RCCP_VERSION = "szl.specdecode.reachability/0.1.0"


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


class ReachabilityLedger:
    """Per-(position, head) reachability/acceptance ledger with censoring.

    The central censoring invariant: an unreached-but-paid position is
    NEVER a success or failure for acceptance stats. It is recorded as a
    censored raw event (for the censoring digest) and increments only
    n_planned/n_paid, never n_reached/n_accepted.
    """

    def __init__(self, max_events: int = 4096):
        if not _is_int(max_events) or max_events < 1:
            raise AdaptiveError("BAD_MAX_EVENTS", "max_events must be an int >= 1")
        self.max_events = max_events
        self._stats: Dict[Tuple[int, str], Dict[str, int]] = {}
        self._events = deque(maxlen=max_events)

    def record(
        self,
        round: int,
        position: int,
        head: str,
        planned: bool,
        paid: bool,
        reached: bool,
        accepted,
        policy_digest: str,
        censor_reason=None,
    ) -> None:
        """Record one planned position. Fail-closed: raises AdaptiveError
        with a reason code on any malformed field; nothing is mutated."""
        if not _is_int(round) or round < 0:
            raise AdaptiveError("BAD_ROUND", "round must be a non-bool int >= 0")
        if not _is_int(position) or position < 0:
            raise AdaptiveError("BAD_POSITION", "position must be a non-bool int >= 0")
        if not isinstance(head, str):
            raise AdaptiveError("BAD_HEAD", "head must be a str")
        for name, value in (("planned", planned), ("paid", paid), ("reached", reached)):
            if not isinstance(value, bool):
                raise AdaptiveError("BAD_FLAG", f"{name} must be an actual bool")
        if reached:
            if not _is_int(accepted) or accepted not in (0, 1):
                raise AdaptiveError(
                    "BAD_ACCEPTED", "reached positions require accepted in (0, 1)"
                )
        else:
            if accepted is not None:
                raise AdaptiveError(
                    "BAD_ACCEPTED", "unreached positions must carry accepted=None"
                )
        if not isinstance(policy_digest, str) or len(policy_digest) != 64:
            raise AdaptiveError(
                "BAD_POLICY_DIGEST", "policy_digest must be a 64-char hex string"
            )
        try:
            int(policy_digest, 16)
        except ValueError:
            raise AdaptiveError(
                "BAD_POLICY_DIGEST", "policy_digest must be a 64-char hex string"
            )
        if censor_reason is not None and not isinstance(censor_reason, str):
            raise AdaptiveError("BAD_CENSOR_REASON", "censor_reason must be a str or None")

        reason = censor_reason
        if paid and not reached and reason is None:
            reason = "unreached"

        key = (position, head)
        st = self._stats.get(key)
        if st is None:
            st = {"n_planned": 0, "n_paid": 0, "n_reached": 0, "n_accepted": 0}
            self._stats[key] = st
        if planned:
            st["n_planned"] += 1
        if paid:
            st["n_paid"] += 1
        if reached:
            st["n_reached"] += 1
            st["n_accepted"] += int(accepted)

        self._events.append(
            {
                "round": round,
                "position": position,
                "head": head,
                "planned": planned,
                "paid": paid,
                "reached": reached,
                "accepted": accepted if reached else None,
                "policy_digest": policy_digest,
                "censor_reason": reason,
            }
        )

    def stats(self, position: int, head: str) -> dict:
        """Sufficient stats for one cell; zeros if unseen."""
        st = self._stats.get((position, head))
        if st is None:
            return {"n_planned": 0, "n_paid": 0, "n_reached": 0, "n_accepted": 0}
        return dict(st)

    def cells(self) -> List[Tuple[int, str]]:
        """All (position, head) cells ever recorded, sorted."""
        return sorted(self._stats.keys())

    def censoring_digest(self) -> str:
        """sha256 hex of the canonical JSON of the bounded raw event list
        (oldest first). Attests the censoring state, not its correctness."""
        return _sha256_hex(_canonical(list(self._events)))


class ConditionalAcceptanceCalibrator:
    """Jeffreys beta-binomial calibration of CONDITIONAL acceptance.

    Posterior for a cell: Beta(n_accepted + 0.5, n_reached - n_accepted
    + 0.5); with n_reached == 0 this is the prior-only Beta(0.5, 0.5).
    Quantiles use the regularized incomplete beta function (Numerical
    Recipes continued-fraction betacf/betai) inverted by bisection.
    Deterministic; stdlib only.
    """

    CALIBRATION_VERSION = "jeffreys-beta-binomial/1"

    def __init__(self, ledger: ReachabilityLedger, confidence: float = 0.95):
        if (
            not _is_finite_number(confidence)
            or not 0.0 < float(confidence) < 1.0
        ):
            raise AdaptiveError("BAD_CONFIDENCE", "confidence must be finite with 0 < c < 1")
        self.ledger = ledger
        self.confidence = float(confidence)

    # -- incomplete beta (Numerical Recipes betacf/betai) -----------------

    @staticmethod
    def _betacf(a: float, b: float, x: float) -> float:
        maxit = 300
        eps = 3.0e-14
        fpmin = 1.0e-300
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < fpmin:
            d = fpmin
        d = 1.0 / d
        h = d
        for m in range(1, maxit + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + aa / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + aa / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            de = d * c
            h *= de
            if abs(de - 1.0) < eps:
                break
        return h

    @classmethod
    def _betai(cls, a: float, b: float, x: float) -> float:
        """Regularized incomplete beta I_x(a, b)."""
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        bt = math.exp(
            math.lgamma(a + b)
            - math.lgamma(a)
            - math.lgamma(b)
            + a * math.log(x)
            + b * math.log1p(-x)
        )
        if x < (a + 1.0) / (a + b + 2.0):
            return bt * cls._betacf(a, b, x) / a
        return 1.0 - bt * cls._betacf(b, a, 1.0 - x) / b

    @classmethod
    def _beta_quantile(cls, a: float, b: float, q: float) -> float:
        """Inverse CDF of Beta(a, b) at q by bisection to 1e-12
        (max 200 iterations). Deterministic."""
        if q <= 0.0:
            return 0.0
        if q >= 1.0:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if cls._betai(a, b, mid) < q:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-12:
                break
        return 0.5 * (lo + hi)

    def _posterior(self, position: int, head: str) -> Tuple[float, float]:
        st = self.ledger.stats(position, head)
        n_reached = st["n_reached"]
        n_accepted = st["n_accepted"]
        return n_accepted + 0.5, n_reached - n_accepted + 0.5

    def jeffreys_lower(self, position: int, head: str) -> float:
        """Jeffreys posterior quantile at (1 - confidence): the lower
        confidence bound used for conservative planning."""
        a, b = self._posterior(position, head)
        return self._beta_quantile(a, b, 1.0 - self.confidence)

    def posterior_mean(self, position: int, head: str) -> float:
        st = self.ledger.stats(position, head)
        return (st["n_accepted"] + 0.5) / (st["n_reached"] + 1.0)

    def interval_width(self, position: int, head: str) -> float:
        """Width of the one-sided interval: quantile_at(confidence) minus
        jeffreys_lower. Both quantiles use the same inversion."""
        a, b = self._posterior(position, head)
        upper = self._beta_quantile(a, b, self.confidence)
        lower = self._beta_quantile(a, b, 1.0 - self.confidence)
        return upper - lower

    def audit_coverage(self, cells, true_rates) -> dict:
        """DIAGNOSTIC ONLY — never gates a plan. Empirical fraction of
        cells whose true rate >= jeffreys_lower; ok = empirical >=
        confidence - 0.05."""
        total = 0
        covered = 0
        for cell in cells:
            position, head = cell
            if cell not in true_rates:
                continue
            rate = true_rates[cell]
            if not _is_finite_number(rate) or not 0.0 <= float(rate) <= 1.0:
                continue
            total += 1
            if float(rate) >= self.jeffreys_lower(position, head):
                covered += 1
        empirical = covered / total if total else 0.0
        return {
            "cells": total,
            "covered": covered,
            "empirical": empirical,
            "confidence": self.confidence,
            "ok": bool(total) and empirical >= self.confidence - 0.05,
            "diagnostic_only": True,
        }


def calibrated_window_utility(
    calibrator: ConditionalAcceptanceCalibrator,
    heads_for_positions: list,
    draft_costs: list,
    cost_verify: float,
    k: int,
) -> float:
    """Modeled utility of drafting the first k positions under Jeffreys
    LOWER bounds: E_chain / (sum(draft_costs[:k]) + cost_verify), with
    E_chain = sum_{p<k} prod_{q<=p} l_q. Modeled utility only — no
    speedup claim."""
    if not _is_finite_number(cost_verify) or float(cost_verify) < 0.0:
        raise AdaptiveError("BAD_COST", "cost_verify must be finite and >= 0")
    if not _is_int(k) or k < 1:
        raise AdaptiveError("BAD_K", "k must be an int >= 1")
    lowers: List[float] = []
    for p in range(k):
        l_p = calibrator.jeffreys_lower(p, heads_for_positions[p])
        if not _is_finite_number(l_p) or not 0.0 < float(l_p) < 1.0:
            raise AdaptiveError(
                "CALIBRATION_INVALID", f"lower bound at position {p} not in (0, 1)"
            )
        lowers.append(float(l_p))
    chain = 0.0
    reach = 1.0
    for l_p in lowers:
        reach *= l_p
        chain += reach
    denom = sum(draft_costs[:k]) + float(cost_verify)
    if not _is_finite_number(denom) or denom <= 0.0:
        raise AdaptiveError("BAD_COST", "window cost must be finite and > 0")
    return chain / denom


class CalibratedPlanner:
    """RCCP planner: reachability-calibrated conformal planning on top of
    RoutedDraftPlanner v0.2.4 (wrapped, unmodified).

    Propose-only; modeled utility only; the decision chain is
    tamper-evident, not tamper-resistant. plan_round NEVER raises: any
    failure falls back to the v0.2.4-style point-estimate greedy plan,
    then to a k_min prior-best plan, with the reason attested.
    """

    def __init__(
        self,
        planner: RoutedDraftPlanner,
        confidence: float = 0.95,
        seed=None,
    ):
        self.planner = planner
        self.ledger = ReachabilityLedger()
        self.calibrator = ConditionalAcceptanceCalibrator(self.ledger, confidence=confidence)
        self.confidence = self.calibrator.confidence
        self._rng = random.Random(seed if seed is not None else 0)
        self.chain: List[dict] = []
        self.chain_head = GENESIS
        self.chain_anchor = GENESIS
        self.rounds_planned = 0
        self.explored_rounds = 0
        self.mode_counts: Dict[str, int] = {}
        self.fallback_counts: Dict[str, int] = {}
        self.ledger_refusals = 0
        self.ledger_refusal_reasons: Dict[str, int] = {}
        self._last_interval_digest = _sha256_hex(_canonical({}))

    @property
    def router(self):
        """Delegate to the wrapped planner's router (integration surface:
        simulate_planned and the benches access planner.router)."""
        return self.planner.router

    @property
    def cost_verify(self):
        """Delegate to the wrapped planner's verify cost."""
        return self.planner.cost_verify

    # -- planning helpers -------------------------------------------------

    def _observed_frontier(self, assignment: Dict[int, str]) -> int:
        """Deepest contiguous position with MATURE telemetry for its
        assigned head (-1 if none). Identical semantics to v0.2.4."""
        frontier = -1
        for p in range(self.planner.k_max):
            hid = assignment.get(p)
            if (
                hid is not None
                and self.planner.router.bandits[p].stats[hid].n >= DEFAULT_MIN_SAMPLES
            ):
                frontier = p
            else:
                break
        return frontier

    def _head_for(self, assignment: Dict[int, str], p: int) -> str:
        hid = assignment.get(p)
        if hid is None:
            hid = self.planner.router.bandits[p]._prior_best()
        return hid

    def _draft_costs(self, assignment: Dict[int, str], k: int) -> List[float]:
        return [
            self.planner.router.heads[self._head_for(assignment, p)].cost_per_step
            for p in range(k)
        ]

    def _utility(self, assignment: Dict[int, str], k: int) -> float:
        heads = [self._head_for(assignment, p) for p in range(k)]
        costs = self._draft_costs(assignment, k)
        return calibrated_window_utility(
            self.calibrator, heads, costs, self.planner.cost_verify, k
        )

    def _information_value(self, assignment: Dict[int, str], k: int, frontier: int) -> float:
        """Expected information value of window k: interval-width
        reduction where the chain can actually reach, weighted by the
        posterior-mean reach probability, minus the extra draft cost of
        positions k_min..k-1. Modeled value only."""
        value = 0.0
        for p in range(frontier + 1, k):
            head = self._head_for(assignment, p)
            width = self.calibrator.interval_width(p, head)
            reach = 1.0
            for q in range(0, p + 1):
                reach *= self.calibrator.posterior_mean(q, self._head_for(assignment, q))
            value += width * reach
        extra_cost = 0.0
        for p in range(self.planner.k_min, k):
            extra_cost += self.planner.router.heads[
                self._head_for(assignment, p)
            ].cost_per_step
        return value - extra_cost

    def _point_estimate_fallback(self) -> dict:
        """Replicate v0.2.4 plan_round greedy logic (point estimates,
        frontier cap, routed + static candidates, ties -> routed) using
        wrapped._window_utility and wrapped._draft_cost. No exploration
        draw; the wrapped planner's rng is never touched."""
        w = self.planner
        assignment = w.router.route_round()
        greedy_cap = max(w.k_min, min(w.k_max, self._observed_frontier(assignment) + 2))
        best = None
        for k in range(w.k_min, greedy_cap + 1):
            a_hat, utility = w._window_utility(assignment, k)
            if best is None or utility > best[0]:
                cost = sum(w._draft_cost(assignment, p) for p in range(k))
                best = (utility, k, a_hat, cost, assignment)
        for head in w.router.heads.values():
            uniform = {p: head.head_id for p in range(w.k_max)}
            for k in range(w.k_min, greedy_cap + 1):
                a_hat, utility = w._window_utility(uniform, k)
                if utility > best[0]:
                    cost = sum(w._draft_cost(uniform, p) for p in range(k))
                    best = (utility, k, a_hat, cost, uniform)
        if best is None:
            raise AdaptiveError("FALLBACK_EMPTY", "no point-estimate candidate")
        utility, k, a_hat, cost, chosen = best
        return {
            "k": k,
            "assignment": {p: chosen[p] for p in range(k)},
            "mode": "fallback:point",
            "explored": False,
            "a_hat": a_hat,
            "cost_draft": cost,
            "utility": utility,
        }

    def _kmin_fallback(self) -> dict:
        w = self.planner
        k = w.k_min
        chosen = {p: w.router.bandits[p]._prior_best() for p in range(k)}
        cost = 0.0
        for p in range(k):
            cost += w.router.heads[chosen[p]].cost_per_step
        return {
            "k": k,
            "assignment": chosen,
            "mode": "fallback:kmin",
            "explored": False,
            "a_hat": 0.0,
            "cost_draft": cost,
            "utility": 0.0,
        }

    # -- planning ----------------------------------------------------------

    def plan_round(self) -> dict:
        """RCCP plan. Never raises; every decision (including fallbacks
        and exploration) is attested in the RCCP chain."""
        w = self.planner
        fallback: Optional[str] = None
        exploration_value = 0.0
        try:
            # a. routed assignment (v0.2 router, unmodified)
            assignment = w.router.route_round()
            # b. frontier-gated greedy cap (v0.2.4 semantics)
            frontier = self._observed_frontier(assignment)
            greedy_cap = max(w.k_min, min(w.k_max, frontier + 2))
            # c. candidates: routed then static uniform; ties -> first (routed)
            best = None  # (utility, mode, k, assignment)
            for k in range(w.k_min, greedy_cap + 1):
                utility = self._utility(assignment, k)
                if best is None or utility > best[0]:
                    best = (utility, "routed", k, assignment)
            for head in w.router.heads.values():
                uniform = {p: head.head_id for p in range(w.k_max)}
                for k in range(w.k_min, greedy_cap + 1):
                    utility = self._utility(uniform, k)
                    if utility > best[0]:
                        best = (utility, f"static:{head.head_id}", k, uniform)
            if best is None:
                raise AdaptiveError("NO_CANDIDATE", "no calibrated candidate")
            utility, mode, k, chosen = best
            explored = False
            # d. calibrated exploration (replaces blind epsilon)
            eps = max(EXPLORATION_FLOOR, 1.0 / math.sqrt(self.rounds_planned + 1))
            if w.k_max > w.k_min and self._rng.random() < eps:
                best_iv = None
                best_k = w.k_max
                for cand_k in range(w.k_min, w.k_max + 1):
                    iv = self._information_value(chosen, cand_k, frontier)
                    if best_iv is None or iv > best_iv:
                        best_iv = iv
                        best_k = cand_k
                if best_iv is None or best_iv <= 0.0:
                    best_k = w.k_max
                    best_iv = 0.0
                k = best_k
                exploration_value = float(best_iv)
                explored = True
                mode = "explore-cal:" + mode
                utility = self._utility(chosen, k)
            chosen_assignment = {p: self._head_for(chosen, p) for p in range(k)}
            cost = sum(self._draft_costs(chosen, k))
            means = [
                self.calibrator.posterior_mean(p, chosen_assignment[p]) for p in range(k)
            ]
            a_hat = sum(means) / k
            reach_probability = 1.0
            for m in means:
                reach_probability *= m
            lowers = {
                str(p): round(self.calibrator.jeffreys_lower(p, chosen_assignment[p]), 9)
                for p in range(k)
            }
            interval_digest = _sha256_hex(_canonical(lowers))
        except Exception as exc:  # fail-closed: never crash on bad data
            fallback = self._reason_of(exc)
            try:
                base = self._point_estimate_fallback()
            except Exception as exc2:
                fallback = self._reason_of(exc2)
                base = self._kmin_fallback()
            k = base["k"]
            chosen_assignment = dict(base["assignment"])
            mode = base["mode"]
            explored = False
            exploration_value = 0.0
            cost = base["cost_draft"]
            utility = base["utility"]
            a_hat = base["a_hat"]
            reach_probability = 0.0
            try:
                means = [
                    self.calibrator.posterior_mean(p, chosen_assignment[p])
                    for p in range(k)
                ]
                reach_probability = 1.0
                for m in means:
                    reach_probability *= m
                lowers = {
                    str(p): round(
                        self.calibrator.jeffreys_lower(p, chosen_assignment[p]), 9
                    )
                    for p in range(k)
                }
                interval_digest = _sha256_hex(_canonical(lowers))
            except Exception:
                interval_digest = _sha256_hex(_canonical({}))

        self._last_interval_digest = interval_digest
        decision = {
            "spec": RCCP_VERSION,
            "round": self.rounds_planned,
            "mode": mode,
            "explored": explored,
            "k": k,
            "assignment": {str(p): chosen_assignment[p] for p in range(k)},
            "a_hat": round(a_hat, 6),
            "cost_draft": round(cost, 6),
            "utility": round(utility, 8),
            "calibration_version": self.calibrator.CALIBRATION_VERSION,
            "confidence": self.confidence,
            "interval_digest": interval_digest,
            "censoring_digest": self.ledger.censoring_digest(),
            "planned_reach_probability": round(reach_probability, 9),
            "exploration_value": round(exploration_value, 9),
            "fallback": fallback,
        }
        digest = _decision_digest(self.chain_head, decision)
        self.chain.append({"parent": self.chain_head, "digest": digest, "decision": decision})
        self.chain_head = digest
        self.rounds_planned += 1
        self.explored_rounds += 1 if explored else 0
        self.mode_counts[mode] = self.mode_counts.get(mode, 0) + 1
        if fallback is not None:
            self.fallback_counts[fallback] = self.fallback_counts.get(fallback, 0) + 1
        if len(self.chain) > MAX_CHAIN_RECORDS:
            # F3-style trim: the dropped prefix's head digest is committed
            # to chain_anchor; verification runs against the anchor.
            dropped = self.chain[: len(self.chain) - MAX_CHAIN_RECORDS]
            self.chain_anchor = dropped[-1]["digest"]
            self.chain = self.chain[-MAX_CHAIN_RECORDS:]
        return {
            "k": k,
            "assignment": dict(chosen_assignment),
            "mode": mode,
            "explored": explored,
            "a_hat": round(a_hat, 6),
            "cost_draft": cost,
            "utility": round(utility, 8),
            "calibration_version": self.calibrator.CALIBRATION_VERSION,
            "confidence": self.confidence,
            "interval_digest": interval_digest,
            "censoring_digest": decision["censoring_digest"],
            "planned_reach_probability": round(reach_probability, 9),
            "exploration_value": round(exploration_value, 9),
            "fallback": fallback,
            "_rccp_digest": digest,
        }

    @staticmethod
    def _reason_of(exc: Exception) -> str:
        if isinstance(exc, AdaptiveError):
            reason = getattr(exc, "reason", None)
            if isinstance(reason, str) and reason:
                return reason
            args = getattr(exc, "args", ())
            if args:
                return str(args[0]).split(":", 1)[0]
            return "ADAPTIVE_ERROR"
        return f"{type(exc).__name__}:{exc}"

    # -- observation -------------------------------------------------------

    def observe_round(self, plan: dict, drafted: dict, accepted: dict) -> dict:
        """Record reachability/censoring into the ledger, THEN delegate to
        the wrapped planner. A ledger validation error never breaks the
        wrapped update: it is counted as a refusal instead. Unreached
        positions are censored, never acceptance failures."""
        try:
            k = plan["k"]
            assignment = plan["assignment"]
            policy_digest = plan.get("_rccp_digest", GENESIS)
            if not isinstance(policy_digest, str) or len(policy_digest) != 64:
                policy_digest = GENESIS
            round_index = max(0, self.rounds_planned - 1)
            prefix_death = False
            for p in range(k):
                hid = assignment.get(p, assignment.get(str(p)))
                d = drafted.get(p, drafted.get(str(p), 0))
                reached = isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0
                if reached:
                    if p in accepted:
                        a = accepted[p]
                    else:
                        a = accepted.get(str(p))
                    acc = a
                else:
                    acc = None
                if not reached:
                    censor = "prefix_death" if prefix_death else "unreached"
                else:
                    censor = None
                try:
                    self.ledger.record(
                        round_index,
                        p,
                        hid,
                        True,
                        True,
                        bool(reached),
                        acc,
                        policy_digest,
                        censor_reason=censor,
                    )
                except Exception as exc:
                    self.ledger_refusals += 1
                    reason = self._reason_of(exc)
                    self.ledger_refusal_reasons[reason] = (
                        self.ledger_refusal_reasons.get(reason, 0) + 1
                    )
                if reached and acc == 0:
                    prefix_death = True
        except Exception as exc:
            self.ledger_refusals += 1
            reason = self._reason_of(exc)
            self.ledger_refusal_reasons[reason] = (
                self.ledger_refusal_reasons.get(reason, 0) + 1
            )
        clean_plan = {key: value for key, value in plan.items() if key != "_rccp_digest"}
        return self.planner.observe_round(clean_plan, drafted, accepted)

    # -- receipts ----------------------------------------------------------

    def receipt(self) -> dict:
        """Wrapped receipt additively extended with the RCCP calibration
        state. Content-free; the chain is tamper-evident, not
        tamper-resistant."""
        body = self.planner.receipt()
        ok, reason = verify_decision_chain(self.chain, self.chain_anchor)
        ledger_cells: Dict[str, dict] = {}
        deep_cell_reached = 0
        for position, head in self.ledger.cells():
            st = self.ledger.stats(position, head)
            ledger_cells[f"{position}:{head}"] = st
            if position >= 5:
                deep_cell_reached += st["n_reached"]
        body["rccp"] = {
            "spec": RCCP_VERSION,
            "calibration_version": self.calibrator.CALIBRATION_VERSION,
            "confidence": self.confidence,
            "rounds_planned": self.rounds_planned,
            "explored_rounds": self.explored_rounds,
            "mode_counts": dict(self.mode_counts),
            "fallback_counts": dict(self.fallback_counts),
            "ledger_refusals": self.ledger_refusals,
            "ledger_refusal_reasons": dict(self.ledger_refusal_reasons),
            "ledger": ledger_cells,
            "deep_cell_reached": deep_cell_reached,
            "interval_digest": self._last_interval_digest,
            "censoring_digest": self.ledger.censoring_digest(),
            "chain_head": self.chain_head,
            "chain_anchor": self.chain_anchor,
            "chain_verified": ok,
            "chain_verify_reason": reason,
            "chain_len": len(self.chain),
            "wrapped_content_sha256": body["content_sha256"],
        }
        # additive-integrity: the wrapped receipt's content_sha256 attests only
        # the wrapped body; recompute over the EXTENDED body and keep the
        # wrapped digest inside the rccp block.
        del body["content_sha256"]
        body["content_sha256"] = _sha256_hex(_canonical(body))
        return body

    def decision_chain(self) -> dict:
        """Chain export for external verification (content-free): the
        retained records plus the anchor digest they verify against
        (GENESIS when nothing was trimmed)."""
        return json.loads(json.dumps({"anchor": self.chain_anchor, "records": self.chain}))