# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""specrouter v0.1.0 — position-routed cross-family speculative draft router.

THE UNDREAMED GAP this wires (estate LAP135 / arXiv 2611.34092):
HSGD-style heads help early draft positions, HSM-style heads help the tail.
Industry SOTA position-specializes with STATIC tiers:
  - HCSpec (ACL 2026, 2026.acl-long.353): two-tier horizontal cascade,
    heavy tier for early positions, light tier for later positions.
  - DART (EMNLP 2026, 2026.emnlp-main.492): parallel single-pass drafting.
  - P-EAGLE (Speculators v0.6.0 / vLLM): parallel drafting, one family.
  - SpecForge v0.3.0 (LMSYS): unifies many draft families behind one
    runtime, but family choice is static per deployment.
No verified leader routes BETWEEN draft families per-position using LIVE
acceptance telemetry. This module is that router: an online bandit per
draft position that adapts head assignment to observed acceptance, with
estate fail-closed doctrine (bad telemetry -> refuse to adapt, fall back
to prior) and incumbent-retention hysteresis (no thrash).

Lossless guarantee: routing only chooses WHICH draft head proposes; the
verifier still accepts/rejects every token, so output distribution equals
the verifier's. Routing cannot change output quality, only speed.

Pure-python, no GPU, no network: offline-testable and simulable.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

SPECROUTER_VERSION = "szl.specrouter/0.1.5"
# v0.1.1 (LAP182 repair of the merged v0.1.0, additive semantics fixes):
# (A) route() now scores incumbents and challengers with the SAME
#     cost-adjusted metric _prior_best() uses at initialization. v0.1.0
#     compared raw scores here but cost-adjusted scores at init, so a
#     challenger could flip a zero-telemetry incumbent on raw priors
#     alone (observed live: p3 flipped light->heavy with n=0 in both
#     cells). One metric everywhere; hysteresis unchanged.
# (B) observe_round() iterates the positions the caller ASSIGNED, not
#     range(max_draft_len). v0.1.0 manufactured a NO_ASSIGNMENT refusal
#     for every undrafted position on every partial-assignment round
#     (13,975 phantom refusals in one 2,000-round harness), polluting
#     the receipt's refusal count. Undrafted positions are simply not
#     observed; NO_ASSIGNMENT now fires only for an explicit None.
# (C) The scoring estimate is now a PRIOR-ANCHORED POSTERIOR MEAN
#     (sum + MIN_SAMPLES*prior) / (n + MIN_SAMPLES), not the raw EWMA.
#     An EWMA at alpha=0.20 is a ~10-draw recent-window smoother with
#     steady-state sd ~ 0.12 — measured live: a Bernoulli(0.85) cell
#     wobbled to ewma 0.999 with n=1,171 while its true mean was 0.841.
#     Feeding that noise into an argmax made draft length thrash and
#     lock in. The posterior mean is CONSISTENT (asymptotically
#     unbiased) and converges to the empirical rate; for finite n it is
#     prior-SHRUNK — biased toward the prior by design — and it stays
#     exactly at the prior below MIN_SAMPLES
#     (fail-closed doctrine unchanged). ewma_accept is kept in the
#     receipt as a recency display only, never used for decisions.
#     The old UCB exploration bonus (decaying with the cell's own n) is
#     RETIRED: a challenger that is never drafted keeps n frozen, so its
#     bonus never decayed and it could flip incumbents on thin data
#     (observed live: light@p1 flipped in on a frozen n<=25 bonus).
#     It is re-purposed as the bounded n==0 try-out of fix D below.
# (D) Scheduled challenger probes: v0.1.0's noisy EWMA accidentally let
#     challengers win rounds when the incumbent's EWMA dipped (its only
#     discovery channel). With the stable posterior mean that channel is
#     gone and the router was prior-trapped (measured: adaptive
#     accept_rate 0.612 vs static 0.694 — WORSE than static). A score-
#     bonus try-out was tried and REJECTED: it protects an unsampled
#     INCUMBENT eternally (measured: an n=0 light incumbent at p0 held
#     off a mature 0.89 heavy challenger forever because the bonus
#     inflated the incumbent's own score). Instead: every
#     PROBE_INTERVAL-th round, each position that has any telemetry
#     routes its least-sampled challenger instead of the incumbent — a
#     deterministic, bounded, receipt-counted probe that buys the
#     challenger's data without disturbing switch bookkeeping. With zero
#     telemetry the router stays strictly stationary at prior-best.
# (lambda note) The cost tiebreaker lambda=0.15 is a heuristic on
#     acceptance-vs-cost; it agrees with per-cost acceptance ratios for
#     cost ratios in ~[0.5, 2] and is disclosed as an approximation
#     outside that band.
# v0.1.2 (LAP183 kimi-audit repair — honest prose + fail-closed hardening;
# audit verdict NO_GO/12 flaws, 9 accepted after adjudication, F4 and the
# F9/F11 common-variate sub-claims rejected with code receipts):
# (E) Estimator prose made honest (audit F1): "unbiased" withdrawn —
#     the posterior mean is consistent but prior-shrunk for finite n.
#     The ESTIMAND is the unweighted mean of per-round acceptance
#     rates (each observed round counts once); a token-weighted rate is
#     a different estimand, deliberately not used (per-round weighting
#     is robust to bursty rounds and matches the per-round decision
#     cadence).
# (F) DraftHead construction fails closed (audit F8): priors must be
#     finite rates in [0, 1] on a non-empty profile; cost_per_step must
#     be finite and non-negative.
# (G) _canonical refuses non-finite floats via allow_nan=False (audit
#     F9): NaN/Inf telemetry now raises instead of emitting invalid
#     JSON into a receipt.
# v0.1.3 (LAP183 kimi-v2 N1): PositionBandit.update validates types and
# finiteness BEFORE comparisons — a string count crashed with TypeError
# and NaN/inf samples were INGESTED (NaN < 0 is False), poisoning the
# estimator permanently. Both are now MALFORMED_TELEMETRY_REFUSED.
# v0.1.4 (LAP183 kimi-v3 V3-4): SpecRouter constructor validates margin
# (finite, non-bool, >= 0 — NaN silently disabled challenger switching)
# and max_draft_len (int >= 1 — bool/float crashed later in range()).
# v0.1.5 (LAP183 kimi-v4 V4-3/V4-4): observe_round is TRANSACTIONAL —
# every assigned cell is preflight-validated BEFORE any HeadStats
# mutates, so a round with one refused cell ingests NOTHING (v0.1.4
# mutated earlier cells before a later refusal). Counts must be
# non-bool INTEGERS (token counts; 0.5-token telemetry was silently
# accepted and poisoned rate estimates with non-token semantics).
DEFAULT_MARGIN = 0.10  # challenger must beat incumbent by 10% to switch (no thrash)
DEFAULT_SWITCH_STREAK = 3  # ...and must do it for 3 consecutive rounds (anti-thrash persistence)
DEFAULT_EWMA_ALPHA = 0.20  # recency display only (receipt); NOT used for decisions
DEFAULT_MIN_SAMPLES = 8  # below this, prior (not telemetry) decides
PROBE_INTERVAL = 16  # every N-th round: route immature challengers (data-gated)


def _canonical(obj) -> str:
    # LAP183 audit F9 (G): allow_nan=False — receipts fail closed on
    # non-finite telemetry instead of emitting invalid JSON.
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)


def _sha256(obj) -> str:
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


@dataclass
class DraftHead:
    """One draft head of a speculative decoding stack.

    position_prior: prior per-position acceptance rate for this head
    (HCSpec position-decay prior: heavy heads early, light heads late).
    cost_per_step: relative draft cost per drafted token (lower is better).
    """

    head_id: str
    family: str  # e.g. "heavy-early", "light-late", "parallel-one-shot"
    position_prior: List[float]
    cost_per_step: float = 1.0

    def __post_init__(self) -> None:
        # LAP183 audit F8: malformed heads fail closed at construction —
        # NaN/out-of-range priors or non-finite costs must not reach argmax.
        if not self.position_prior:
            raise ValueError("FAIL_CLOSED: position_prior must be non-empty")
        for i, v in enumerate(self.position_prior):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
                raise ValueError(f"FAIL_CLOSED: position_prior[{i}] must be a finite rate in [0, 1]")
        if isinstance(self.cost_per_step, bool) or not math.isfinite(self.cost_per_step) or self.cost_per_step < 0:
            raise ValueError("FAIL_CLOSED: cost_per_step must be finite and >= 0")

    def prior_at(self, position: int, max_len: int) -> float:
        if position < len(self.position_prior):
            return self.position_prior[position]
        # beyond the profile: decay toward the last prior entry
        last = self.position_prior[-1] if self.position_prior else 0.0
        return max(0.0, last * (0.85 ** (position - len(self.position_prior) + 1)))


@dataclass
class HeadStats:
    """Acceptance telemetry for one (position, head) cell.

    Decisions use the prior-anchored posterior mean `estimate(prior)`
    (LAP182 fix C: the raw EWMA is a noisy ~10-draw smoother, not a rate
    estimator). ewma_accept is retained as a recency display for the
    receipt only."""

    n: int = 0
    sum_accept: float = 0.0  # sum of per-round acceptance rates
    ewma_accept: float = 0.0  # recency display only, never a decision input
    ewma_len: float = 0.0  # mean accepted tokens per draft round
    rejected_updates: int = 0  # fail-closed: corrupt telemetry refused count

    def estimate(self, prior: float) -> float:
        """Acceptance estimate: exactly the prior below MIN_SAMPLES
        (fail-closed), else the empirical mean shrunk to the prior by
        MIN_SAMPLES pseudo-counts — consistent (asymptotically
        unbiased) and low-variance; for finite n it is prior-shrunk
        (biased toward the prior) BY DESIGN. Estimand: the unweighted
        mean of per-round acceptance rates (LAP183 audit F1)."""
        if self.n < DEFAULT_MIN_SAMPLES:
            return prior
        return (self.sum_accept + DEFAULT_MIN_SAMPLES * prior) / (self.n + DEFAULT_MIN_SAMPLES)


class PositionBandit:
    """One draft position's routing cell: incumbent + challengers."""

    def __init__(self, position: int, heads: List[DraftHead], margin: float):
        self.position = position
        self.heads = {h.head_id: h for h in heads}
        self.margin = margin
        self.stats: Dict[str, HeadStats] = {h.head_id: HeadStats() for h in heads}
        self.incumbent: Optional[str] = None
        self.total_n = 0
        self.switch_events: List[Tuple[str, str, float]] = []
        self._pending: Optional[str] = None
        self._pending_wins = 0

    def _prior_best(self) -> str:
        # acceptance dominates; cost is a small tiebreaker (HCSpec decay prior)
        return max(
            self.heads.values(),
            key=lambda h: h.prior_at(self.position, 0) - 0.15 * (h.cost_per_step - 1.0),
        ).head_id

    def _utility_score(self, hid: str) -> float:
        """LAP182 fix A: ONE metric everywhere — the acceptance estimate
        (posterior mean, or exactly the prior below MIN_SAMPLES) minus the
        same cost tiebreaker _prior_best() applies. No optimism bonuses:
        challenger discovery is a scheduled probe (fix D), not a score."""
        st = self.stats[hid]
        head = self.heads[hid]
        return st.estimate(head.prior_at(self.position, 0)) - 0.15 * (head.cost_per_step - 1.0)

    def _probe_head(self) -> Optional[str]:
        """Least-sampled IMMATURE challenger (fix D). None if every
        challenger is already mature (nothing left to learn — probes stop
        at convergence, so steady-state routing carries zero probe cost)."""
        candidates = [
            hid for hid in self.stats
            if hid != self.incumbent and self.stats[hid].n < DEFAULT_MIN_SAMPLES
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda hid: (self.stats[hid].n, -self._utility_score(hid)))

    def route(self) -> str:
        if self.incumbent is None:
            self.incumbent = self._prior_best()
            return self.incumbent
        inc_score = self._utility_score(self.incumbent)
        best_challenger, best_score = None, -1.0
        for hid in self.stats:
            if hid == self.incumbent:
                continue
            s = self._utility_score(hid)
            if s > best_score:
                best_challenger, best_score = hid, s
        # incumbent-retention hysteresis: challenger must beat by margin,
        # and must keep beating it for SWITCH_STREAK consecutive rounds.
        if best_challenger and best_score > inc_score * (1.0 + self.margin):
            if best_challenger == self._pending:
                self._pending_wins += 1
            else:
                self._pending, self._pending_wins = best_challenger, 1
            if self._pending_wins >= DEFAULT_SWITCH_STREAK:
                self.switch_events.append((self.incumbent, best_challenger, round(best_score, 4)))
                self.incumbent = best_challenger
                self._pending, self._pending_wins = None, 0
        else:
            self._pending, self._pending_wins = None, 0
        return self.incumbent

    def _validate(self, head_id: str, drafted: int, accepted: int) -> Tuple[bool, str]:
        """Non-mutating validation (kimi-v4 V4-3 preflight mirror of
        update). Counts are TOKEN COUNTS: non-bool integers only
        (V4-4 — v0.1.4 silently accepted 0.5-token telemetry and let
        non-token semantics poison rate estimates)."""
        if head_id not in self.stats:
            return False, f"UNKNOWN_HEAD:{head_id}"
        if (
            isinstance(drafted, bool) or not isinstance(drafted, int)
            or isinstance(accepted, bool) or not isinstance(accepted, int)
        ):
            return False, "MALFORMED_TELEMETRY_REFUSED"
        if drafted < 0 or accepted < 0 or accepted > drafted or drafted == 0:
            return False, "CORRUPT_TELEMETRY_REFUSED"
        return True, "OK"

    def update(self, head_id: str, drafted: int, accepted: int) -> Tuple[bool, str]:
        """Fail-closed telemetry update. Returns (accepted_update, reason).

        LAP183 v0.1.3 (kimi-v2 N1): type validation BEFORE any
        comparison — v0.1.2 raised TypeError on a string count and
        INGESTED NaN/inf samples (NaN < 0 is False, NaN > d is False),
        so a non-finite sample poisoned sum_accept/ewma permanently.
        v0.1.5 (kimi-v4 V4-4): integer token counts only."""
        ok, reason = self._validate(head_id, drafted, accepted)
        if not ok:
            self.stats[head_id].rejected_updates += 1
            return ok, reason
        rate = accepted / drafted
        st = self.stats[head_id]
        st.n += 1
        st.sum_accept += rate
        st.ewma_accept = (
            rate if st.n == 1 else (1 - DEFAULT_EWMA_ALPHA) * st.ewma_accept + DEFAULT_EWMA_ALPHA * rate
        )
        st.ewma_len = (
            accepted if st.n == 1 else (1 - DEFAULT_EWMA_ALPHA) * st.ewma_len + DEFAULT_EWMA_ALPHA * accepted
        )
        self.total_n += 1
        return True, "OK"


class SpecRouter:
    """Adaptive per-position draft-head router for a speculative stack.

    Heads propose; the verifier disposes. The router's only decision is
    which head drafts at which position for the next round, based on live
    acceptance telemetry with prior fallback and hysteresis.
    """

    def __init__(
        self,
        heads: List[DraftHead],
        max_draft_len: int = 8,
        margin: float = DEFAULT_MARGIN,
    ):
        if not heads:
            raise ValueError("FAIL_CLOSED: router requires at least one draft head")
        # LAP183 v0.1.4 (kimi-v3 V3-4): margin and max_draft_len validated
        # at construction — NaN margin makes every hysteresis comparison
        # False and silently disables challenger switching forever; a
        # bool/float max_draft_len crashed later in range().
        if (
            isinstance(margin, bool)
            or not isinstance(margin, (int, float))
            or not math.isfinite(margin)
            or margin < 0
        ):
            raise ValueError("FAIL_CLOSED: margin must be a finite number >= 0")
        if isinstance(max_draft_len, bool) or not isinstance(max_draft_len, int) or max_draft_len < 1:
            raise ValueError("FAIL_CLOSED: max_draft_len must be an int >= 1")
        ids = [h.head_id for h in heads]
        if len(set(ids)) != len(ids):
            raise ValueError("FAIL_CLOSED: duplicate head_id in registry")
        self.heads = {h.head_id: h for h in heads}
        self.max_draft_len = max_draft_len
        self.bandits = {p: PositionBandit(p, heads, margin) for p in range(max_draft_len)}
        self.refusals: List[str] = []
        self._rounds = 0
        self.probe_rounds = 0

    def route_round(self) -> Dict[int, str]:
        """Assignment for the next draft round: position -> head_id.

        Every PROBE_INTERVAL-th round (counting from 1), each position
        with any telemetry routes its least-sampled CHALLENGER instead of
        its incumbent (fix D: bounded deterministic discovery). Probes
        do not touch switch bookkeeping; the incumbent resumes next
        round. With zero telemetry everywhere, routing is stationary at
        prior-best."""
        probe = self._rounds > 0 and self._rounds % PROBE_INTERVAL == 0
        assignment: Dict[int, str] = {}
        probed_any = False
        for p in range(self.max_draft_len):
            bandit = self.bandits[p]
            if probe and bandit.total_n > 0 and bandit.incumbent is not None:
                head = bandit._probe_head()
                if head is not None:
                    assignment[p] = head
                    probed_any = True
                    continue
            assignment[p] = bandit.route()
        self._rounds += 1
        if probed_any:
            self.probe_rounds += 1
        return assignment

    def observe_round(
        self, assignment: Dict[int, str], drafted: Dict[int, int], accepted: Dict[int, int]
    ) -> Dict[int, Tuple[bool, str]]:
        """Feed verified acceptance back for the positions the caller
        ASSIGNED this round. Fail-closed per cell.

        LAP182 fix B: iterates assignment, not range(max_draft_len).
        Positions absent from the assignment were not drafted this round
        and are not observed — v0.1.0 manufactured a NO_ASSIGNMENT
        refusal for each of them on every partial round (phantom
        refusals polluting the receipt). NO_ASSIGNMENT now fires only
        for an assignment entry whose head is explicitly None.

        LAP183 v0.1.5 (kimi-v4 V4-3): TRANSACTIONAL — every assigned cell
        is preflight-validated BEFORE any HeadStats mutates. A round
        with one refused cell ingests NOTHING (v0.1.4 mutated earlier
        cells in sorted order before a later cell's refusal)."""
        outcomes: Dict[int, Tuple[bool, str]] = {}
        cells: List[Tuple[int, str, int, int]] = []
        for p in sorted(assignment, key=lambda x: (isinstance(x, (str, bytes)), x)):
            if not isinstance(p, int) or isinstance(p, bool):
                outcomes[p] = (False, "BAD_POSITION")
                self.refusals.append(f"{p!r}:BAD_POSITION")
                continue
            if not 0 <= p < self.max_draft_len:
                outcomes[p] = (False, "POSITION_OUT_OF_RANGE")
                self.refusals.append(f"p{p}:POSITION_OUT_OF_RANGE")
                continue
            hid = assignment.get(p)
            if hid is None:
                outcomes[p] = (False, "NO_ASSIGNMENT")
                self.refusals.append(f"p{p}:NO_ASSIGNMENT")
                continue
            cells.append((p, hid, drafted.get(p, 0), accepted.get(p, 0)))
        preflight = [(p, hid, d, a, *self.bandits[p]._validate(hid, d, a))
                     for p, hid, d, a in cells]
        if any(not ok for _, _, _, _, ok, _ in preflight):
            # all-or-nothing: refuse the round without mutating any
            # ESTIMATE (n, sum_accept, ewma). rejected_updates is a
            # refusal COUNTER, not an estimate — it still increments per
            # refused cell so the per-head fail-closed observability the
            # v0.1.3 rail asserts survives the transactional rewrite.
            # A preflight-OK cell is NOT ingested either; reporting
            # (True, "OK") for it would be manufactured green, so it
            # returns VALID_BUT_ROUND_VOIDED (planner N2 doctrine).
            for p, hid, d, a, ok, reason in preflight:
                if ok:
                    outcomes[p] = (False, "VALID_BUT_ROUND_VOIDED")
                    continue
                outcomes[p] = (False, reason)
                self.refusals.append(f"p{p}:{reason}")
                st = self.bandits[p].stats.get(hid)
                if st is not None:
                    st.rejected_updates += 1
            return outcomes
        for p, hid, d, a in cells:
            ok, reason = self.bandits[p].update(hid, d, a)
            outcomes[p] = (ok, reason)
        return outcomes

    def receipt(self) -> dict:
        """Portable routing receipt (content-free: no prompts, no tokens)."""
        body = {
            "spec": SPECROUTER_VERSION,
            "max_draft_len": self.max_draft_len,
            "heads": [
                {"head_id": h.head_id, "family": h.family, "cost_per_step": h.cost_per_step}
                for h in self.heads.values()
            ],
            "positions": {
                str(p): {
                    "incumbent": b.incumbent,
                    "total_n": b.total_n,
                    "stats": {
                        hid: {
                            "n": st.n,
                            "sum_accept": round(st.sum_accept, 6),
                            "ewma_accept": round(st.ewma_accept, 6),
                            "ewma_len": round(st.ewma_len, 6),
                            "rejected_updates": st.rejected_updates,
                        }
                        for hid, st in b.stats.items()
                    },
                    "switches": b.switch_events,
                }
                for p, b in self.bandits.items()
            },
            "refusals": len(self.refusals),
            "probe_rounds": self.probe_rounds,
        }
        body["content_sha256"] = _sha256({k: v for k, v in body.items()})
        body["emitted_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(0))  # deterministic
        return body


def simulate(
    router: SpecRouter,
    accept_fn: Callable[[int, str, int], int],
    rounds: int,
) -> Dict[str, float]:
    """Offline simulator: accept_fn(position, head_id, round) -> accepted tokens (0..1 step).

    Returns cumulative metrics. Used by tests and CI to prove routing
    converges to the per-position optimal head.
    """
    total_accepted = 0
    total_drafts = 0
    for r in range(rounds):
        assignment = router.route_round()
        drafted = {p: 1 for p in assignment}
        accepted = {p: accept_fn(p, hid, r) for p, hid in assignment.items()}
        accepted = {p: max(0, min(1, a)) for p, a in accepted.items()}
        router.observe_round(assignment, drafted, accepted)
        total_accepted += sum(accepted.values())
        total_drafts += len(assignment)
    return {
        "accept_rate": total_accepted / max(1, total_drafts),
        "accepted_tokens": total_accepted,
    }
