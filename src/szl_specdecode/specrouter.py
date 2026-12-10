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

SPECROUTER_VERSION = "szl.specrouter/0.1.0"
DEFAULT_MARGIN = 0.10  # challenger must beat incumbent by 10% to switch (no thrash)
DEFAULT_SWITCH_STREAK = 3  # ...and must do it for 3 consecutive rounds (anti-thrash persistence)
DEFAULT_EWMA_ALPHA = 0.20  # recency-weighted acceptance tracking
DEFAULT_UCB_C = 0.70  # exploration coefficient
DEFAULT_MIN_SAMPLES = 8  # below this, prior (not telemetry) decides


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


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

    def prior_at(self, position: int, max_len: int) -> float:
        if position < len(self.position_prior):
            return self.position_prior[position]
        # beyond the profile: decay toward the last prior entry
        last = self.position_prior[-1] if self.position_prior else 0.0
        return max(0.0, last * (0.85 ** (position - len(self.position_prior) + 1)))


@dataclass
class HeadStats:
    """EWMA acceptance telemetry for one (position, head) cell."""

    n: int = 0
    ewma_accept: float = 0.0
    ewma_len: float = 0.0  # mean accepted tokens per draft round
    rejected_updates: int = 0  # fail-closed: corrupt telemetry refused count

    def score(self, prior: float, ucb_c: float, total_n: int) -> float:
        if self.n < DEFAULT_MIN_SAMPLES:
            return prior  # fail-closed to prior until telemetry suffices
        explore = ucb_c * math.sqrt(math.log(max(total_n, 2)) / self.n)
        return self.ewma_accept + explore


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

    def route(self) -> str:
        if self.incumbent is None:
            self.incumbent = self._prior_best()
            return self.incumbent
        inc_score = self.stats[self.incumbent].score(
            self.heads[self.incumbent].prior_at(self.position, 0),
            DEFAULT_UCB_C,
            self.total_n,
        )
        best_challenger, best_score = None, -1.0
        for hid, st in self.stats.items():
            if hid == self.incumbent:
                continue
            s = st.score(self.heads[hid].prior_at(self.position, 0), DEFAULT_UCB_C, self.total_n)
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

    def update(self, head_id: str, drafted: int, accepted: int) -> Tuple[bool, str]:
        """Fail-closed telemetry update. Returns (accepted_update, reason)."""
        if head_id not in self.stats:
            return False, f"UNKNOWN_HEAD:{head_id}"
        if drafted < 0 or accepted < 0 or accepted > drafted or drafted == 0:
            self.stats[head_id].rejected_updates += 1
            return False, "CORRUPT_TELEMETRY_REFUSED"
        rate = accepted / drafted
        st = self.stats[head_id]
        st.n += 1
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
        ids = [h.head_id for h in heads]
        if len(set(ids)) != len(ids):
            raise ValueError("FAIL_CLOSED: duplicate head_id in registry")
        self.heads = {h.head_id: h for h in heads}
        self.max_draft_len = max_draft_len
        self.bandits = {p: PositionBandit(p, heads, margin) for p in range(max_draft_len)}
        self.refusals: List[str] = []

    def route_round(self) -> Dict[int, str]:
        """Assignment for the next draft round: position -> head_id."""
        return {p: self.bandits[p].route() for p in range(self.max_draft_len)}

    def observe_round(
        self, assignment: Dict[int, str], drafted: Dict[int, int], accepted: Dict[int, int]
    ) -> Dict[int, Tuple[bool, str]]:
        """Feed verified acceptance back. Fail-closed per cell."""
        outcomes: Dict[int, Tuple[bool, str]] = {}
        for p in range(self.max_draft_len):
            hid = assignment.get(p)
            if hid is None:
                outcomes[p] = (False, "NO_ASSIGNMENT")
                self.refusals.append(f"p{p}:NO_ASSIGNMENT")
                continue
            d = drafted.get(p, 0)
            a = accepted.get(p, 0)
            ok, reason = self.bandits[p].update(hid, d, a)
            if not ok:
                self.refusals.append(f"p{p}:{reason}")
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
