# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""specrouter v0.2.0 — routed ADAPTIVE draft planning + attested spec-decode receipts.

The 2026-12-10 frontier combination no leader has (LAP179 harvest + LAP182):
- HCSpec (ACL 2026) routes positions across STATIC tiers, fixed draft length.
- DART (EMNLP 2026) / P-EAGLE (Speculators v0.6.0) parallel-draft ONE family.
- SpecForge v0.3.0 (LMSYS) unifies families; choice static per deployment.
- The receipt ecosystem (IETF RATS AIR v1, Finest-AI/inference-receipts,
  AFiR ML-DSA-65 for SPICE) attests SERVING, never speculative decoding.
Nobody combines even two of: per-position family routing, adaptive draft
length, attested receipts. This module combines all three, on top of this
repo's own distribution-exact machinery (_adaptive.adaptive_draft_length,
expected_accepted) and specrouter v0.1.1 (live per-position bandit).

THE STRUCTURAL INSIGHT (chain liveness, LAP182): under sequential
verification a routed plan is not just per-position head choice — a
strong early prefix head keeps the acceptance chain ALIVE deep into
positions where a cheap late-family head pays off. No single-family
static plan can express this: the heavy family dies late, the light
family never survives the prefix. Routing composes them.

Honesty notes (estate doctrine):
- Planning uses the repo's own exact E[A_k] utility math; acceptance
  telemetry is simulated-or-live EWMA, disclosed per cell in the receipt.
- Planning is epsilon-greedy: a decaying exploration rate re-drafts
  deeper windows so starved cells recover from unlucky early EWMA
  (pure-greedy argmax locks in forever — observed live, fixed here).
  Every exploration round is attested in the decision chain.
  Exploration recovery is CONDITIONAL (LAP183 audit F5): a starved cell
  recovers only when the acceptance chain actually reaches it. Under
  sequential verification deep cells are rarely reached, so they may
  stay prior-bound indefinitely — this is structural, disclosed by
  their per-cell n counts in the receipt; n is the honesty dial.
- The planner also evaluates uniform single-head fallback plans each
  round, so it can never lose (in modeled utility) to the static plan
  of any one family: it subsumes them. The chosen mode is attested.
- "Attested" names the RECEIPT FORMAT (AIR/Finest-AI style content-free
  hash chain), NOT cryptographic attestation (LAP183 audit F10): the
  decision chain is tamper-EVIDENT — any edit to a record breaks every
  later digest — but it carries no signer identity or signature; anyone
  can construct a self-consistent chain for fabricated decisions.
- No speedup claim beyond modeled utility; no GPU kernel claim.
- Receipts are content-free: no prompts, no tokens, no model weights.

LAP183 v0.2.1 (kimi-audit repair; audit NO_GO/12, 9 accepted after
adjudication, F4 and the F9/F11 common-variate sub-claims rejected with
code receipts):
- F2: planner-level a_hat aggregates ONLY cells the router validated
  OK this round; a round with any refused cell contributes nothing
  (v0.2.0 summed raw values, so a partially-corrupt round could slip
  through the aggregate sanity check).
- F3: bounded chain trimming now commits the dropped prefix to
  chain_anchor; verification runs against the anchor, so long-running
  planners stay verifiable (v0.2.0 trimmed silently and broke genesis
  verification past 4096 decisions).
- F7: malformed telemetry (non-int/bool positions, non-numeric or
  negative counts) is a recorded refusal, never a crash and never a
  silent drop (v0.2.0 crashed on strings and silently skipped negatives).

LAP183 v0.2.2 (kimi-v2 re-audit; NO_GO/5, all 5 accepted after
adjudication with one sub-claim rejected):
- N2/N5: cells of a voided round now return ok=False — ok=True is
  reserved for router-validated INGESTION, so a caller summing ok flags
  can no longer mistake voided data for ingested data.
- N3: exploration is now attested IN THE MODE itself ("explore:<base>")
  — v0.2.1 kept the greedy winner's mode label while k came from the
  seeded exploration draw, understating what happened.
- N4: constructor fails closed on NaN/inf/bool cost_verify (NaN < 0 is
  False, so v0.2.1 accepted it and every utility went NaN) and on
  non-int/bool k_min/k_max.
- N5: observe_round validates the plan itself (missing/invalid k or
  assignment) — a malformed plan was a KeyError crash, not a refusal.
- REJECTED sub-claim (N2): "record a void when valid cells exist but
  reached is empty". A position absent from `drafted` was NEVER drafted
  — counting it as a refusal reintroduces the phantom-refusal defect
  LAP182 fix B removed (13,975 manufactured refusals). Absence from
  drafted remains not-observed, not-refused.

LAP183 v0.2.3 (kimi-v3 re-audit; NO_GO/5, all 5 accepted):
- V3-1: every refusal now records its REASON in refusal_reason_counts
  (receipt-visible) — the malformed-plan paths previously bumped a bare
  counter and returned {}, so PLAN_MALFORMED_REFUSED was documented but
  unobservable. The per-position mapping still carries no entry for a
  malformed plan (there are no valid position keys to report).
- V3-2: plan SEMANTIC validation — k must lie in [k_min, k_max] and every
  reached position's assignment must name a REGISTERED head; violations
  are PLAN_MALFORMED_REFUSED, never fed to the router (an unknown head
  was previously misreported as a cell-level telemetry refusal).
- V3-3: refusal accounting is now one stable rule — telemetry_refusals
  counts refused EVENTS (malformed/corrupt cells, malformed plans,
  router-refused cells); voided_rounds counts VOIDED rounds, exactly one
  per round with any refusal, regardless of what the round carried.
  The old code added the void to telemetry_refusals only when the round
  had ingestable cells, making counts non-comparable across rounds.

LAP183 v0.2.4 (kimi-v4b re-audit; NO_GO/4, all 4 accepted):
- V4-1: plan assignment keys are CANONICALIZED — int positions or their
  exact decimal string forms (the attested chain stores string keys, so
  a JSON-round-tripped plan must observe, not refuse). Bools, duplicate
  canonical keys (0 and "0" together), and non-canonical forms are
  PLAN_MALFORMED_REFUSED.
- V4-2: a reached position MISSING from `accepted` is now a refusal —
  v0.2.3 validated it as .get(p, 0) and then crashed with KeyError in
  the a_total aggregation, leaving router state mutated mid-round.
  Per-cell values are resolved ONCE into canonical dicts used for both
  router ingestion and aggregation.
- V4-4: counts are integer token counts — fractional counts are
  MALFORMED (matched in the router's v0.1.5 validator).
"""

from __future__ import annotations

import hashlib
import json
import math
import random as _random
from typing import Callable, Dict, List, Optional, Tuple

from szl_specdecode._adaptive import AdaptiveError
from szl_specdecode.specrouter import (
    DEFAULT_MIN_SAMPLES,
    DraftHead,
    SpecRouter,
    _canonical,
)

PLANNER_VERSION = "szl.specrouter.attested/0.2.4"
GENESIS = "0" * 64
A_HAT_ALPHA = 0.20  # EWMA for the planner-level acceptance estimate
MAX_CHAIN_RECORDS = 4096  # fail-closed bounded memory, not an unbounded ledger
EXPLORATION_FLOOR = 0.02  # epsilon floor: never stop re-checking deep windows


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _decision_digest(parent: str, decision: dict) -> str:
    return _sha256_hex(parent + _canonical(decision))


def verify_decision_chain(records: List[dict], genesis: str = GENESIS) -> Tuple[bool, str]:
    """Fail-closed verifier for planner decision chains (AIR/Finest-AI style).

    Recomputes every digest and parent link; any tamper or malformed record
    fails the whole chain. Returns (ok, reason).
    """
    parent = genesis
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            return False, f"RECORD_{i}_NOT_DICT"
        for key in ("decision", "digest", "parent"):
            if key not in rec:
                return False, f"RECORD_{i}_MISSING_{key}"
        if rec["parent"] != parent:
            return False, f"RECORD_{i}_PARENT_MISMATCH"
        if rec["digest"] != _decision_digest(rec["parent"], rec["decision"]):
            return False, f"RECORD_{i}_DIGEST_MISMATCH"
        parent = rec["digest"]
    return True, "OK"


class RoutedDraftPlanner:
    """Per-round speculative decoding plan: WHICH head drafts WHICH position,
    and HOW MANY positions to draft, both adaptive, with an attested
    content-free receipt chain of every decision.

    Heads propose; the verifier disposes. The planner only chooses the
    (head, position, length) triple, so output distribution is unchanged.
    """

    def __init__(
        self,
        heads: List[DraftHead],
        cost_verify: float = 1.0,
        k_min: int = 1,
        k_max: int = 8,
        margin: float = 0.10,
        seed: int = 0,
    ):
        if not heads:
            raise ValueError("FAIL_CLOSED: planner requires at least one draft head")
        # LAP183 v0.2.2 (kimi-v2 N4): NaN/inf/bool cost_verify passed the
        # old `cost_verify < 0` check (NaN < 0 is False) and silently
        # NaN-poisoned every utility; bool/float k bounds passed the
        # range check and broke later range()/router calls.
        if (
            isinstance(cost_verify, bool)
            or not isinstance(cost_verify, (int, float))
            or not math.isfinite(cost_verify)
            or cost_verify < 0
        ):
            raise AdaptiveError("BAD_COST", "cost_verify must be a finite number >= 0")
        if (
            isinstance(k_min, bool) or not isinstance(k_min, int)
            or isinstance(k_max, bool) or not isinstance(k_max, int)
            or not 1 <= k_min <= k_max
        ):
            raise AdaptiveError("BAD_K_RANGE", "k_min/k_max must be ints with 1 <= k_min <= k_max")
        self.router = SpecRouter(heads, max_draft_len=k_max, margin=margin)
        self.cost_verify = cost_verify
        self.k_min = k_min
        self.k_max = k_max
        self.a_hat: Optional[float] = None  # planner-level EWMA of accepted/drafted
        self.chain: List[dict] = []
        self.chain_head = GENESIS
        self.chain_anchor = GENESIS  # LAP183 F3: checkpoint digest of any trimmed prefix
        self.rounds_planned = 0
        self.rounds_observed = 0
        self.telemetry_refusals = 0
        self.voided_rounds = 0  # LAP183 v0.2.3 (kimi-v3 V3-3): one per refused round
        self.refusal_reason_counts: Dict[str, int] = {}  # V3-1: reason-visible refusals
        self.explored_rounds = 0
        self.mode_counts: Dict[str, int] = {}
        self._rng = _random.Random(seed)  # seeded: exploration is deterministic

    # -- planning ---------------------------------------------------------

    def _position_estimate(self, assignment: Dict[int, str], p: int) -> float:
        """Per-position acceptance estimate: live telemetry if mature, else prior.

        Fail-closed to the prior until the cell has enough samples. Uses the
        router's prior-anchored posterior mean (v0.1.1 fix C) — the raw EWMA
        is a noisy recent-window smoother, not a rate estimator."""
        bandit = self.router.bandits[p]
        hid = assignment.get(p)
        if hid is None:
            hid = bandit._prior_best()
        head = self.router.heads[hid]
        st = bandit.stats[hid]
        return st.estimate(head.prior_at(p, self.k_max))

    def _draft_cost(self, assignment: Dict[int, str], p: int) -> float:
        """Draft cost of the head assigned to position p (prior-best if unassigned)."""
        hid = assignment.get(p)
        head = self.router.heads.get(hid)
        if head is None:
            head = self.router.heads[self.router.bandits[p]._prior_best()]
        return head.cost_per_step

    def _window_utility(
        self, assignment: Dict[int, str], k: int
    ) -> Tuple[float, float]:
        """(a_hat, utility) for drafting the FIRST k positions of assignment.

        utility = E_chain(k) / (sum of the k drafting costs + verify cost),
        where E_chain(k) = sum_p prod_{q<=p} est_q is the EXACT expected
        accepted-prefix length under the per-position estimates. For a
        uniform estimate a this reduces exactly to the repo's own
        E[A_k] = sum_{j=1..k} a^j — that machinery generalized to
        per-position rates. The estimate is never diluted by tail
        positions outside the draft window."""
        est = [self._position_estimate(assignment, p) for p in range(k)]
        a_hat = sum(est) / k
        chain_expectation = 0.0
        reach = 1.0
        for e in est:
            reach *= e
            chain_expectation += reach
        cost = sum(self._draft_cost(assignment, p) for p in range(k))
        return a_hat, chain_expectation / (cost + self.cost_verify)

    def _observed_frontier(self, assignment: Dict[int, str]) -> int:
        """Deepest contiguous position with MATURE telemetry for its
        assigned head (-1 if none). Greedy planning may extend only ONE
        position beyond this frontier: committing draft cost deep into
        never-verified cells on prior optimism alone is the cold-start
        trap (measured live: a 10%-true regime planned k=3 because
        unobserved deep cells kept their 0.80 priors). Exploration
        rounds bypass the cap — the honest, attested way to buy the
        missing data."""
        frontier = -1
        for p in range(self.k_max):
            hid = assignment.get(p)
            if hid is not None and self.router.bandits[p].stats[hid].n >= DEFAULT_MIN_SAMPLES:
                frontier = p
            else:
                break
        return frontier

    def plan_round(self) -> dict:
        """Joint adaptive plan: {'k', 'assignment', 'mode', 'explored',
        'a_hat', 'cost_draft', 'utility'}.

        Candidates each round (greedy, frontier-gated):
        - ROUTED: the bandit assignment, k = argmax window utility;
        - STATIC:<head>: each head uniformly across positions, best k.
        The best candidate wins (ties -> routed), so the planner provably
        subsumes every single-family static plan in modeled utility.
        An epsilon-decay exploration schedule then occasionally re-drafts
        a uniformly random window (bypassing the frontier cap) so starved
        deep cells acquire real telemetry. Every choice, including
        exploration, is attested in the chain.
        """
        assignment = self.router.route_round()
        # LAP183 rail-red fix: the frontier gate constrains how far greedy
        # may EXTEND beyond verified depth, but it must never push the
        # candidate window below the operator-declared k_min — with zero
        # mature telemetry (frontier -1) and k_min=2 the v0.2.1 draft
        # computed cap=1, both candidate loops were empty, and plan_round
        # crashed unpacking None. For k_min=1 the floor is a no-op, so
        # LAP182 of-record bench behavior is unchanged.
        greedy_cap = max(self.k_min, min(self.k_max, self._observed_frontier(assignment) + 2))
        best = None  # (utility, mode, k, a_hat, cost, assignment)
        for k in range(self.k_min, greedy_cap + 1):
            a_hat, utility = self._window_utility(assignment, k)
            if best is None or utility > best[0]:
                cost = sum(self._draft_cost(assignment, p) for p in range(k))
                best = (utility, "routed", k, a_hat, cost, assignment)
        for head in self.router.heads.values():
            uniform = {p: head.head_id for p in range(self.k_max)}
            for k in range(self.k_min, greedy_cap + 1):
                est = [self._position_estimate(uniform, p) for p in range(k)]
                a_hat = sum(est) / k
                cost = head.cost_per_step * k
                chain_expectation = 0.0
                reach = 1.0
                for e in est:
                    reach *= e
                    chain_expectation += reach
                utility = chain_expectation / (cost + self.cost_verify)
                if utility > best[0]:
                    best = (utility, f"static:{head.head_id}", k, a_hat, cost, uniform)
        utility, mode, k, a_hat, cost, chosen = best  # unreachable None: see greedy_cap floor

        # epsilon-decay exploration (deterministic, seeded, attested).
        # LAP183 v0.2.2 (kimi-v2 N3): the mode itself attests the
        # exploration path ("explore:<base>") — keeping the greedy
        # winner's label while k came from the seeded draw understated
        # what actually happened.
        explored = False
        eps = max(EXPLORATION_FLOOR, 1.0 / math.sqrt(self.rounds_planned + 1))
        if self.k_max > self.k_min and self._rng.random() < eps:
            k = self._rng.randint(self.k_min, self.k_max)
            explored = True
            mode = "explore:" + mode
            a_hat, utility = self._window_utility(chosen, k)
            cost = sum(self._draft_cost(chosen, p) for p in range(k))

        decision = {
            "spec": PLANNER_VERSION,
            "round": self.rounds_planned,
            "mode": mode,
            "explored": explored,
            "k": k,
            "assignment": {str(p): chosen[p] for p in range(k)},
            "a_hat": round(a_hat, 6),
            "cost_draft": round(cost, 6),
            "utility": round(utility, 8),
        }
        digest = _decision_digest(self.chain_head, decision)
        self.chain.append({"parent": self.chain_head, "digest": digest, "decision": decision})
        self.chain_head = digest
        self.rounds_planned += 1
        self.explored_rounds += 1 if explored else 0
        self.mode_counts[mode] = self.mode_counts.get(mode, 0) + 1
        if len(self.chain) > MAX_CHAIN_RECORDS:
            # LAP183 F3: bounded memory WITHOUT losing verifiability —
            # the trimmed prefix's head digest is committed to
            # chain_anchor; verification runs against the anchor.
            dropped = self.chain[: len(self.chain) - MAX_CHAIN_RECORDS]
            self.chain_anchor = dropped[-1]["digest"]
            self.chain = self.chain[-MAX_CHAIN_RECORDS:]
        return {
            "k": k,
            "assignment": dict(chosen),
            "mode": mode,
            "explored": explored,
            "a_hat": a_hat,
            "cost_draft": cost,
            "utility": utility,
        }

    # -- observation ------------------------------------------------------

    def observe_round(
        self, plan: dict, drafted: Dict[int, int], accepted: Dict[int, int]
    ) -> Dict[int, Tuple[bool, str]]:
        """Feed verified acceptance for the positions actually REACHED by the
        verification chain (the caller-declared `drafted` keys within the
        planned window). Fail-closed. Positions planned but never reached
        carry no verification outcome — they are not fed and not refused.

        LAP183 (audit F2/F7 + kimi-v2 N2/N5 + kimi-v3 V3-1/2/3): the
        ENTIRE round is fail-closed — a round with ANY refused cell
        contributes nothing anywhere: the router is not called (v0.2.0
        ingested the clean cells of a partially-corrupt round) and
        planner-level a_hat is untouched. Malformed inputs (bool or
        non-int positions, non-numeric, non-finite, or negative counts)
        and value-level corruption (accepted > drafted) are recorded
        refusals — never a crash, never a silent drop (v0.2.0 raised
        TypeError on strings and silently skipped negative drafted
        values via its max(0, ...) clamp). Malformed POSITIONS are
        counted but not reportable in the returned mapping (a bool is
        not a valid key). ok=True is reserved for router-validated
        INGESTION; valid cells of a voided round return ok=False with
        reason VALID_BUT_ROUND_VOIDED (kimi-v2 N2).

        v0.2.3 accounting (kimi-v3 V3-3, ONE stable rule):
        - telemetry_refusals counts refused EVENTS (each malformed or
          corrupt cell, each malformed plan, each router-refused cell);
        - voided_rounds counts VOIDED rounds — exactly one increment per
          round in which ANY refusal occurred, regardless of what the
          round carried, so counts are comparable across rounds;
        - refusal_reason_counts records the reason of every refused
          event (V3-1) — including PLAN_MALFORMED_REFUSED for a
          malformed plan, whose per-position mapping is empty because a
          malformed plan has no valid position keys to report.
        Plan SEMANTIC validation (V3-2): k must lie in [k_min, k_max]
        and every reached position's assignment must name a REGISTERED
        head; violations are PLAN_MALFORMED_REFUSED and never reach the
        router (an unknown head was previously misreported as a
        cell-level telemetry refusal).

        v0.2.4 (kimi-v4b): plan assignment keys are canonicalized — int
        positions or their exact decimal string forms (the attested chain
        stores str keys, so a JSON-round-tripped plan must observe, not
        refuse). A reached position MISSING from `accepted` is a refusal
        (v0.2.3 crashed with KeyError after mutating router state).
        Counts are integer token counts (V4-4)."""
        def _refuse(reason: str) -> None:
            self.telemetry_refusals += 1
            self.refusal_reason_counts[reason] = self.refusal_reason_counts.get(reason, 0) + 1

        try:
            k = plan["k"]
            plan_assignment = plan["assignment"]
        except (KeyError, TypeError):
            _refuse("PLAN_MALFORMED_REFUSED")
            self.voided_rounds += 1
            self.rounds_observed += 1
            return {}
        if (
            isinstance(k, bool) or not isinstance(k, int)
            or not self.k_min <= k <= self.k_max
            or not isinstance(plan_assignment, dict)
        ):
            _refuse("PLAN_MALFORMED_REFUSED")
            self.voided_rounds += 1
            self.rounds_observed += 1
            return {}
        # V4-1: canonicalize assignment keys (int or exact decimal string)
        canon: Dict[int, str] = {}
        plan_canonical = True
        for key, hid in plan_assignment.items():
            if isinstance(key, bool):
                pos = None
            elif isinstance(key, int):
                pos = key
            elif isinstance(key, str) and key.isdigit() and str(int(key)) == key:
                pos = int(key)
            else:
                pos = None
            if pos is None or pos in canon:
                plan_canonical = False
                break
            canon[pos] = hid  # type: ignore[assignment]
        if not plan_canonical:
            _refuse("PLAN_MALFORMED_REFUSED")
            self.voided_rounds += 1
            self.rounds_observed += 1
            return {}
        out: Dict[int, Tuple[bool, str]] = {}
        reached: List[int] = []
        cell_d: Dict[int, int] = {}
        cell_a: Dict[int, int] = {}
        refused = False
        for p in drafted:
            if isinstance(p, bool) or not isinstance(p, int):
                _refuse("MALFORMED_POSITION_REFUSED")
                refused = True
                continue
            if not 0 <= p < k:
                continue  # outside this plan's window: not observed, not a refusal
            d = drafted[p]
            if isinstance(d, bool) or not isinstance(d, int) or d < 0:
                _refuse("MALFORMED_DRAFTED_REFUSED")
                refused = True
                out[p] = (False, "MALFORMED_DRAFTED_REFUSED")
                continue
            if d == 0:
                continue  # chain never reached p: not observed, not a refusal
            if p not in accepted:  # V4-2: missing outcome is a refusal, not a silent 0
                _refuse("MALFORMED_ACCEPTED_REFUSED")
                refused = True
                out[p] = (False, "MALFORMED_ACCEPTED_REFUSED")
                continue
            a = accepted[p]
            if isinstance(a, bool) or not isinstance(a, int) or a < 0:
                _refuse("MALFORMED_ACCEPTED_REFUSED")
                refused = True
                out[p] = (False, "MALFORMED_ACCEPTED_REFUSED")
                continue
            if a > d:
                _refuse("CORRUPT_TELEMETRY_REFUSED")
                refused = True
                out[p] = (False, "CORRUPT_TELEMETRY_REFUSED")
                continue
            reached.append(p)
            cell_d[p] = d
            cell_a[p] = a
        if refused:
            # F2/F7: any refusal voids the whole round — nothing reaches
            # the router or a_hat.
            for p in reached:
                out[p] = (False, "VALID_BUT_ROUND_VOIDED")
            self.voided_rounds += 1
            self.rounds_observed += 1
            return out
        # V3-2: plan semantic validation before anything reaches the router
        if any(p not in canon for p in reached) or any(
            not isinstance(canon[p], str) or canon[p] not in self.router.heads
            for p in reached
        ):
            _refuse("PLAN_MALFORMED_REFUSED")
            self.voided_rounds += 1
            self.rounds_observed += 1
            return {p: (False, "PLAN_MALFORMED_REFUSED") for p in reached}
        assignment = {p: canon[p] for p in reached}
        outcomes = self.router.observe_round(assignment, cell_d, cell_a)
        out.update(outcomes)
        # F2: aggregate only router-validated cells; a refused cell voids
        # the whole round's planner-level update (fail-closed).
        all_ok = all(ok for ok, _ in outcomes.values())
        d_total = sum(cell_d[p] for p in reached)
        a_total = sum(cell_a[p] for p in reached)
        if reached and all_ok and a_total <= d_total:
            rate = a_total / d_total
            self.a_hat = rate if self.a_hat is None else (1 - A_HAT_ALPHA) * self.a_hat + A_HAT_ALPHA * rate
        router_refused = False
        for p, (ok, reason) in outcomes.items():
            if not ok:
                _refuse(f"ROUTER:{reason}")
                router_refused = True
        if router_refused:
            self.voided_rounds += 1  # one void per refused round, not per cell
        self.rounds_observed += 1
        return out

    # -- attested receipt --------------------------------------------------

    def receipt(self) -> dict:
        """Content-free attested spec-decode receipt (no prompts, no tokens).

        chain_anchor is the checkpoint digest any trimmed prefix commits
        to (LAP183 F3); the retained window verifies against it, so the
        receipt stays verifiable past MAX_CHAIN_RECORDS decisions."""
        ok, reason = verify_decision_chain(self.chain, self.chain_anchor)
        body = {
            "spec": PLANNER_VERSION,
            "rounds_planned": self.rounds_planned,
            "rounds_observed": self.rounds_observed,
            "explored_rounds": self.explored_rounds,
            "mode_counts": dict(self.mode_counts),
            "a_hat": round(self.a_hat, 6) if self.a_hat is not None else None,
            "chain_head": self.chain_head,
            "chain_anchor": self.chain_anchor,
            "chain_truncated": self.chain_anchor != GENESIS,
            "chain_len": len(self.chain),
            "chain_verified": ok,
            "chain_verify_reason": reason,
            "telemetry_refusals": self.telemetry_refusals,
            "voided_rounds": self.voided_rounds,
            "refusal_reason_counts": dict(self.refusal_reason_counts),
            "router_receipt": self.router.receipt(),
        }
        body["content_sha256"] = _sha256_hex(_canonical(body))
        return body

    def decision_chain(self) -> dict:
        """Chain export for external verification (content-free): the
        retained records plus the anchor digest they verify against
        (GENESIS when nothing was trimmed)."""
        return json.loads(json.dumps({"anchor": self.chain_anchor, "records": self.chain}))


def simulate_planned(
    planner: RoutedDraftPlanner,
    accept_fn: Callable[[int, str, int], int],
    rounds: int,
) -> Dict[str, float]:
    """Offline simulation with PARALLEL-DRAFT / SEQUENTIAL-VERIFY semantics
    (the regime the repo's E[A_k] math models): all k planned positions are
    drafted and PAID in parallel; the verifier walks them in order and
    accepts the longest accepted prefix — position p counts only if every
    earlier position accepted. Telemetry is fed back only for positions the
    chain actually reached, so deep cells learn CONDITIONAL acceptance.

    Returns accepted tokens, drafted tokens, and true draft cost
    (per-position head costs + one verify per round).
    """
    total_accepted = 0
    total_drafted = 0
    total_cost = 0.0
    for r in range(rounds):
        plan = planner.plan_round()
        k = plan["k"]
        heads = planner.router.heads
        drafted: Dict[int, int] = {}
        accepted: Dict[int, int] = {}
        chain_alive = True
        for p in range(k):
            total_drafted += 1
            total_cost += heads[plan["assignment"][p]].cost_per_step
            if not chain_alive:
                continue  # paid (parallel draft) but never verified
            a = accept_fn(p, plan["assignment"][p], r)
            a = max(0, min(1, a))
            drafted[p] = 1
            accepted[p] = a
            total_accepted += a
            chain_alive = a == 1
        total_cost += planner.cost_verify
        planner.observe_round(plan, drafted, accepted)
    return {
        "accept_rate": total_accepted / max(1, total_drafted),
        "accepted_tokens": total_accepted,
        "drafted_tokens": total_drafted,
        "draft_cost": total_cost,
        "utility": total_accepted / max(1e-9, total_cost),
    }
