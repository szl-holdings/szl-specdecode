# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""LAP200 ReachGate-v2: detector-gated reach extension over v0.2.4.

LAP199 lesson (pre-registered falsifier, receipts in wave-logs
mesh/2026-12-11/ouroboros/lap199-rccp-falsifier/): RCCP bought deep reach
in EVERY regime and died pooled -18.59% median paired utility loss vs
v0.2.4 (69.01% heavy_early / 0.93% reversed / 33.81% abrupt / 18.41%
negative_control). Reach only pays where mature telemetry says deep cells
accept; everywhere else buying reach is pure cost.

ReachGate-v2 is the minimal honest successor:

- DELEGATION IS THE DEFAULT. Every round the wrapper returns the wrapped
  v0.2.4 RoutedDraftPlanner plan UNCHANGED unless the gate fires.
- THE GATE fires only when ALL THREE hold for every NEW extension cell:
  (1) MATURITY  - the (position, head) cell has >= MATURE_N verified
      accept/reject outcomes in the wrapper's Jeffreys ledger;
  (2) MOMENTUM  - BOTH the Jeffreys lifetime posterior mean and the rate
      over the last RECENT_WINDOW outcomes are >= FIRE_RATE (deep cells
      must look persistently accepting, including recently: guards
      against stale posteriors after an abrupt regime swap);
  (3) ECONOMICS - the modeled window utility of the EXTENDED window,
      computed with one consistent estimator (posterior mean for mature
      cells, head position prior otherwise), exceeds the wrapped plan's
      modeled window utility by at least MARGIN_PCT.
- Extension positions are assigned the best MATURE head at that position
  (max posterior mean among gate-passing candidates); if the wrapped
  assignment's own head also passes it competes on the same rule.
- Fail-closed everywhere: immature telemetry -> no extension; any error
  inside the gate -> return the wrapped plan unchanged and count a
  refusal; malformed observations are counted, never raise.
- Never shrinks k, never rewrites positions the wrapped planner planned,
  never exceeds the wrapped planner's k_max, extends at most
  GATE_MAX_EXT positions in one round.
- PROPOSE-ONLY: the wrapper only changes how many positions are drafted
  and which head drafts each NEW position; the verifier still
  accepts/rejects every token, so the output distribution is unchanged.
  All utilities are MODELED utility only; no speedup claim is made or
  implied; no GPU kernel claim.
- observe_round: the wrapped planner is fed its OWN original plan and
  only the cells it planned, so its attestation chain stays internally
  consistent; the wrapper's ledger records every reached cell, including
  extension cells the wrapped planner never planned.
"""

import math
import random
from collections import deque
from typing import Dict, Optional, Tuple


REACHGATE_VERSION = "0.1.0"


class GateError(Exception):
    """Fail-closed gate refusal (reason code in .code)."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
    )


def _jeffreys_mean(a: int, b: int) -> float:
    return (a + 0.5) / (a + b + 1.0)


class _Cell:
    """Jeffreys lifetime counts + bounded recent-outcome window for one
    (position, head) cell. Fail-closed defaults (zeros) until observed."""

    __slots__ = ("accepts", "rejects", "recent")

    def __init__(self, recent_window: int):
        self.accepts = 0
        self.rejects = 0
        self.recent = deque(maxlen=recent_window)

    def record(self, accepted: int) -> None:
        if accepted:
            self.accepts += 1
        else:
            self.rejects += 1
        self.recent.append(1 if accepted else 0)

    def n_obs(self) -> int:
        return self.accepts + self.rejects

    def lifetime_mean(self) -> float:
        return _jeffreys_mean(self.accepts, self.rejects)

    def recent_rate(self) -> Optional[float]:
        if not self.recent:
            return None
        return sum(self.recent) / len(self.recent)


class ReachGatePlanner:
    """Detector-gated reach extension over a v0.2.4 RoutedDraftPlanner."""

    def __init__(
        self,
        planner,
        seed=None,
        mature_n: int = 8,
        fire_rate: float = 0.5,
        margin_pct: float = 0.05,
        gate_max_ext: int = 4,
        recent_window: int = 48,
        recent_min: int = 16,
    ):
        router = getattr(planner, "router", None)
        if router is None or not getattr(router, "heads", None):
            raise GateError("BAD_PLANNER", "wrapped planner must expose router.heads")
        if not _is_int(mature_n) or mature_n < 1:
            raise GateError("BAD_MATURE_N", "mature_n must be an int >= 1")
        if not _is_num(fire_rate) or not 0.0 < float(fire_rate) < 1.0:
            raise GateError("BAD_FIRE_RATE", "fire_rate must be in (0, 1)")
        if not _is_num(margin_pct) or float(margin_pct) < 0:
            raise GateError("BAD_MARGIN", "margin_pct must be a finite number >= 0")
        if not _is_int(gate_max_ext) or gate_max_ext < 1:
            raise GateError("BAD_GATE_MAX_EXT", "gate_max_ext must be an int >= 1")
        if not _is_int(recent_window) or recent_window < 1:
            raise GateError("BAD_RECENT_WINDOW", "recent_window must be an int >= 1")
        if not _is_int(recent_min) or recent_min < 1 or recent_min > recent_window:
            raise GateError("BAD_RECENT_MIN", "recent_min must be 1 <= r <= recent_window")
        self.planner = planner
        self.router = router
        self.heads = {h.head_id: h for h in router.heads.values()}
        self.cost_verify = float(planner.cost_verify)
        self.k_min = planner.k_min
        self.k_max = planner.k_max
        self.mature_n = mature_n
        self.fire_rate = float(fire_rate)
        self.margin_pct = float(margin_pct)
        self.gate_max_ext = gate_max_ext
        self.recent_window = recent_window
        self.recent_min = recent_min
        self._rng = random.Random(seed if seed is not None else 0)
        self._cells: Dict[Tuple[int, str], _Cell] = {}
        self._orig_plan: Optional[dict] = None
        # accounting
        self.rounds_planned = 0
        self.rounds_observed = 0
        self.gate_evaluated = 0
        self.gate_fired = 0
        self.gate_refusals = 0
        self.ledger_refusals = 0
        self.ledger_refusal_reasons: Dict[str, int] = {}
        self.extension_positions_granted = 0

    # ---- ledger ------------------------------------------------------

    def _refuse(self, reason: str) -> None:
        self.ledger_refusals += 1
        self.ledger_refusal_reasons[reason] = (
            self.ledger_refusal_reasons.get(reason, 0) + 1
        )

    def _cell(self, position: int, head_id: str) -> _Cell:
        key = (position, head_id)
        cell = self._cells.get(key)
        if cell is None:
            cell = _Cell(self.recent_window)
            self._cells[key] = cell
        return cell

    def _mature(self, position: int, head_id: str) -> bool:
        cell = self._cells.get((position, head_id))
        return cell is not None and cell.n_obs() >= self.mature_n

    def _est(self, position: int, head_id: str) -> float:
        """One consistent estimator: posterior mean if mature, else the
        head's position prior. Fail-closed to the prior while immature."""
        if self._mature(position, head_id):
            return self._cells[(position, head_id)].lifetime_mean()
        return float(self.heads[head_id].position_prior[position])

    def _head_for(self, assignment, p: int) -> str:
        hid = assignment.get(p) if isinstance(assignment, dict) else None
        if hid is None or hid not in self.heads:
            best = max(
                self.heads.values(),
                key=lambda h: (float(h.position_prior[p]), h.head_id),
            )
            hid = best.head_id
        return hid

    # ---- modeled economics --------------------------------------------

    def _window_utility(self, assignment, k: int) -> float:
        """E[accepted over chain prefix] / (draft cost + verify cost)."""
        chain_expectation = 0.0
        reach = 1.0
        cost = self.cost_verify
        for p in range(k):
            hid = self._head_for(assignment, p)
            est = min(1.0, max(0.0, self._est(p, hid)))
            reach *= est
            chain_expectation += reach
            cost += float(self.heads[hid].cost_per_step)
        return chain_expectation / cost if cost > 1e-12 else 0.0

    # ---- the gate ------------------------------------------------------

    def _gate_candidate_heads(self, p: int):
        """Heads at position p passing MATURITY + MOMENTUM (lifetime AND
        recent). Empty list -> position cannot host an extension cell."""
        out = []
        for hid in sorted(self.heads):
            if not self._mature(p, hid):
                continue
            cell = self._cells[(p, hid)]
            rate = cell.recent_rate()
            if rate is None or len(cell.recent) < self.recent_min:
                continue
            if cell.lifetime_mean() >= self.fire_rate and rate >= self.fire_rate:
                out.append(hid)
        return out

    def _gate_extension(self, assignment, k0: int):
        """Return list of head ids for NEW positions, or None (no fire).

        Walks extension positions in order; the first position with no
        gate-passing head stops the walk (windows are chain prefixes).
        Among passing heads picks max lifetime posterior mean (deterministic).
        Then ECONOMICS: best extended window utility must beat the wrapped
        plan's window utility by at least margin_pct.
        """
        room = min(self.gate_max_ext, self.k_max - k0)
        if room <= 0:
            return None
        self.gate_evaluated += 1
        base_assignment = dict(assignment)
        util0 = self._window_utility(base_assignment, k0)
        best_util = util0
        best_ext = None
        trial = dict(base_assignment)
        for ext in range(1, room + 1):
            p = k0 + ext - 1
            cands = self._gate_candidate_heads(p)
            if not cands:
                break
            best_hid = max(
                cands,
                key=lambda h: (self._cells[(p, h)].lifetime_mean(), h),
            )
            trial[p] = best_hid
            util = self._window_utility(trial, k0 + ext)
            if util > best_util:
                best_util = util
                best_ext = [trial[q] for q in range(k0, k0 + ext)]
        if best_ext is None:
            return None
        if best_util < util0 * (1.0 + self.margin_pct):
            return None
        return best_ext

    # ---- planner surface ------------------------------------------------

    def plan_round(self) -> dict:
        """v0.2.4 plan, extended ONLY when the gate fires. Never raises."""
        orig = self.planner.plan_round()
        self.rounds_planned += 1
        try:
            self._orig_plan = orig
            k0 = orig["k"]
            if not _is_int(k0) or not self.k_min <= k0 <= self.k_max:
                return orig
            ext = self._gate_extension(orig["assignment"], k0)
            if not ext:
                return orig
            k = k0 + len(ext)
            new_assignment = dict(orig["assignment"])
            for i, hid in enumerate(ext):
                new_assignment[k0 + i] = hid
            plan = dict(orig)
            plan["k"] = k
            plan["assignment"] = new_assignment
            plan["mode"] = str(orig.get("mode", "")) + "+reachgate"
            plan["utility"] = self._window_utility(new_assignment, k)
            self.gate_fired += 1
            self.extension_positions_granted += len(ext)
            return plan
        except Exception:  # noqa: BLE001 - fail-closed to delegation
            self.gate_refusals += 1
            return orig

    def observe_round(self, plan: dict, drafted, accepted) -> None:
        """Feed the wrapped planner its OWN plan; ledger every reached cell.

        Fail-closed: malformed cells are counted as refusals, never raise,
        never mutate the ledger. The wrapped planner only ever sees cells
        from its own original window, so its attestation chain stays
        internally consistent even when the gate extended the window.
        """
        self.rounds_observed += 1
        orig = self._orig_plan
        try:
            if isinstance(orig, dict):
                k0 = orig.get("k")
                if _is_int(k0):
                    sub_drafted = {}
                    sub_accepted = {}
                    if isinstance(drafted, dict):
                        for p, d in drafted.items():
                            if _is_int(p) and 0 <= p < k0:
                                sub_drafted[p] = d
                    if isinstance(accepted, dict):
                        for p, a in accepted.items():
                            if _is_int(p) and 0 <= p < k0:
                                sub_accepted[p] = a
                    self.planner.observe_round(
                        orig, sub_drafted, sub_accepted
                    )
        except Exception:  # noqa: BLE001 - wrapped planner must not crash us
            self.gate_refusals += 1
        try:
            if not isinstance(plan, dict):
                self._refuse("BAD_PLAN")
                return
            k = plan.get("k")
            if not _is_int(k):
                self._refuse("BAD_K")
                return
            assignment = plan.get("assignment")
            if not isinstance(assignment, dict):
                self._refuse("BAD_ASSIGNMENT")
                return
            if not isinstance(drafted, dict) or not isinstance(accepted, dict):
                self._refuse("BAD_OBSERVATION")
                return
            for p, d in drafted.items():
                if not _is_int(p) or p < 0 or p >= k:
                    self._refuse("BAD_POSITION")
                    continue
                if not _is_int(d) or d < 0:
                    self._refuse("BAD_DRAFTED")
                    continue
                if d == 0:
                    continue
                a = accepted.get(p, 0)
                if not _is_int(a) or a < 0 or a > d:
                    self._refuse("BAD_ACCEPTED")
                    continue
                hid = self._head_for(assignment, p)
                self._cell(p, hid).record(1 if a >= 1 else 0)
        except Exception:  # noqa: BLE001
            self.gate_refusals += 1
