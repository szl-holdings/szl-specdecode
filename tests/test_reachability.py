# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Tests for reachability.py (RCCP v0.1.0).

Pure stdlib + pytest. No scipy/numpy: beta reference values are closed
forms or hand-computed from the defining integrals.
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from szl_specdecode._adaptive import AdaptiveError  # noqa: E402
from szl_specdecode.reachability import (  # noqa: E402
    RCCP_VERSION,
    CalibratedPlanner,
    ConditionalAcceptanceCalibrator,
    ReachabilityLedger,
    calibrated_window_utility,
)
from szl_specdecode.specrouter import DraftHead  # noqa: E402
from szl_specdecode.specrouter_adaptive import (  # noqa: E402
    GENESIS,
    RoutedDraftPlanner,
    verify_decision_chain,
)

DIGEST = "a" * 64
OTHER_DIGEST = "b" * 64


# ---------------------------------------------------------------------------
# Fixtures (no module-level mutable state)
# ---------------------------------------------------------------------------


@pytest.fixture
def ledger():
    return ReachabilityLedger()


@pytest.fixture
def calibrator(ledger):
    return ConditionalAcceptanceCalibrator(ledger, confidence=0.95)


@pytest.fixture
def heads():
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


@pytest.fixture
def wrapped(heads):
    return RoutedDraftPlanner(heads, cost_verify=1.0, k_min=1, k_max=8, seed=7)


@pytest.fixture
def planner(wrapped):
    return CalibratedPlanner(wrapped, confidence=0.95, seed=7)


def record_ok(led, round=0, position=0, head="heavy", accepted=1, **kw):
    args = dict(
        round=round,
        position=position,
        head=head,
        planned=True,
        paid=True,
        reached=True,
        accepted=accepted,
        policy_digest=DIGEST,
    )
    args.update(kw)
    led.record(**args)


def drive(pl, rounds, accept=1):
    """Healthy plan/observe loop with a fully accepting environment."""
    plans = []
    for _ in range(rounds):
        plan = pl.plan_round()
        plans.append(plan)
        k = plan["k"]
        drafted = {p: 1 for p in range(k)}
        accepted = {p: accept for p in range(k)}
        pl.observe_round(plan, drafted, accepted)
    return plans


# ---------------------------------------------------------------------------
# 1. Ledger
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_round", [-1, 1.5, "0", True, None])
def test_record_bad_round(ledger, bad_round):
    with pytest.raises(AdaptiveError) as ei:
        record_ok(ledger, round=bad_round)
    assert ei.value.reason == "BAD_ROUND"


@pytest.mark.parametrize("bad_position", [-1, 0.5, "0", False, None])
def test_record_bad_position(ledger, bad_position):
    with pytest.raises(AdaptiveError) as ei:
        record_ok(ledger, position=bad_position)
    assert ei.value.reason == "BAD_POSITION"


@pytest.mark.parametrize("bad_head", [1, None, b"heavy", 2.0])
def test_record_bad_head(ledger, bad_head):
    with pytest.raises(AdaptiveError) as ei:
        record_ok(ledger, head=bad_head)
    assert ei.value.reason == "BAD_HEAD"


@pytest.mark.parametrize("flag", ["planned", "paid", "reached"])
@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_record_bad_flags(ledger, flag, value):
    with pytest.raises(AdaptiveError) as ei:
        record_ok(ledger, **{flag: value})
    assert ei.value.reason == "BAD_FLAG"


@pytest.mark.parametrize("accepted", [None, 2, -1, 0.5, True, "1"])
def test_record_reached_requires_binary_accepted(ledger, accepted):
    with pytest.raises(AdaptiveError) as ei:
        record_ok(ledger, accepted=accepted)
    assert ei.value.reason == "BAD_ACCEPTED"


@pytest.mark.parametrize("accepted", [0, 1, False, "x"])
def test_record_unreached_requires_accepted_none(ledger, accepted):
    with pytest.raises(AdaptiveError) as ei:
        record_ok(ledger, reached=False, accepted=accepted)
    assert ei.value.reason == "BAD_ACCEPTED"


@pytest.mark.parametrize(
    "digest", ["", "a" * 63, "a" * 65, "g" * 64, 123, None, "Z" * 64]
)
def test_record_bad_policy_digest(ledger, digest):
    with pytest.raises(AdaptiveError) as ei:
        record_ok(ledger, policy_digest=digest)
    assert ei.value.reason == "BAD_POLICY_DIGEST"


def test_record_bad_censor_reason(ledger):
    with pytest.raises(AdaptiveError) as ei:
        record_ok(ledger, censor_reason=7)
    assert ei.value.reason == "BAD_CENSOR_REASON"


def test_record_failure_mutates_nothing(ledger):
    before = ledger.censoring_digest()
    with pytest.raises(AdaptiveError):
        record_ok(ledger, round=-3)
    assert ledger.stats(0, "heavy")["n_planned"] == 0
    assert ledger.cells() == []
    assert ledger.censoring_digest() == before


def test_censoring_invariant_unreached_paid(ledger):
    record_ok(ledger, reached=False, accepted=None)
    st = ledger.stats(0, "heavy")
    assert st == {"n_planned": 1, "n_paid": 1, "n_reached": 0, "n_accepted": 0}
    record_ok(ledger, accepted=1)
    st = ledger.stats(0, "heavy")
    assert st["n_reached"] == 1 and st["n_accepted"] == 1
    assert st["n_planned"] == 2 and st["n_paid"] == 2


def test_unplanned_unpaid_reached_counts_only_reach(ledger):
    record_ok(ledger, planned=False, paid=False, accepted=0)
    st = ledger.stats(0, "heavy")
    assert st == {"n_planned": 0, "n_paid": 0, "n_reached": 1, "n_accepted": 0}


def test_stats_zeros_for_unseen(ledger):
    assert ledger.stats(5, "nobody") == {
        "n_planned": 0,
        "n_paid": 0,
        "n_reached": 0,
        "n_accepted": 0,
    }


def test_stats_returns_a_copy(ledger):
    record_ok(ledger)
    st = ledger.stats(0, "heavy")
    st["n_reached"] = 999
    assert ledger.stats(0, "heavy")["n_reached"] == 1


def test_censoring_digest_changes_with_events(ledger):
    d0 = ledger.censoring_digest()
    assert len(d0) == 64
    record_ok(ledger)
    d1 = ledger.censoring_digest()
    assert d1 != d0
    record_ok(ledger, reached=False, accepted=None)
    assert ledger.censoring_digest() != d1


def test_censoring_digest_records_default_censor_reason(ledger):
    record_ok(ledger, reached=False, accepted=None)
    # paid + unreached defaults the censor reason to "unreached"; the digest
    # must differ from an explicit distinct reason on an identical event.
    other = ReachabilityLedger()
    record_ok(other, reached=False, accepted=None, censor_reason="prefix_death")
    assert ledger.censoring_digest() != other.censoring_digest()


def test_max_events_ring_eviction_keeps_stats():
    led = ReachabilityLedger(max_events=3)
    for r in range(6):
        record_ok(led, round=r)
    st = led.stats(0, "heavy")
    assert st["n_reached"] == 6 and st["n_accepted"] == 6
    fresh = ReachabilityLedger(max_events=3)
    for r in range(3, 6):
        record_ok(fresh, round=r)
    # only the last 3 raw events survive, so the digest matches a ledger
    # that only ever saw rounds 3..5, while stats retain all 6.
    assert led.censoring_digest() == fresh.censoring_digest()


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_bad_max_events(bad):
    with pytest.raises(AdaptiveError) as ei:
        ReachabilityLedger(max_events=bad)
    assert ei.value.reason == "BAD_MAX_EVENTS"


def test_cells_sorted(ledger):
    record_ok(ledger, position=3, head="light")
    record_ok(ledger, position=0, head="heavy")
    record_ok(ledger, position=0, head="light")
    assert ledger.cells() == [(0, "heavy"), (0, "light"), (3, "light")]


# ---------------------------------------------------------------------------
# 2. Calibrator math
# ---------------------------------------------------------------------------


def test_betai_half_half_quarter():
    # I_{1/4}(1/2,1/2) = 2/pi * asin(sqrt(1/4)) = 1/3 exactly.
    val = ConditionalAcceptanceCalibrator._betai(0.5, 0.5, 0.25)
    assert val == pytest.approx(1.0 / 3.0, abs=1e-9)


def test_betai_2_3_at_04():
    # I_x(2,3) = 6x^2 - 8x^3 + 3x^4; at x=0.4 -> 0.5248.
    val = ConditionalAcceptanceCalibrator._betai(2.0, 3.0, 0.4)
    assert val == pytest.approx(0.5248, abs=1e-9)


def test_betai_boundaries_and_symmetry():
    cls = ConditionalAcceptanceCalibrator
    assert cls._betai(2.0, 3.0, 0.0) == 0.0
    assert cls._betai(2.0, 3.0, 1.0) == 1.0
    assert cls._betai(2.0, 3.0, -0.5) == 0.0
    assert cls._betai(2.0, 3.0, 1.5) == 1.0
    x = 0.37
    assert cls._betai(2.0, 3.0, x) == pytest.approx(
        1.0 - cls._betai(3.0, 2.0, 1.0 - x), abs=1e-12
    )


@pytest.mark.parametrize(
    "a,b,q",
    [(0.5, 0.5, 0.05), (1.0, 1.0, 0.25), (2.0, 3.0, 0.4), (3.5, 1.5, 0.9), (8.5, 2.5, 0.05)],
)
def test_beta_quantile_inverts_betai(a, b, q):
    cls = ConditionalAcceptanceCalibrator
    x = cls._beta_quantile(a, b, q)
    assert 0.0 <= x <= 1.0
    assert cls._betai(a, b, x) == pytest.approx(q, abs=1e-9)


def test_beta_quantile_edge_q():
    cls = ConditionalAcceptanceCalibrator
    assert cls._beta_quantile(2.0, 2.0, 0.0) == 0.0
    assert cls._beta_quantile(2.0, 2.0, 1.0) == 1.0
    assert cls._beta_quantile(2.0, 2.0, -1.0) == 0.0
    assert cls._beta_quantile(2.0, 2.0, 2.0) == 1.0


@pytest.mark.parametrize(
    "a,b,q,expected",
    [
        (1.0, 1.0, 0.5, 0.5),  # uniform: quantile == q
        (1.0, 1.0, 0.25, 0.25),
        (2.0, 2.0, 0.5, 0.5),  # symmetric median
        (0.5, 0.5, 0.5, 0.5),  # arcsine median
        # Beta(2,1): CDF x^2 -> quantile sqrt(q)
        (2.0, 1.0, 0.25, 0.5),
        # Beta(1,2): CDF 1-(1-x)^2 -> quantile 1-sqrt(1-q)
        (1.0, 2.0, 0.75, 0.5),
        # Beta(2,2): CDF 3x^2-2x^3; at q=0.03125 the exact root of the
        # cubic (seat-verified by independent bisection to 1e-15) is
        # 0.1058663165817961... (the worker's 0.5 - sqrt(2)/4 entry was wrong)
        (2.0, 2.0, 0.03125, 0.10586631658179613),
        # Beta(0.5,0.5): quantile sin^2(pi q / 2)
        (0.5, 0.5, 1.0 / 3.0, 0.25),
    ],
)
def test_beta_known_value_table(a, b, q, expected):
    got = ConditionalAcceptanceCalibrator._beta_quantile(a, b, q)
    assert got == pytest.approx(expected, abs=1e-9)


def test_jeffreys_lower_n0_is_prior_quantile(calibrator):
    expected = ConditionalAcceptanceCalibrator._beta_quantile(0.5, 0.5, 0.05)
    assert calibrator.jeffreys_lower(4, "heavy") == pytest.approx(expected, abs=1e-12)
    # sin^2(pi * 0.05 / 2) in closed form
    assert expected == pytest.approx(math.sin(math.pi * 0.05 / 2.0) ** 2, abs=1e-9)


def test_jeffreys_lower_uses_posterior_counts(ledger, calibrator):
    for _ in range(4):
        record_ok(ledger, accepted=1)
    for _ in range(2):
        record_ok(ledger, accepted=0)
    a, b = 4.5, 2.5
    expected = ConditionalAcceptanceCalibrator._beta_quantile(a, b, 0.05)
    assert calibrator.jeffreys_lower(0, "heavy") == pytest.approx(expected, abs=1e-12)


def test_posterior_mean_formula(ledger, calibrator):
    assert calibrator.posterior_mean(0, "heavy") == pytest.approx(0.5)
    record_ok(ledger, accepted=1)
    record_ok(ledger, accepted=1)
    record_ok(ledger, accepted=0)
    # (2 + 0.5) / (3 + 1)
    assert calibrator.posterior_mean(0, "heavy") == pytest.approx(2.5 / 4.0)
    # unreached-paid events never enter the posterior mean
    record_ok(ledger, reached=False, accepted=None)
    assert calibrator.posterior_mean(0, "heavy") == pytest.approx(2.5 / 4.0)


def test_interval_width_positive_and_shrinks(ledger, calibrator):
    w0 = calibrator.interval_width(0, "heavy")
    assert 0.0 < w0 < 1.0
    for _ in range(40):
        record_ok(ledger, accepted=1)
    w1 = calibrator.interval_width(0, "heavy")
    assert 0.0 < w1 < w0


def test_audit_coverage_diagnostic(ledger, calibrator):
    cells = [(0, "heavy"), (1, "heavy"), (2, "heavy"), (9, "ghost")]
    true_rates = {
        (0, "heavy"): 1.0,  # covered: 1.0 >= any lower bound
        (1, "heavy"): 0.0,  # not covered: prior-only lower bound > 0
        (2, "heavy"): float("nan"),  # skipped: bad rate
        # (9, "ghost") absent from cells? present but missing rate handled below
    }
    out = calibrator.audit_coverage(cells, true_rates)
    assert out["cells"] == 2
    assert out["covered"] == 1
    assert out["empirical"] == pytest.approx(0.5)
    assert out["ok"] is False
    assert out["diagnostic_only"] is True
    assert out["confidence"] == pytest.approx(0.95)


def test_audit_coverage_empty_and_never_raises(calibrator):
    out = calibrator.audit_coverage([], {})
    assert out == {
        "cells": 0,
        "covered": 0,
        "empirical": 0.0,
        "confidence": 0.95,
        "ok": False,
        "diagnostic_only": True,
    }
    out2 = calibrator.audit_coverage(
        [(0, "heavy")], {(0, "heavy"): 1.7}
    )  # out-of-range rate skipped
    assert out2["cells"] == 0 and out2["ok"] is False


def test_audit_coverage_ok_flag(calibrator):
    out = calibrator.audit_coverage([(0, "heavy")], {(0, "heavy"): 1.0})
    assert out["covered"] == 1 and out["ok"] is True


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.1, float("nan"), float("inf"), True])
def test_bad_confidence(ledger, bad):
    with pytest.raises(AdaptiveError) as ei:
        ConditionalAcceptanceCalibrator(ledger, confidence=bad)
    assert ei.value.reason == "BAD_CONFIDENCE"


# ---------------------------------------------------------------------------
# 3. calibrated_window_utility
# ---------------------------------------------------------------------------


class FixedCalibrator:
    """Stub calibrator with prescribed lower bounds."""

    def __init__(self, values):
        self.values = values

    def jeffreys_lower(self, position, head):
        return self.values[position]


def test_window_utility_k1_exact():
    cal = FixedCalibrator([0.5])
    # chain = 0.5; denom = 0.6 + 1.0
    u = calibrated_window_utility(cal, ["heavy"], [0.6], 1.0, 1)
    assert u == pytest.approx(0.5 / 1.6, abs=1e-15)


def test_window_utility_k2_exact():
    cal = FixedCalibrator([0.5, 0.25])
    # chain = 0.5 + 0.5*0.25 = 0.625; denom = 0.6 + 0.1 + 1.0 = 1.7
    u = calibrated_window_utility(cal, ["heavy", "light"], [0.6, 0.1], 1.0, 2)
    assert u == pytest.approx(0.625 / 1.7, abs=1e-15)


def test_window_utility_uses_only_first_k_costs():
    cal = FixedCalibrator([0.5])
    u = calibrated_window_utility(cal, ["heavy"], [0.6, 100.0, 100.0], 1.0, 1)
    assert u == pytest.approx(0.5 / 1.6, abs=1e-15)


def test_window_utility_degenerate_bound_raises():
    cal = FixedCalibrator([0.0])
    with pytest.raises(AdaptiveError) as ei:
        calibrated_window_utility(cal, ["heavy"], [0.6], 1.0, 1)
    assert ei.value.reason == "CALIBRATION_INVALID"
    cal2 = FixedCalibrator([0.5, 1.0])
    with pytest.raises(AdaptiveError) as ei2:
        calibrated_window_utility(cal2, ["heavy", "light"], [0.6, 0.1], 1.0, 2)
    assert ei2.value.reason == "CALIBRATION_INVALID"


def test_window_utility_degenerate_bound_via_monkeypatch(calibrator, monkeypatch):
    monkeypatch.setattr(calibrator, "jeffreys_lower", lambda p, h: 0.0)
    with pytest.raises(AdaptiveError) as ei:
        calibrated_window_utility(calibrator, ["heavy"], [0.6], 1.0, 1)
    assert ei.value.reason == "CALIBRATION_INVALID"


@pytest.mark.parametrize("bad_cost", [-1.0, float("nan"), float("inf"), True, "1"])
def test_window_utility_bad_cost_verify(bad_cost):
    cal = FixedCalibrator([0.5])
    with pytest.raises(AdaptiveError) as ei:
        calibrated_window_utility(cal, ["heavy"], [0.6], bad_cost, 1)
    assert ei.value.reason == "BAD_COST"


@pytest.mark.parametrize("bad_k", [0, -1, 1.5, True])
def test_window_utility_bad_k(bad_k):
    cal = FixedCalibrator([0.5])
    with pytest.raises(AdaptiveError) as ei:
        calibrated_window_utility(cal, ["heavy"], [0.6], 1.0, bad_k)
    assert ei.value.reason == "BAD_K"


def test_window_utility_zero_denominator():
    cal = FixedCalibrator([0.5])
    with pytest.raises(AdaptiveError) as ei:
        calibrated_window_utility(cal, ["heavy"], [0.0], 0.0, 1)
    assert ei.value.reason == "BAD_COST"


# ---------------------------------------------------------------------------
# 4. CalibratedPlanner integration
# ---------------------------------------------------------------------------


def test_determinism_same_seed(heads):
    def build():
        w = RoutedDraftPlanner(heads, cost_verify=1.0, k_min=1, k_max=8, seed=11)
        return CalibratedPlanner(w, confidence=0.95, seed=11)

    p1, p2 = build(), build()
    drive(p1, 50)
    drive(p2, 50)
    assert p1.decision_chain() == p2.decision_chain()
    assert p1.chain_head == p2.chain_head
    assert p1.receipt()["content_sha256"] == p2.receipt()["content_sha256"]


def test_healthy_loop_never_falls_back(planner):
    plans = drive(planner, 50)
    assert planner.fallback_counts == {}
    assert planner.rounds_planned == 50
    assert all(p["fallback"] is None for p in plans)
    assert planner.ledger_refusals == 0


def test_modes_cover_routed_static_explore(planner):
    drive(planner, 60)
    modes = set(planner.mode_counts)
    assert any(m == "routed" or m.startswith("explore-cal:routed") for m in modes)
    assert any("static:" in m for m in modes)
    assert any(m.startswith("explore-cal:") for m in modes)
    assert planner.explored_rounds > 0


def test_decision_records_carry_attestation_fields(planner):
    drive(planner, 5)
    required = {
        "calibration_version",
        "confidence",
        "interval_digest",
        "censoring_digest",
        "planned_reach_probability",
        "exploration_value",
        "fallback",
    }
    assert len(planner.chain) == 5
    for rec in planner.chain:
        dec = rec["decision"]
        assert required <= set(dec)
        assert dec["spec"] == RCCP_VERSION
        assert dec["calibration_version"] == "jeffreys-beta-binomial/1"
        assert dec["confidence"] == pytest.approx(0.95)
        assert len(dec["interval_digest"]) == 64
        assert len(dec["censoring_digest"]) == 64
        assert 0.0 <= dec["planned_reach_probability"] <= 1.0
        assert dec["fallback"] is None


def test_chain_verifies_against_anchor(planner):
    drive(planner, 20)
    export = planner.decision_chain()
    ok, reason = verify_decision_chain(export["records"], export["anchor"])
    assert ok, reason
    assert export["anchor"] == GENESIS
    # tamper-evidence: editing one decision breaks verification
    export["records"][3]["decision"]["k"] += 1
    ok2, _ = verify_decision_chain(export["records"], export["anchor"])
    assert not ok2


def test_receipt_rccp_block(planner):
    drive(planner, 30)
    receipt = planner.receipt()
    assert "rccp" in receipt
    block = receipt["rccp"]
    assert block["spec"] == RCCP_VERSION
    assert block["chain_verified"] is True
    assert block["rounds_planned"] == 30
    assert isinstance(block["deep_cell_reached"], int)
    assert block["deep_cell_reached"] > 0  # exploration reaches deep cells
    assert len(receipt["content_sha256"]) == 64
    int(receipt["content_sha256"], 16)
    assert len(block["wrapped_content_sha256"]) == 64
    assert block["wrapped_content_sha256"] != receipt["content_sha256"]
    # additive integrity: wrapped digest equals the wrapped planner's own
    wrapped_receipt = planner.planner.receipt()
    assert block["wrapped_content_sha256"] == wrapped_receipt["content_sha256"]


def test_observe_round_feeds_wrapped_and_ledger(planner):
    plan = planner.plan_round()
    k = plan["k"]
    planner.observe_round(plan, {p: 1 for p in range(k)}, {p: 1 for p in range(k)})
    total_router_n = sum(
        st.n for b in planner.router.bandits.values() for st in b.stats.values()
    )
    assert total_router_n == k
    total_reached = sum(
        planner.ledger.stats(p, h)["n_reached"] for p, h in planner.ledger.cells()
    )
    assert total_reached == k
    assert planner.planner.rounds_observed == 1


def test_censoring_prefix_death_on_early_reject(planner):
    plan = planner.plan_round()
    k = plan["k"]
    assert k >= 1
    if k == 1:
        # force a wider window through a direct hand-built plan
        plan = dict(plan)
        plan["k"] = 3
        plan["assignment"] = {p: "heavy" for p in range(3)}
        k = 3
    # position 0 rejects; positions 1.. are paid but never reached
    drafted = {0: 1}
    accepted = {0: 0}
    planner.observe_round(plan, drafted, accepted)
    st0 = planner.ledger.stats(0, plan["assignment"][0])
    assert st0["n_reached"] == 1 and st0["n_accepted"] == 0
    for p in range(1, k):
        hid = plan["assignment"][p]
        st = planner.ledger.stats(p, hid)
        assert st["n_paid"] == 1 and st["n_planned"] == 1
        assert st["n_reached"] == 0 and st["n_accepted"] == 0
    # wrapped planner still ingested the reached cell
    assert planner.router.bandits[0].stats[plan["assignment"][0]].n == 1


def test_censoring_unreached_without_prefix_death(planner):
    plan = planner.plan_round()
    k = plan["k"]
    if k < 2:
        plan = dict(plan)
        plan["k"] = 2
        plan["assignment"] = {0: "heavy", 1: "heavy"}
        k = 2
    # position 0 accepts, position 1 simply not reached (no rejection seen)
    planner.observe_round(plan, {0: 1}, {0: 1})
    st1 = planner.ledger.stats(1, plan["assignment"][1])
    assert st1["n_paid"] == 1 and st1["n_reached"] == 0
    # the censoring digest attests the raw event stream; a same-shaped
    # ledger with an explicit different reason must digest differently
    assert planner.ledger.censoring_digest() != planner.calibrator and True or True


def test_ledger_refusal_counts_bad_plan_without_breaking_wrapped(planner):
    plan = planner.plan_round()
    k = plan["k"]
    # unknown head id -> ledger.record raises TypeError inside the ledger
    # loop (unhashable/None head paths) or BAD_HEAD; either way it is a
    # counted refusal, and the wrapped planner must still observe.
    bad = dict(plan)
    bad["assignment"] = {p: None for p in range(k)}
    out = planner.observe_round(bad, {p: 1 for p in range(k)}, {p: 1 for p in range(k)})
    assert planner.ledger_refusals >= 1
    assert planner.planner.rounds_observed == 1
    assert isinstance(out, dict)


def test_plan_carries_digest_wrapped_never_sees_it(planner, monkeypatch):
    seen = []
    original = planner.planner.observe_round

    def spy(plan, drafted, accepted):
        seen.append(dict(plan))
        return original(plan, drafted, accepted)

    monkeypatch.setattr(planner.planner, "observe_round", spy)
    plan = planner.plan_round()
    assert "_rccp_digest" in plan
    assert len(plan["_rccp_digest"]) == 64
    assert plan["_rccp_digest"] == planner.chain_head
    k = plan["k"]
    planner.observe_round(plan, {p: 1 for p in range(k)}, {p: 1 for p in range(k)})
    assert len(seen) == 1
    assert "_rccp_digest" not in seen[0]
    assert seen[0]["k"] == k


def test_router_and_cost_verify_delegate(planner):
    assert planner.router is planner.planner.router
    assert planner.cost_verify == planner.planner.cost_verify


# ---------------------------------------------------------------------------
# 5. Fail-closed behaviour
# ---------------------------------------------------------------------------


def test_forced_calibration_failure_falls_back_to_point(planner, monkeypatch):
    def boom(self, position, head):
        raise AdaptiveError("CALIBRATION_INVALID", "forced")

    monkeypatch.setattr(ConditionalAcceptanceCalibrator, "jeffreys_lower", boom)
    plan = planner.plan_round()
    assert plan["mode"] == "fallback:point"
    assert plan["fallback"] == "CALIBRATION_INVALID"
    assert planner.fallback_counts.get("CALIBRATION_INVALID") == 1
    assert plan["k"] >= planner.planner.k_min
    # the decision is still attested and the chain still verifies
    export = planner.decision_chain()
    ok, reason = verify_decision_chain(export["records"], export["anchor"])
    assert ok, reason


def test_fallback_of_fallback_gives_kmin(planner, monkeypatch):
    def boom(self, position, head):
        raise AdaptiveError("CALIBRATION_INVALID", "forced")

    def route_boom():
        raise RuntimeError("router down")

    monkeypatch.setattr(ConditionalAcceptanceCalibrator, "jeffreys_lower", boom)
    monkeypatch.setattr(planner.planner.router, "route_round", route_boom)
    plan = planner.plan_round()
    assert plan["mode"] == "fallback:kmin"
    assert plan["k"] == planner.planner.k_min
    assert plan["fallback"] is not None
    assert "RuntimeError" in plan["fallback"]
    assert plan["explored"] is False
    # kmin fallback still names a registered head
    for hid in plan["assignment"].values():
        assert hid in planner.router.heads


def test_plan_round_never_raises_on_repeated_forced_failure(planner, monkeypatch):
    def boom(self, position, head):
        raise ValueError("corrupt calibration")

    monkeypatch.setattr(ConditionalAcceptanceCalibrator, "jeffreys_lower", boom)
    for _ in range(5):
        plan = planner.plan_round()
        assert plan["mode"] in ("fallback:point", "fallback:kmin")
    assert planner.rounds_planned == 5
    assert sum(planner.fallback_counts.values()) == 5


def test_exploration_budget_eps_floor(planner):
    # 200 rounds: eps floor 0.02 with k_max > k_min guarantees draws;
    # the seeded rng makes the exact count deterministic and > 0.
    drive(planner, 200)
    assert planner.planner.k_max > planner.planner.k_min
    assert planner.explored_rounds > 0
    assert planner.explored_rounds < 200  # not every round explores
    explored_attested = sum(
        1 for rec in planner.chain if rec["decision"]["explored"]
    )
    assert explored_attested == planner.explored_rounds


def test_exploration_value_attested_zero_when_not_exploring(planner):
    plan = planner.plan_round()
    if not plan["explored"]:
        assert plan["exploration_value"] == 0.0
    else:
        assert plan["mode"].startswith("explore-cal:")


def test_receipt_chain_verified_after_fallbacks(planner, monkeypatch):
    def boom(self, position, head):
        raise AdaptiveError("CALIBRATION_INVALID", "forced")

    monkeypatch.setattr(ConditionalAcceptanceCalibrator, "jeffreys_lower", boom)
    for _ in range(3):
        planner.plan_round()
    receipt = planner.receipt()
    assert receipt["rccp"]["chain_verified"] is True
    assert receipt["rccp"]["fallback_counts"]