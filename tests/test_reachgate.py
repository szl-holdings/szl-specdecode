# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Tests for reachgate.py (ReachGate-v2 v0.1.0).

Pure stdlib + pytest. Mirrors the pre-registered LAP200 falsifier design:
delegation by default; the gate fires only on maturity + momentum +
economics; fail-closed everywhere (malformed observations are counted,
never raise; gate errors return the wrapped plan unchanged).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from szl_specdecode.reachgate import (  # noqa: E402
    REACHGATE_VERSION,
    GateError,
    ReachGatePlanner,
    _jeffreys_mean,
)
from szl_specdecode.specrouter import DraftHead  # noqa: E402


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


class FakeWrapped:
    """Minimal v0.2.4-shaped planner: fixed plan, records observations."""

    def __init__(self, heads, k=2, k_max=8):
        self.router = type("R", (), {})()
        self.router.heads = {h.head_id: h for h in heads}
        self.cost_verify = 1.0
        self.k_min = 1
        self.k_max = k_max
        self.k = k
        self.assignment = {p: "light" for p in range(k_max)}
        self.observed = []

    def plan_round(self):
        return {
            "k": self.k,
            "assignment": dict(self.assignment),
            "mode": "routed",
            "explored": False,
            "a_hat": 0.9,
            "cost_draft": 0.1 * self.k,
            "utility": 0.9,
        }

    def observe_round(self, plan, drafted, accepted):
        self.observed.append((plan["k"], sorted(drafted)))


def feed(planner, rounds, k, accepts, head="light"):
    """Healthy plan/observe loop with synthetic (possibly deep) telemetry."""
    plan = {"k": k, "assignment": {p: head for p in range(k)}}
    for _ in range(rounds):
        planner.observe_round(
            plan, {p: 1 for p in range(k)}, {p: accepts(p) for p in range(k)}
        )


def test_version():
    assert REACHGATE_VERSION == "0.1.0"


def test_jeffreys_mean_sanity():
    assert _jeffreys_mean(9, 1) == pytest.approx(9.5 / 11.0)


def test_ctor_rejects_bad_mature_n(heads):
    w = FakeWrapped(heads)
    with pytest.raises(GateError) as ei:
        ReachGatePlanner(w, mature_n=0)
    assert ei.value.code == "BAD_MATURE_N"


def test_delegation_identity_no_telemetry(heads):
    w = FakeWrapped(heads, k=2)
    g = ReachGatePlanner(w, seed=1)
    plan = g.plan_round()
    assert plan["k"] == 2
    assert plan["mode"] == "routed"
    assert g.gate_fired == 0


def test_gate_fires_mature_momentum(heads):
    w = FakeWrapped(heads, k=2)
    g = ReachGatePlanner(w, seed=2)
    g.plan_round()  # orig plan set: wrapped feeding is exercised
    feed(g, 40, 6, lambda p: 1)  # positions 0..5 light accept persistently
    plan = g.plan_round()
    assert plan["k"] > 2
    assert "reachgate" in plan["mode"]
    assert g.gate_fired == 1
    assert plan["k"] <= g.k_max


def test_no_momentum_no_fire(heads):
    w = FakeWrapped(heads, k=2)
    g = ReachGatePlanner(w, seed=3)
    g.plan_round()
    feed(g, 40, 6, lambda p: 1 if p < 2 else 0)  # deep cells reject
    plan = g.plan_round()
    assert plan["k"] == 2
    assert g.gate_fired == 0


def test_kmax_no_extension(heads):
    w = FakeWrapped(heads, k=8)
    g = ReachGatePlanner(w, seed=4)
    g.plan_round()
    feed(g, 40, 8, lambda p: 1)
    plan = g.plan_round()
    assert plan["k"] == 8
    assert g.gate_fired == 0


def test_malformed_counted_no_crash(heads):
    w = FakeWrapped(heads, k=2)
    g = ReachGatePlanner(w, seed=5)
    g.plan_round()
    g.observe_round(
        {"k": 2, "assignment": {0: "light", 1: "light"}},
        {0: 1, "x": 1, 2: 1},
        {0: 5, 1: 1},
    )
    assert g.ledger_refusals >= 2
    assert g.gate_refusals == 0


def test_recency_guard_blocks_stale_gate(heads):
    w = FakeWrapped(heads, k=2)
    g = ReachGatePlanner(w, seed=6)
    g.plan_round()
    feed(g, 40, 6, lambda p: 1)
    assert g.plan_round()["k"] > 2  # pre-swap: the gate fires
    feed(g, 60, 6, lambda p: 1 if p < 2 else 0)  # abrupt-style swap
    plan = g.plan_round()
    assert plan["k"] == 2  # stale lifetime posterior no longer sufficient
    assert g.gate_fired == 1


def test_wrapped_sees_own_window(heads):
    w = FakeWrapped(heads, k=2)
    g = ReachGatePlanner(w, seed=2)
    g.plan_round()
    feed(g, 40, 6, lambda p: 1)
    assert w.observed  # the wrapped planner was fed every round
    assert all(k <= 2 for k, _ in w.observed)  # only its own original cells
    assert w.observed[-1] == (2, [0, 1])
