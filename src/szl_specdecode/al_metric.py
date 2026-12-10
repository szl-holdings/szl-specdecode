# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""Paper-aligned acceptance-length accounting (arXiv 2611.34092).

Adds the paper's canonical metric alongside the existing
mean_accept_len: mean acceptance length including the bonus token,
with one weight per request. Strict by default: an inconsistent
receipt fails the whole aggregate with a reason code instead of being
silently dropped. Empty aggregates are UNAVAILABLE, never 0.0. This
module only accounts over caller-supplied finalized receipts; it does
not run verification, does not measure anything, and makes no
speedup or quality claim.
"""
from __future__ import annotations

DOMAIN = "szl.specdecode.al-metric.v1"

STATUSES = ("ACCEPTED_PARTIAL", "ACCEPTED_FULL", "REJECTED_ALL")
UNAVAILABLE = "UNAVAILABLE"


class ALMetricHold(ValueError):
    """Fail-closed reason code; never include generated text in
    exceptions."""


def _field(receipt, name):
    if isinstance(receipt, dict):
        return receipt.get(name)
    return getattr(receipt, name, None)


def _al_for_receipt(receipt) -> int:
    status = _field(receipt, "status")
    if status not in STATUSES:
        raise ALMetricHold("RECEIPT_STATUS_INVALID")
    draft = _field(receipt, "draft_tokens")
    if draft is None:
        draft = ()
    if not hasattr(draft, "__len__"):
        raise ALMetricHold("DRAFT_TOKENS_INVALID")
    n_draft = len(draft)
    accepted = _field(receipt, "accepted_prefix_len")
    if (isinstance(accepted, bool) or not isinstance(accepted, int)
            or not 0 <= accepted <= n_draft):
        raise ALMetricHold("ACCEPTED_PREFIX_INVALID")
    if status == "ACCEPTED_FULL" and accepted != n_draft:
        raise ALMetricHold("FULL_MISMATCH")
    if status == "ACCEPTED_PARTIAL" and accepted >= n_draft:
        raise ALMetricHold("PARTIAL_MISMATCH")
    if status == "REJECTED_ALL" and accepted != 0:
        raise ALMetricHold("REJECTED_MISMATCH")
    emit_bonus = _field(receipt, "emit_bonus")
    if emit_bonus is None:
        emit_bonus = True
    if not isinstance(emit_bonus, bool):
        raise ALMetricHold("EMIT_BONUS_INVALID")
    bonus_token = _field(receipt, "bonus_token")
    if emit_bonus:
        if (isinstance(bonus_token, bool)
                or not isinstance(bonus_token, int)):
            raise ALMetricHold("BONUS_TOKEN_INVALID")
        return accepted + 1
    if bonus_token is not None:
        raise ALMetricHold("BONUS_WITHOUT_EMIT")
    return accepted


def mean_acceptance_length_including_bonus(receipts, strict=True) -> dict:
    """Request-equal mean AL. Every finalized receipt contributes one
    weight. Strict mode (default) fails closed on any invalid receipt;
    non-strict mode still never silently drops: invalid receipts are
    counted and the aggregate is marked invalid."""
    if not isinstance(receipts, (list, tuple)):
        raise ALMetricHold("RECEIPTS_NOT_SEQUENCE")
    rows = list(receipts)
    if not rows:
        return {
            "schema": DOMAIN, "status": UNAVAILABLE,
            "reason": "NO_ELIGIBLE_RECEIPTS",
            "n": 0, "mean_al_including_bonus": None,
            "mean_accepted_prefix": None, "bonus_emission_rate": None,
            "invalid_receipts": 0, "aggregate_valid": None,
            "speedup_claim": None, "credit": "Stephen Lutar",
        }
    total = 0
    prefix_total = 0
    bonus_total = 0
    invalid = 0
    for r in rows:
        try:
            al = _al_for_receipt(r)
        except ALMetricHold:
            if strict:
                raise
            invalid += 1
            continue
        total += al
        prefix_total += _field(r, "accepted_prefix_len")
        bonus_total += 1 if al != _field(r, "accepted_prefix_len") else 0
    n_valid = len(rows) - invalid
    if n_valid == 0:
        return {
            "schema": DOMAIN, "status": UNAVAILABLE,
            "reason": "NO_ELIGIBLE_RECEIPTS",
            "n": 0, "mean_al_including_bonus": None,
            "mean_accepted_prefix": None, "bonus_emission_rate": None,
            "invalid_receipts": invalid, "aggregate_valid": None,
            "speedup_claim": None, "credit": "Stephen Lutar",
        }
    return {
        "schema": DOMAIN, "status": "OK",
        "n": len(rows),
        "mean_al_including_bonus": total / n_valid,
        "mean_accepted_prefix": prefix_total / n_valid,
        "bonus_emission_rate": bonus_total / n_valid,
        "invalid_receipts": invalid,
        "aggregate_valid": invalid == 0,
        "strict_mode": strict,
        "speedup_claim": None,
        "credit": "Stephen Lutar",
    }
