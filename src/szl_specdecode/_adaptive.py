# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SZL Holdings
"""F1-T1/T2: distribution-exact speculative verification + adaptive draft length.

Additive module (zero-stomp): does not modify _verify or any existing surface.

Honesty notes (estate doctrine):
- Rejection-sampling acceptance is exact for the DISTRIBUTIONS GIVEN: the
  accepted-from-draft plus residual mixture reproduces p exactly, in
  expectation. This is a CPU reference; no speedup claim, no GPU kernel
  claim, no claim about any deployed draft model.
- Statistical tests use seeded PRNGs and disclose their tolerances.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Dict, Mapping, Tuple

ADAPTIVE_VERSION = "szl_specdecode/adaptive/v1"
_SUM_TOL = 1e-9


class AdaptiveError(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason + (": " + detail if detail else ""))
        self.reason = reason
        self.detail = detail


def _check_distribution(dist: Any, name: str) -> None:
    if not isinstance(dist, Mapping) or not dist:
        raise AdaptiveError("BAD_DISTRIBUTION", name)
    total = 0.0
    for tok, prob in dist.items():
        if isinstance(prob, bool) or not isinstance(prob, (int, float)) or prob < 0:
            raise AdaptiveError("BAD_PROBABILITY", "%s[%r]=%r" % (name, tok, prob))
        total += float(prob)
    if abs(total - 1.0) > _SUM_TOL:
        raise AdaptiveError("NOT_NORMALIZED", name + " sum=%.12f" % total)


def validate_pair(p: Mapping, q: Mapping) -> None:
    _check_distribution(p, "p")
    _check_distribution(q, "q")
    for tok, prob in p.items():
        if prob > 0 and q.get(tok, 0) <= 0:
            raise AdaptiveError("SUPPORT_VIOLATION", repr(tok))


def accept_probability(p: Mapping, q: Mapping, token: Any) -> float:
    qt = q.get(token, 0.0)
    pt = p.get(token, 0.0)
    if qt <= 0:
        raise AdaptiveError("SUPPORT_VIOLATION", repr(token))
    return min(1.0, pt / qt)


def residual_distribution(p: Mapping, q: Mapping) -> Dict[Any, float]:
    residual = {t: max(0.0, float(p[t]) - float(q[t])) for t in p}
    total = sum(residual.values())
    if total <= 0.0:
        return {}
    return {t: v / total for t, v in residual.items() if v > 0}


def sample(p: Mapping, q: Mapping, rng: random.Random) -> Tuple[Any, str]:
    """One draw exactly from p: draft-accept with prob min(1, p/q), else residual."""
    validate_pair(p, q)
    tokens = sorted(q, key=str)
    x = rng.choices(tokens, weights=[float(q[t]) for t in tokens], k=1)[0]
    if rng.random() < accept_probability(p, q, x):
        return x, "draft"
    residual = residual_distribution(p, q)
    if not residual:
        return x, "draft"
    rtokens = list(residual)
    y = rng.choices(rtokens, weights=[residual[t] for t in rtokens], k=1)[0]
    return y, "residual"


def expected_accepted(a_hat: float, k: int) -> float:
    """E[A_k] = sum_{j=1..k} a^j = a(1-a^k)/(1-a) for a < 1."""
    if not 0.0 <= a_hat <= 1.0:
        raise AdaptiveError("BAD_A_HAT")
    if k < 0:
        raise AdaptiveError("BAD_K")
    if a_hat == 0.0:
        return 0.0
    if a_hat >= 1.0:
        return float(k)
    return a_hat * (1.0 - a_hat ** k) / (1.0 - a_hat)


def adaptive_draft_length(a_hat: float, cost_draft: float, cost_verify: float,
                          k_min: int = 1, k_max: int = 8) -> int:
    """k* = argmax_k E[A_k] / (k*C_d + C_t); ties resolved to the smallest k."""
    if not 0.0 <= a_hat <= 1.0:
        raise AdaptiveError("BAD_A_HAT")
    if cost_draft <= 0:
        raise AdaptiveError("BAD_COST", "cost_draft must be > 0")
    if cost_verify < 0:
        raise AdaptiveError("BAD_COST", "cost_verify must be >= 0")
    if not 1 <= k_min <= k_max:
        raise AdaptiveError("BAD_K_RANGE")
    best_k = k_min
    best_u = -1.0
    for k in range(k_min, k_max + 1):
        u = expected_accepted(a_hat, k) / (k * cost_draft + cost_verify)
        if u > best_u:
            best_k, best_u = k, u
    return best_k


def receipt(p: Mapping, q: Mapping, seed: int = 0, n: int = 2000) -> Dict[str, Any]:
    """Empirical marginal receipt: seeded sample run + counts digest."""
    rng = random.Random(seed)
    counts: Dict[Any, int] = {t: 0 for t in p}
    paths = {"draft": 0, "residual": 0}
    for _ in range(n):
        tok, path = sample(p, q, rng)
        counts[tok] = counts.get(tok, 0) + 1
        paths[path] += 1
    return {
        "n": n,
        "counts": counts,
        "empirical": {t: c / n for t, c in counts.items()},
        "paths": paths,
        "digest": hashlib.sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest(),
    }


def selfcheck() -> Dict[str, Any]:
    p = {"a": 0.5, "b": 0.3, "c": 0.2}
    q = {"a": 0.25, "b": 0.25, "c": 0.5}
    r = receipt(p, q, seed=2026, n=4000)
    ok = all(abs(r["empirical"][t] - p[t]) <= 0.05 for t in p)
    if not ok:
        return {"ok": False, "module": ADAPTIVE_VERSION, "detail": r["empirical"]}
    return {"ok": True, "module": ADAPTIVE_VERSION}
