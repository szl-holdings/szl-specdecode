# specrouter v0.1.0 — position-routed cross-family speculative draft router

**The undreamed gap, wired.** Estate lap LAP135 established (arXiv 2611.34092): HSGD-style
heads help early draft positions, HSM-style heads help the tail, and no verified field
leader routes between them. The 2026-12-10 web harvest (LAP179) confirms the industry is
at the doorstep but has not crossed it:

| Leader | What they do | What they still do NOT do |
|---|---|---|
| HCSpec (ACL 2026, 2026.acl-long.353) | position-specialized two-tier cascade, 15-30% over EAGLE-3 | tiers are STATIC; no live telemetry |
| DART (EMNLP 2026, 2026.emnlp-main.492) | parallel one-pass drafting + tree pruning | single family, no routing |
| P-EAGLE (Speculators v0.6.0, vLLM) | parallel drafting in production runtime | single family, no routing |
| SpecForge v0.3.0 (LMSYS) | unifies EAGLE3/3.1, P-EAGLE, DFlash, Domino, DSpark behind one runtime | family choice static per deployment |

**specrouter closes the gap**: an online per-position bandit that routes each draft
position to the head with the best LIVE acceptance telemetry, with:

- **Estate fail-closed doctrine**: corrupt telemetry (accepted>drafted, negative,
  drafted=0) is refused, never ingested; unknown heads refused; the router falls back
  to the HCSpec position-decay prior until per-cell samples suffice.
- **Incumbent-retention hysteresis** (estate doctrine, no thrash): a challenger must
  beat the incumbent by 10% for 3 consecutive rounds before a switch.
- **Lossless by construction**: routing only chooses which head proposes; the verifier
  still accepts/rejects every token, so output distribution equals the verifier's.
- **Portable content-free receipt**: JSON routing receipt (per-position incumbents,
  EWMA acceptance, switch events, refusal counts) with sha256 content hash, no prompts
  or token text. Aligned with the emerging IETF receipt ecosystem:
  RATS attested-inference-receipt draft (AIR v1), Finest-AI/inference-receipts
  (signed content-free record, 40-line verifier), AFiR (post-quantum ML-DSA-65
  profile for SPICE). Estate wave-logs receipts remain the durable chain; the
  specrouter receipt is the per-request routing attestation inside it.

## Results (deterministic seeds, 2000 rounds, 8 positions, 3 heads)

| Config | Accept rate |
|---|---|
| **specrouter adaptive** | **0.8424** |
| best static (light only) | 0.6929 |
| static parallel only | 0.4893 |
| static heavy only | 0.4343 |

**+14.95 points over the best static family.** Converged incumbents: heavy head at
positions 0-2, light head at positions 3-7, 8 switches total (one per position),
regime-change adaptation verified, fail-closed verified (10/10 test rail,
`tests/test_specrouter.py`, standalone `python -B tests/test_specrouter.py -v`).

## Files

- `src/szl_specdecode/specrouter.py` — router, bandit, receipt, offline simulator
- `tests/test_specrouter.py` — 10-test fail-closed unittest rail
- `tests/bench_specrouter.py` — reproducible headline bench (deterministic seeds)

## Integration path

Drop-in for this repo's stack (PRs #19/#20): the stacked draft heads register as
`DraftHead`s with their per-position priors; the serving loop calls `route_round()`
before drafting and `observe_round()` with verified acceptance after each round;
`receipt()` feeds the estate receipt chain. No GPU needed to test; the Blackwell box
runs the real heads when the fire gate opens.
