# Frontier Note: Position-Routed Speculative Training (LAP120)

Status: SOFTWARE study + planning absorb. Unsigned, advisory,
propose-only. Nothing here is trained, executed, measured, or
benchmarked by this repository. The position split that motivates
routing is single-paper evidence from arXiv 2611.34092 on NVIDIA
models and requires replication before being treated as a rule. No
routing policy has paper evidence; the routing benefit is NOT RUN and
UNTESTED, and no routing experiment has been performed here.

## The gap nobody routed through

The LAP119 study ([LEADER-STUDY-SPECULATIVE-DRAFTING.md](LEADER-STUDY-SPECULATIVE-DRAFTING.md))
absorbed two training-only methods from
[arXiv:2611.34092](https://arxiv.org/abs/2611.34092): Hidden State
Mixing (helps the draft tail) and Hidden State Gradient Detach (helps
early positions). The paper reports the position split as an
observation and leaves it there: nobody in the paper, and none of the
verified field leaders (EAGLE-3, Medusa, Draft-OPD, PARD, AngelSpec),
routes training treatment per draft position.

LAP120 closes that gap at the planning cut. This is a static
per-depth position router, not a curriculum: there is no step, stage,
or schedule dimension.

## What the router actually does (`route_plan.py`)

- **paper_split policy**: depths `1..split_point` route to
  `hsgd_detach`, deeper depths route to `hsm_mix`. The split point is
  a required parameter (`1 <= split_point <= K-1`), so both routes
  always exist and the module never implies a paper-derived default.
  `K=1` fails closed: there is nothing to route.
- **bernoulli_route policy**: one seeded draw per depth, ascending
  (`random.Random("route|" + seed)`, `hsm_mix` iff draw `< p_hsm`),
  so `p_hsm=0` yields all HSGD and `p_hsm=1` all HSM. NaN, infinity,
  booleans, and strings are rejected, never coerced.
- Each routed depth's sub-plan is the real LAP119 plan for that
  depth, built under a deterministic per-depth derived child seed
  (`route|seed|policy|depth|route`); no shared streams.
- Every routing decision is a `RouteReceipt` bound to the digest of
  the child sub-plan it produced, so a receipt can never be paired
  with a different sub-plan. The whole assignment, including honesty
  metadata, digests to one SHA3 over canonical JSON.
- Child-plan failures propagate fail-closed (`CHILD_PLAN_FAILED`); no
  partial plan is ever emitted as valid.

## The counterfactual family (`route_counterfactual.py`)

The second artifact turns the router from one plausible policy into a
replayable hypothesis family (kimi's proposal, planning-only): a
deterministic experiment manifest with paired arms on identical
token/depth/seed budgets: pure HSGD, pure HSM, fixed-split routing,
seeded Bernoulli routing, and a paper-style combined-training
silhouette (HSM and HSGD jointly at every depth, which is the paper's
combined setting, not a routed policy). Every arm carries an explicit
NOT_RUN result slot; zero experiments are executed.

It also emits a route-sensitivity certificate: replays under adjacent
split points (reporting flip depths and Hamming distance; adjacent
splits differ by exactly one flipped depth by construction) and under
three derived Bernoulli seeds (reporting Hamming distance to the base
assignment). All metrics are symbolic properties of the assignment.
No acceptance-length, speedup, or quality value appears anywhere.

## What is honestly NOT here

- No tensors, no forward or backward pass, no training, no
  distillation, no measurement. Planning cut only; `experiments_run`
  is 0 and `measurement_status` is NOT_RUN on every artifact.
- The routing benefit is UNMEASURED and UNTESTED. The motivating
  position split is single-paper evidence. No AL value from the
  paper is an expected value for this estate.
- Routing and the counterfactual manifest are this estate's
  extensions. They are not in the paper and are not attributed to
  NVIDIA or the paper's authors. The paper's combined result is
  joint training, not routing; the fields
  `paper_reports_combined_training: True` and
  `combined_training_is_joint_not_routed: True` keep that distinct.
- Honesty fields on every artifact: `paper_contains_routing: False`,
  `routing_paper_evidence: NONE`, `routing_benefit_measured: False`,
  `measurement_status: NOT_RUN`, `routing_validation_status:
  UNTESTED`, `curriculum_schedule_defined: False`, admission
  `HOLD_UNSIGNED_ADVISORY`.

## LAP120 labor chain (advisory; workers never gate)

- kimi-k3.1-pro:cloud design consult (nonce
  SZL-KIMI-LAP120-ROUTER-20261210): verdict sound-with-conditions; 10
  code-level must-fixes reconciled (per-depth derived child seeds,
  receipts bound to child digests, honesty metadata inside the
  digest trust boundary, fail-closed child propagation, adversarial
  tests for NaN/inf/bool/boundary inputs); 6 honesty gaps applied
  (NOT_RUN/UNTESTED statuses, routing_paper_evidence NONE, joint vs
  routed distinction, curriculum language removed); proposed the
  counterfactual manifest adopted here verbatim in spirit.
- nemotron-3-ultra:cloud witness (nonce
  SZL-NEMO-LAP120-WITNESS-20261210): study_faithful true,
  implementable strict stdlib fail-closed true, zero must-fixes, all
  7 meditation points KEEP, verdict PASS.

## Estate levers banked (owner-gated, not started)

1. Route-aware MTP boosting: apply the LAP119 boosting recipe under
   a routed curriculum for estate draft modules (szl-forge cascade,
   khipu-x1), GPU evidence required, receipts before spend.
2. Route selection from measured per-position acceptance: once real
   per-depth acceptance receipts exist, choose split points from
   evidence instead of parameters. Nothing measured yet; this is a
   design note, not a result.
3. The counterfactual manifest is the preregistration shell for any
   future owner-approved routing experiment: arms differ only in the
   routing intervention, budgets are matched, and results stay NOT_RUN
   until a separate seat-approved change runs them.

## Honest limitations

No training, inference, or measurement is performed or claimed. A
separate training implementation would be required for any numerical
claim, and none is made here. A green planning test suite establishes
schema and determinism properties only; it says nothing about training
stability, acceptance length, quality, latency, or serving value.
Comparative claims remain pinned to the paper's reported figures and
remain single-paper evidence.
