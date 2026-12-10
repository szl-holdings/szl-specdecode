# Leader Study: Speculative Drafting, Tail-Augmented (LAP119)

Status: SOFTWARE study + planning absorb. Unsigned, advisory, propose-only.
Nothing here is trained, executed, measured, or benchmarked by this
repository. All effect sizes cited below are single-paper evidence on
NVIDIA models and require replication before being treated as rules.

## Primary paper

**Improving Tail-Augmented Speculative Drafting with Hidden State Mixing
and Gradient Detach.** Yaniv Galron\*, Rabeeh Karimi Mahabadi\*, Maor
Ashkenazi\* et al., NVIDIA. [arXiv:2611.34092](https://arxiv.org/abs/2611.34092),
[NVIDIA research page](https://research.nvidia.com/labs/nemotron/tail-augmented-drafting/).

Two training-only methods that improve MTP acceptance length without
adding inference cost:

- **Hidden State Mixing (HSM).** In recurrent drafting, the first draft
  token and the seventh are predicted from different kinds of
  hidden-state context: standard MTP training supplies one depth per
  step, while inference keeps a target-generated prefix and appends a
  growing tail of recursively generated draft states. For token x_t,
  the target state h0[t-1], the one-step draft state h1[t-2], and the
  two-step draft state h2[t-3] are aligned alternatives: they share a
  prediction target while carrying different histories of draft
  computation. HSM aligns the available states and independently
  samples one per token position. Flavors: uniform mixing and
  exponential sparse replacement (ESR). Ground-truth token embeddings
  and prediction targets stay unchanged.
- **Hidden State Gradient Detach (HSGD).** Randomly blocks gradients
  between MTP steps and through token-embedding inputs during joint
  pretraining and SFT. Forward values and losses are unchanged; the
  paper reports it helps early draft positions, plausibly by
  regularizing components against over-adapting to ground-truth
  histories.

Paper-reported numbers (single-paper evidence, ~30B-total/3B-active
backbone, two shared-parameter MTP steps, draft length 11, T=0): mean
acceptance length 5.19 standard shared-parameter MTP, 5.24 HSGD, 5.57
HSM, 5.47 combined; the paper suggests HSM alone was best in this
experiment and that the methods split by draft position (HSGD early,
HSM tail). MTP boosting (continued MTP training with the target
backbone, embeddings, and LM head frozen, using HSM plus distillation)
improved acceptance length for every model evaluated at both sampling
temperatures: the paper reports Nemotron 3 Super 3.45 to 4.32,
Nemotron 3.5 Super 4.29 to 4.72, Nemotron 3.5 Lightning 3.48 to 3.85,
Nemotron 3 Ultra 4.39 to 4.58, and DeepSeek-V4-Pro 2.77 to 4.20
(T=0, draft length 7), and an ablation of distillation-only 3.83
versus HSM plus distillation 4.22 on Nemotron 3 Super. Against
EAGLE-3's training-time test (TTT), the paper reports HSM acceptance
close to TTT with less memory, and on Qwen3.5-122B-A10B reports HSM
AL 2.43 versus TTT 2.02. Evaluation used vLLM on the SPEED-Bench
qualitative split; mean AL counts output tokens per target
verification including the bonus token, weighted per request.

## Field leaders (web-verified)

- **EAGLE family** (Li, Wei et al., [SafeAILab/EAGLE](https://github.com/SafeAILab/EAGLE)):
  EAGLE-3 ([NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/c7b5a35ea98b62512a869c19ea7b03cb-Paper-Conference.pdf))
  introduces training-time test, simulating recurrent drafting during
  training; the HSM paper positions itself against this.
- **Medusa** (Cai et al.): multi-head drafting, the other major
  drafting family.
- **Draft-OPD** ([Simplified-Reasoning/Draft-OPD](https://github.com/Simplified-Reasoning/Draft-OPD)):
  on-policy distillation for draft models; related to the paper's
  boosting-with-distillation recipe.
- **PARD**, n-gram / suffix decoding, and Tencent's
  [AngelSpec](https://github.com/Tencent/AngelSpec) survey material map
  the broader family.
- **SPEED-Bench** (Abramovich et al.,
  [paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abramovich26a/abramovich26a.pdf),
  [NVIDIA-NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym)): the
  evaluation standard used by the paper.
- **Foundations**: Leviathan et al. and Chen et al. (2022), the
  draft-then-verify framework this repository's `_verify.py` already
  silhouettes with SHA3 receipts.

## What this repository absorbs (advisory, planning cut only)

- `szl_specdecode/hsm_plan.py`: symbolic HSM/HSGD planners. The exact
  alignment rule (depth-k draft state at index t-1-k is an aligned
  alternative for predicting x_t), seeded per-position source
  sampling with every draw recorded as a provenance receipt, ESR
  replace-or-keep decisions, HSGD detach masks with forward values
  unchanged by construction, SHA3 plan digests, explicit Aborted
  returns for empty legal sets, and honesty fields for everything not
  done (no tensors, no training, no measured effect). This is not
  NVIDIA's implementation and does not reproduce its numbers.
- `szl_specdecode/al_metric.py`: the paper's canonical acceptance
  metric added alongside the existing `mean_accept_len`: mean
  acceptance length including the bonus token, one weight per request,
  strict fail-closed validation, UNAVAILABLE (never 0.0) on empty
  aggregates, and no silent drops in non-strict mode.

## Estate levers banked (owner-gated, not started)

1. Draft-position routing: HSGD-style regularization for short drafts,
   HSM-style mixing for long drafts, mirroring the paper's
   position-split; single-paper evidence, requires replication.
2. MTP boosting as frozen-backbone continual training with HSM plus
   distillation, applicable to estate draft modules (szl-forge
   cascade curriculum, khipu-x1 accelerator reference) only with GPU
   evidence and receipts; nothing here claims a measured effect.
3. The canonical AL definition as the estate-wide metric for any
   future draft evaluation, replacing ad-hoc acceptance accounting.

## Honest limitations

No training, inference, or measurement is performed or claimed. The
planners are symbolic: they choose and receipt source selections and
detach decisions; a separate training implementation would be required
for any numerical claim, and none is made here. Comparative claims
above are pinned to the paper's reported figures and remain
single-paper evidence.
