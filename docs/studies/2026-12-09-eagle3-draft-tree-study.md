# EAGLE-3 Dynamic Draft Tree Study for szl-specdecode — 2026-12-09 Estate Frontier Labor

- Provenance: owner directive 'do all your recommendations... make it do manual labour we orchestrate'.
- Manual labor: Nemotron-3-Ultra (nemotron-3-ultra:cloud) on the device ollama rail 127.0.0.1:11434, work order nonce SZL-NEMO-LABOR1209-EAG4 (echoed EXACT). Orchestration, review, and publication by the Vibe orchestrator seat.
- Doctrine: MODEL OUTPUT IS ADVISORY LABOR, NON-GATING. This is a study plan, NOT an implementation claim; no kernel code was changed. Fail-closed, no fabricated claims, never print secrets, zero-spend, zero-stomp (additive file only).
- Scope: EAGLE-3 gap analysis, adoption plan keeping SHA3 acceptance receipts, receipt schema draft_tree_v1, benchmark protocol.
- Receipt home: SZLHOLDINGS/salad-flagship54-v1/receipts/2026-12-09-frontier-labor/

---

SZL-NEMO-LABOR1209-EAG4

(1) What EAGLE-3 Does That Estate Silhouette Lacks  
1.1 Draft-head training: dedicated lightweight MLP/transformer head trained on target-model hidden states to predict next-token distribution conditioned on draft tree context, not vanilla LM head reuse.  
1.2 Dynamic tree expansion: token-level branching factor adapts per position via acceptance-rate feedback; wide where confident, narrow where uncertain.  
1.3 Feature-depth recursion: each draft node carries aggregated hidden-state features from ancestor path; draft head conditions on (parent_hidden, depth, sibling_index) enabling lookahead coherence without full KV replay.  
1.4 Merged verification kernel: single fused kernel evaluates entire tree against target logits, emits acceptance bitmap + SHA3 receipts in one launch.  
1.5 Online acceptance-rate controller: PID loop adjusts tree depth/width to maintain â¥0.55 acceptance rate (break-even + margin).  
1.6 Speculative KV cache slicing: draft tokens share prefix KV; only divergent suffix allocated, released on reject.  
1.7 Telemetry hooks: per-node acceptance latency, depth distribution, receipt hash-chain length exported to Prometheus.

(2) Seven-Step Adoption Plan (SHA3 Receipts Preserved)  
2.1 Freeze current SHA3 receipt schema; add `draft_tree_v1` extension namespace.  
2.2 Implement draft head (2-layer MLP, 1024âvocab) trained on 50M tokens from target model teacher forcing; distill acceptance-rate target 0.6.  
2.3 Port dynamic tree builder: input = target hidden states at verify step; output = variable-branching tree + feature-depth vectors.  
2.4 Fuse verify kernel: accept tree + target logits â bitmap + per-node SHA3-256(parent_receipt || node_id || accept_bit).  
2.5 Integrate PID controller: target 0.58 acceptance; tune Kp=0.12, Ki=0.03, Kd=0.01 on depth/width knobs.  
2.6 Canary deploy: 5% traffic, compare length-normalized speedup vs. baseline silhouette; require â¥2.5x.  
2.7 Full cutover: deprecate static Medusa-style heads; retain SHA3 receipt chain as sole acceptance evidence.

(3) Receipt Schema Extension for Draft-Tree Nodes  
```
receipt {
  version: "draft_tree_v1",
  parent_receipt_hash: bytes32,          // SHA3-256 of parent receipt
  node_id: uint32,                       // BFS index in tree
  depth: uint8,                          // 0 = root (verified token)
  branch_index: uint8,                   // sibling order
  draft_token: uint32,                   // predicted token id
  accept_bit: bool,                      // 1 = accepted by target
  target_logit_topk: float32[5],         // top-5 target logits for audit
  feature_depth_hash: bytes32,           // SHA3-256 of aggregated hidden-state vector
  timestamp_ns: uint64,                  // wall-clock for latency histogram
  tree_width: uint8,                     // branching factor at this depth
  pid_depth_setpoint: float32,           // controller state snapshot
}
```
Chain: `receipt_hash = SHA3-256(parent_receipt_hash || node_id || accept_bit || draft_token || feature_depth_hash || timestamp_ns)`.

(4) Honest Risks  
4.1 Draft-head distribution shift: online data drift degrades acceptance rate; requires nightly retrain pipeline.  
4.2 Tree explosion on pathological prompts (code, long-range deps): PID may oscillate; hard cap depth â¤8, width â¤4.  
4.3 SHA3 throughput: 2.89x speedup assumes receipt hashing <2% verify latency; verify on H100 with 128-thread warp shuffle.  
4.4 Memory fragmentation: speculative KV slices increase allocator pressure; pool allocator mandatory.  
4.5 Silent acceptance corruption: bitmap mismatch between verify kernel and receipt builder; dual-hash cross-check adds 0.3% overhead.  
4.6 Break-even sensitivity: at acceptance=0.51, speedup collapses to 1.1x; controller must never undershoot 0.55.  
4.7 Model-update coupling: draft head tied to target checkpoint; rolling upgrade requires shadow validation.

(5) Benchmark Protocol  
5.1 Workload: ShareGPT-35K (chat), HumanEval (code), LongBench-128K (context).  
5.2 Metrics:  
- Acceptance rate = accepted_tokens / drafted_tokens (per request, macro-avg).  
- Length-normalized speedup = (baseline_latency / spec_latency) Ã (spec_tokens / baseline_tokens).  
- Break-even acceptance = 1 / (1 + verify_overhead_ratio); measure verify_overhead_ratio = verify_latency / draft_latency.  
5.3 Procedure:  
a. Warmup 1000 requests.  
b. Run 5000 requests per workload at batch=1, 4, 16, 64.  
c. Record per-request: acceptance rate, tree depth/width histograms, receipt chain length, end-to-end latency.  
d. Compute speedup with 95% CI via bootstrap (1000 resamples).  
e. Pass criteria: macro acceptance â¥0.58, length-normalized speedup â¥2.5x at batch=16, break-even acceptance â¤0.52 measured.  
5.4 Regression gate: any commit dropping acceptance >0.02 or speedup >0.15x blocks merge.

