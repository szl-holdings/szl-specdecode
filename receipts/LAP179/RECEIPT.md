# LAP179 RECEIPT — specrouter: the undreamed gap wired

Owner directive (verbatim): "wire it up and do thing sno oine has dreamed make it cutitng edge screap the web for the software to elverage"
Seat: Vibe web CTO seat. 2026-12-10 ~01:35-02:10Z true-UTC. Zero-stomp: no fires, no merges, no spend, no gate changes, no secrets.

## 1. WEB SCRAPE (the "software to leverage" harvest, live-verified this lap)

Speculative decoding (estate frontier domain):
- HCSpec, ACL 2026 (2026.acl-long.353): two-tier horizontal cascade, position-specialized heavy/light tiers, 15-30% over EAGLE-3, up to 3.72x over AR. TIERS ARE STATIC. https://aclanthology.org/2026.acl-long.353/
- DART, EMNLP 2026 (2026.emnlp-main.492): parallel single-pass drafting + N-gram continuity tree pruning, 2.03x-3.44x, +30% over EAGLE3. Single family. https://aclanthology.org/2026.emnlp-main.492/
- P-EAGLE (Amazon) in Red Hat Speculators v0.6.0 / vLLM: parallel drafting, exact output quality. https://developers.redhat.com/articles/2026/09/03/speeding-llm-inference-p-eagle-vllm-speculators
- vLLM parallel drafting blog. https://vllm.ai/blog/2026-07-28-speculators-parallel-drafting
- SpecForge v0.3.0 (LMSYS): unified disaggregated/colocated spec-decode stack; one runtime, many families (EAGLE3/3.1, P-EAGLE, DFlash, Domino, DSpark) — family choice STATIC per deployment. https://www.lmsys.org/blog/2026-08-04-specforge-v0-3

Verifiable inference receipts (estate receipt-moat domain, industry converging on estate doctrine):
- IETF RATS attested-inference-receipt draft AIR v1 (draft-tsyrulnikov-rats-attested-inference-receipt-02). https://datatracker.ietf.org/doc/html/draft-tsyrulnikov-rats-attested-inference-receipt-02
- Finest-AI/inference-receipts: signed content-free record, 40-line verifier. https://github.com/Finest-AI/inference-receipts
- AFiR: post-quantum ML-DSA-65 (FIPS 204) signed inference receipts, TEE-free profile for IETF SPICE. https://www.ietf.org/archive/id/draft-rotzin-spice-afir-profile-00.html

MCP (hatun-mcp domain): 2026-07-28 spec: DCR (OAuth dynamic client registration), CIMD, Streamable HTTP, MCP Apps. https://www.truefoundry.com/blog/mcp-protocol-updates-2026
Routers (szl-router domain): 2026 gateway field = LiteLLM, OpenRouter, Portkey, Bifrost, Kong AI Gateway, Agent Router (ex-Envoy AI Gateway). https://wavect.io/blog/llm-gateway-router-comparison-2026/

## 2. THE UNDREAMED GAP, WIRED

No verified leader routes BETWEEN draft families per-position using LIVE acceptance telemetry (HCSpec static tiers; DART/P-EAGLE single-family parallel; SpecForge static family choice). Built specrouter v0.1.0 (szl.specrouter/0.1.0):
- Online per-position bandit (EWMA + UCB, min-samples gate) routing each draft position to the best head by LIVE telemetry
- Estate fail-closed: corrupt telemetry REFUSED never ingested; unknown heads refused; prior (HCSpec decay prior) fallback until per-cell samples suffice
- Incumbent-retention hysteresis: challenger must win by 10% for 3 consecutive rounds (caught and fixed a real 34-switch thrash defect on the first rail run — no manufactured green)
- Lossless by construction: routing cannot change output distribution, only speed
- Content-free routing receipt with sha256 content hash, aligned with AIR v1 / Finest-AI / AFiR(SPICE)

## 3. VERIFIED RESULTS (deterministic seeds, 2000 rounds, 8 positions, 3 heads)

- adaptive 0.8424 vs best static (light) 0.6929, parallel 0.4893, heavy 0.4343 = +14.95 pts over best static family
- Converged incumbents: heavy at positions 0-2, light at 3-7; 8 switches total; regime-change adaptation verified; fail-closed verified
- Test rail 10/10 GREEN twice: (a) plain rail pre-restructure, (b) repo-convention unittest (python3 tests/test_specrouter.py, 0.813s, OK)

## 4. ESTATE WIRING (propose-only, NO merge)

- Branch ouroboros/lap179-specrouter (from main), commits b45a60dc (specrouter.py), e13565fd (tests+bench), 4c4e6f50 (docs), this receipt commit (receipts/LAP179/)
- PR #21 DRAFT propose-only: https://github.com/szl-holdings/szl-specdecode/pull/21
- Repo conventions absorbed: SPDX headers, unittest style, src/szl_specdecode package layout (verified against tests/test_adaptive.py)

## 5. PROBES + DISCLOSURES (fail-closed honored)

- GH API rate limit RESET: remaining 4617/5000
- Blackwell box partition OVER: tailscale pong forever-home (100.113.110.60) 12ms; NO fires this lap
- Wave-logs publish BLOCKED this lap from both reachable rails, DISCLOSED: HF connector credential is read-only on SZLHOLDINGS/wave-logs (direct write Forbidden, branch create_pr Authorization error); device HF-token path (proven LAP177/178) unreachable because the dc_e8b5 connectors gateway wedged (200/60s shared window saturation; all dc calls return status-running). Receipt set published DURABLY on the PR branch instead (real URLs); wave-logs mirror PENDING owner/sibling when the device rail recovers
- Device rail events disclosed: verify script self-copy bug (shutil SameFileError) caught by rc=1 and fixed; device copies of all 4 artifacts retained at C:/Users/steph/szl-work/lap179/; device-side test re-run UNVERIFIED, disclosed
- Sandbox native env reset mid-lap: local scratch wiped once, disclosed; all artifacts re-authored from in-context source and re-verified 10/10 + bench before push; branch files pushed from the same strings that tested green (content equality = verification)
- PS trap recorded for siblings: $env: in PS command strings is stripped by the transport; use cmd /c set instead

## 6. MARKERS

LAP179_CLOSED; WEB_HARVEST_SPECDECODE_RECEIPTS_MCP_ROUTER; UNDREAMED_GAP_WIRED_SPECROUTER; ADAPTIVE_PLUS_14_95PTS; TESTS_10_OF_10_TWICE; PR21_PROPOSE_ONLY_DRAFT; COMMITS_B45A60DC_E13565FD_4C4E6F50; AIR_SPICE_RECEIPT_ALIGNMENT; GH_RATELIMIT_RESET; BOX_PARTITION_OVER_PONG_12MS; WAVELOGS_PUBLISH_BLOCKED_DISCLOSED_PR_BRANCH_FALLBACK; DC_GATEWAY_WEDGED_DISCLOSED; ENV_RESET_DISCLOSED; ZERO_FIRES; NO_MERGE; NO_SPEND; NO_GATE_CHANGES; NO_SECRETS.
