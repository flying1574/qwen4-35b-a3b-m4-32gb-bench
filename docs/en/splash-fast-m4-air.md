# Splash-fast: the M4 Air runtime for Plan A

> 中文版：[Splash-fast：方案 A 的 M4 Air 运行时](../zh-CN/splash-fast-m4-air.md)

## 1. What it is

**Splash-fast** is an independently versioned runtime (not an official upstream build):

- Repository: <https://github.com/flying1574/splash-fast>
- Long-lived branches: `main` / `m4-air-qwen4` (`m4-air-qwen4-1.9.2` keeps the 1.9.2 / 1.1.2 build; `1.1.3` builds on `main` from 1.1.2 plus PM1; `1.1.4` merges upstream 1.9.3 on `main`; `1.1.5` adds PR #1633 on `main`; `m4-air-qwen4-1.9.1` keeps the 1.9.1 candidate build)
- Current release: `1.1.5` (based on `1.1.4` / upstream Splash 1.9.3 + PR #1633 chained MoE; keeps PM1 copy drafting, M4 Air tuning, default-off ANE GDN prefill and Glimmer/Pixtral support; `1.1.4` / `1.1.3` / `1.1.2` / `1.1.1` / `1.0.1` remain as fallbacks)
- Release page: <https://github.com/flying1574/splash-fast/releases/tag/1.1.5>
- Archive: `splash-1.1.5-arm64-macos26.tar.gz`
- SHA-256: `dc9b2de08936c9da08a5d33e201489199c2f93ac51f361638c2e1a314206f623`
- Commit: `398b12f8`
- Previous release `1.1.4`: SHA-256 `9e15f83d8c25174d5a66255de231dd0eba7487707db76b1e7151bd5039a8bf70`, commit `126659a7`
- Previous release `1.1.3`: SHA-256 `316fafa132795b3c2fdcc152a201ecbf7c4a6ebb57cd795a2d5104abad83c2ec`, commit `36199691469023460a37e29ff62ce2baaab288e9`
- Previous release `1.1.2`: SHA-256 `17215736c65d27a3e1d53ff831e52145b0745a44287cd89728640ffaa496a06c`, commit `5046e746c664ef0f4cae9133ae08be2e7f052ed1`
- `1.1.1`: SHA-256 `e468d7cd0779426be9ce3e4a0d023b17a8ea7e0dba5b240b3c9774fa59429be6`, commit `99bfc29285bac68624ab14d31dc36ece25be942b`
- Older release `1.0.1`: SHA-256 `5887d23d7d061583cb567b552cd66d9d8e90ab449ddf8b6646b34016981ee3de`, commit `c4bfd343885eae8706440aeaa1c071005ab63e1d`
- Version map: <https://github.com/flying1574/splash-fast/blob/main/VERSIONS.md>

The changes below were staged as legacy `1.8.2-m4air.1`–`.4` builds and are all included in `1.0.0` with unchanged engine code. It contains:

1. Upstream **Splash 1.8.2** (`dc47951c`);
2. Everything from `1.8.2-m4air.1`: open upstream PR [#1233](https://github.com/incoai/splash/pull/1233) (per-part block lists for Qwen4 QSA sparse prefill, commit `aabfb326`) + local M4 Air profiling/A/B hooks (default off);
3. Eight additional open upstream optimization PRs in `1.8.2-m4air.2`:
   - [#1307](https://github.com/incoai/splash/pull/1307) (rebased onto `#1233`): precompute sparse attention block base pointers, vectorize NVFP4 block expansion, and step 8 blocks (32 tokens) for GQA-8;
   - [#1245](https://github.com/incoai/splash/pull/1245): fast-path single-split attention reduce and stage split sums in threadgroup memory;
   - [#1246](https://github.com/incoai/splash/pull/1246): process two state rows per lane in GDN prefill scan (halving shared memory);
   - [#1200](https://github.com/incoai/splash/pull/1200): vectorize greedy `argmax_shard` with 16-byte `float4` loads;
   - [#1257](https://github.com/incoai/splash/pull/1257): stage prefill PLE rows in a host step off the engine loop;
   - [#1224](https://github.com/incoai/splash/pull/1224): reuse transient target space for draft context during prefill (+11 resident routed expert slots on this 32 GB M4 Air: 9,142 → 9,153 of 10,240);
   - [#1269](https://github.com/incoai/splash/pull/1269): claim SSD reader tasks in chunks of 8 for small-task batches;
   - [#1215](https://github.com/incoai/splash/pull/1215) low-risk subset (`b2ce379a` / `ee9d386b` / `e6015928`): keep cached chat tokens packed as `uint32`, index long restored prompts in parallel across independent lanes, and reduce token scans on long restores;
4. Three decode-focused upstream changes added in `1.8.2-m4air.3`:
   - `ceb56d0e`: cap streamed `ExpertStore` staging at 64 places (instead of `32 * experts_per_tok = 256` on Qwen4-35B-A3B) plus `retireAhead()` reclamation, freeing **495 MiB** (660 → 165 MiB) directly into resident routed expert slots (**9,153 → 9,417 / 10,240**, 89.4% → 92.0%);
   - [#1308](https://github.com/incoai/splash/pull/1308): fuse multi-segment FP32 GGUF decode projections (`_f32` variants of `gguf_decode_sg_fused_l*`, `gguf_column_fused`, `gguf_matrix_fused_m*`), merging DFlash2 draft LM head segments into one dispatch;
   - `c9ada268`: inline `BufferList` bindings in `LinearGguf` to eliminate per-projection heap allocations.
5. The long-context QSA slice of upstream PR [#1333](https://github.com/incoai/splash/pull/1333), added in `1.8.2-m4air.4`:
   - 64-row block-indexer prefill scoring: each staged block key is reused across 64 queries instead of 8, with multi-step `scoreGroups` for prefill and verify-tree scoring;
   - 12-bit two-pass radix top-k: each score row is read twice instead of three times, with `uint32` block IDs through 256K (65,536 blocks);
   - streamed PLE scratch reuse (`carried=false`) and the M4 10-core staged K-split guard.
   - Not included: the PR's fine-row (17–192 row) staged decode projections and the 64-lane concurrency stack (`#1331/#1332/#1334/#1335`); single-request DFlash2 decode verifies at most 8 rows and does not use those paths.

The archive is an arm64 macOS 26 runtime bundle (embedded Python, launcher, engine and Metal libraries), **not model weights**, and not a Homebrew bottle.

## 2. Why Plan A uses it

| Reason | Evidence |
|---|---|
| Directly targets the bottleneck | With QAT 5.2-bit + NVFP4 KV + RadixArk DFlash2, PR #1233 cuts 32K/64K cold prefill TTFT by about 5–6% on this M4 Air |
| No model, KV or draft change | Only the Splash engine changes; QAT 5.2-bit, DFlash2, 128K, 24G and NVFP4 flags stay the same |
| Easy rollback | Official Homebrew 1.8.2 stays installed; `SPLASH_PROFILE=stock` switches back immediately |
| Upstream PR still open | Splash-fast pins a validated patch so daily use does not depend on an unreleased upstream merge |
| Not a permanent replacement | Upstream has shipped 1.9.0 (with PR #1233). On this M4 Air, official and Splash-fast show no measurable difference at the same thermal state (section 3.4); Splash-fast stays only to avoid rebuilding the 23G cache, and the next 1.9.x will be compared again |

## 3. M4 Air result: PR #1233 A/B

Baseline was official Splash 1.8.2; candidate was the PR #1233 core in `1.8.2-m4air.1`. Both used Plan A settings (QAT 5.2-bit, 128K, 24G, NVFP4, RadixArk DFlash2, 512 output), ABBA order, two cold/hot rounds per arm:

| Input | Official 1.8.2 cold TTFT (two rounds) | PR #1233 cold TTFT (two rounds) | Cold prefill: baseline → candidate | Cold TTFT change |
|---|---:|---:|---:|---:|
| 32K | 96.94 s (88.26 / 105.63) | 91.94 s (89.69 / 94.20) | 343 → 359 tok/s (+4.7%) | **−5.2%** |
| 64K | 203.46 s (189.47 / 217.45) | 191.52 s (187.76 / 195.28) | 325.5 → 344.5 tok/s (+5.8%) | **−5.9%** |

- Hot TTFT stayed at about 0.18–0.37 s on both arms.
- Hot decode means: 32K 46.65 → 51.65 tok/s, 64K 41.85 → 42.55 tok/s. Acceptance ranged 0.341–0.679 in this run; decode differences are driven by that noise, not attributed to the PR.
- Both arms had the same `loaded_model_layout_sha256`; memory pressure was normal, swap stayed at 276.31 MB, thermal state moved `nominal → fair`.
- **Limits:** only two rounds per arm on a fanless Air with significant cold-prefill drift. The PR changes a small amount of BF16 rounding; upstream scalar reference/oracle checks pass, but this run did not include a full Coding/IAM/tool-call regression. Treat it as initial evidence for the 5–6% trend, not a permanent quality certification.

Raw data: `results/plan-a-pr1233-ab.tsv`

### 3.1 M4 Air result: `1.8.2-m4air.2` vs `1.8.2-m4air.1` (2026-12-19)

Stacking the eight PRs above onto `1.8.2-m4air.1`, tested with Plan A settings (128K, 24G, NVFP4, RadixArk DFlash2, 512 output, identical prompts per round/size) in ABBA order (`m4air.1 r1 → m4air.2 r1 → m4air.2 r2 → m4air.1 r2`, measured on code-identical `1.8.2-m4air.2-rc1`):

| Prompt (tokens) | Kind | `m4air.1` TTFT | `m4air.2` TTFT | TTFT change | `m4air.1` ms/cycle | `m4air.2` ms/cycle | Cycle change |
|---|---|---:|---:|---:|---:|---:|---:|
| 8K (7,468) | cold | 20.87 s | **19.70 s** | **−5.6%** | 79.84 ms | **73.72 ms** | **−7.7%** |
| 8K (7,468) | hot | 0.13 s | **0.11 s** | **−15.4%** | 70.54 ms | **65.32 ms** | **−7.4%** |
| 32K (30,233) | cold | 88.50 s | **84.46 s** | **−4.6%** | 73.53 ms | **71.24 ms** | **−3.1%** |
| 32K (30,233) | hot | 0.18 s | 0.18 s | 0.0% | 71.78 ms | **69.06 ms** | **−3.8%** |
| 64K (60,470) | cold | 182.40 s | **178.44 s** | **−2.2%** | 73.73 ms | **72.41 ms** | **−1.8%** |
| 64K (60,470) | hot | 0.17 s | 0.17 s | +3.0% | 73.56 ms | **72.74 ms** | **−1.1%** |

- Across all 12 pairs, mean verify cycle time dropped **73.83 → 70.75 ms (−4.18%)** even though `m4air.2` ran every round in thermal state `fair` while `m4air.1` r1 started cool in `nominal`.
- Memory pressure remained 15–17% free, swap stayed flat at 471.62 MiB, and resident routed experts increased from 9,142 to 9,153 (of 10,240).
- Validation: `check_architecture.py` (36,500/36,500), CPU tests (`model-execution-plans`, `ssd-readers`), M4 GPU `MTL_SHADER_VALIDATION=1` tests (`paged-attention-plan`, `gdn-metal`, `target-sampling`), and 4/4 functional smoke checks (`read_file`, `s3_list_objects`, strict IAM JSON, Go concurrency fix) all passed.

Raw data: `results/plan-a-m4air2-rc1-abba.tsv`

### 3.2 M4 Air result: `1.8.2-m4air.3` vs `1.8.2-m4air.2` (2026-12-19)

Stacking the three decode changes above onto `1.8.2-m4air.2`, tested with Plan A settings (128K, 24G, NVFP4, RadixArk DFlash2, 512 output, temperature 0) in ABBA order (`m4air.2 r1 → m4air.3 r1 → m4air.3 r2 → m4air.2 r2`, measured on code-identical `1.8.2-m4air.3-rc1`):

| Prompt (tokens) | Kind | `m4air.2` TTFT | `m4air.3` TTFT | `m4air.2` ms/cycle | `m4air.3` ms/cycle | Cycle change | Expert SSD reads (`2 → 3`) | Expert read MiB (`2 → 3`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8K (8,076) | cold | 21.65 s | 22.34 s | 69.99 ms | **65.44 ms** | **−6.51%** | 817 → **598** | 4,954 → **3,790** |
| 8K (8,076) | hot | 0.17 s | **0.15 s** | 66.36 ms | **63.62 ms** | **−4.13%** | 214 → **98** | 3,089 → **2,548** |
| 32K (31,892) | cold | 88.41 s | **87.49 s** | 68.31 ms | **64.70 ms** | **−5.28%** | 184 → **99** | 3,466 → **2,415** |
| 32K (31,892) | hot | 0.22 s | **0.19 s** | 66.14 ms | **65.05 ms** | **−1.66%** | 112 → **60** | 3,518 → **2,417** |
| 64K (63,707) | cold | 183.63 s | **181.62 s** | 68.89 ms | **68.75 ms** | **−0.22%** | 102 → **57** | 3,313 → **2,625** |
| 64K (63,707) | hot | 0.28 s | 0.29 s | 68.21 ms | **68.07 ms** | **−0.21%** | 62 → 74 | 3,566 → **2,519** |

- All 6 scenarios improved decode cycle time; overall mean across 12 ABBA pairs dropped **67.99 → 65.94 ms (−3.01%)**, and matched steady-state `fair` thermal rounds (`r2` vs `r2`) dropped **75.11 → 69.65 ms (−7.26%)** with 8K/32K/64K cold TTFT down **−4.6% to −5.8%**.
- End-to-end decode mean rose **39.88 → 41.16 tok/s (+3.23%)**; expert SSD miss reads dropped **−33.9%** (248.5 → 164.2 reads/request) and bytes read dropped **−25.5%** (3.65 → 2.72 GiB/request).
- `memory_pressure=normal` throughout; validation passed `check_architecture.py` (36,500/36,500), CI CPU tests (`model-execution-plans`, `ssd-readers`), local M4 GPU `MTL_SHADER_VALIDATION=1` tests (`expert-store`, `linear-plan`, `lora-projection`, `gdn-metal`, `target-sampling`), and 4/4 functional smoke checks.

Raw data: `results/plan-a-m4air3-rc1-abba.tsv`

### 3.3 M4 Air result: `1.8.2-m4air.4` vs `1.8.2-m4air.3` (2026-12-20)

An end-to-end 32K/64K/128K ABBA run (`results/plan-a-m4air4-rc1-abba.tsv`) did not finish its last `m4air.3` round and was dominated by fanless thermal drift: decode does not depend on this change, yet decode cycle time rose 65 → 77 → 91 → 100 ms in run order. It is kept as a record only.

The version delta was measured with the `attention-sweep` kernel benchmark instead: Qwen4 `q4` shape, real QSA indexer, NVFP4 KV, one 2048-row prefill chunk per full-attention layer, 8 alternating ABBA passes, median of 5 repeats each.

| History | Layer attention total (`.3 → .4`) | Block indexer (`.3 → .4`) | Output digest |
|---|---:|---:|---|
| 32K | 60.8 → 58.4 ms (−3.9%) | 10.2 → 8.0 ms (−21.4%) | identical |
| 64K | 72.0 → 68.0 ms (−5.6%) | 18.6 → 14.4 ms (−22.5%) | identical |
| 128K | 92.8 → 84.5 ms (−9.0%) | 35.3 → 26.9 ms (−23.8%) | identical |
| 256K | 130.2 → 113.2 ms (−13.1%) | 70.2 → 53.4 ms (−23.9%) | identical |

- Decode verify: block indexer −2% to −9%, layer attention −1.2% to −4.6%; digests and block-list lengths are identical on both arms.
- Only the 10 full-attention layers use QSA. Scaling the per-layer savings by layer and chunk count gives an estimated cold TTFT gain of about −0.7 s at 64K (−0.4%), −2.6 s at 128K (−0.6%) and −10.6 s at 256K (−1.1%) `[estimate]`. Decode is unchanged within noise; PLE scratch reuse saves memory, not time.
- Validation: CI build and package (run `50507269929`), local M4 GPU `MTL_SHADER_VALIDATION=1` tests (`qwen4-kernels` including 72-row 4K and 256K / 65,536-block QSA cases, `expert-store`, `linear-plan`, `target-sampling`), and 4/4 functional smoke checks at 256K context.

Raw data: `results/plan-a-m4air4-qsa-sweep.tsv`, `results/plan-a-m4air4-rc1-abba.tsv`

### 3.4 M4 Air result: official 1.9.0 and `1.9.0-m4air.1-rc1` vs `1.8.2-m4air.4` (2026-12-21)

Upstream skipped 1.8.3 and shipped 1.9.0 (41 commits after 1.8.2), which already contains most PRs splash-fast had picked, including #1233 and #1307. A candidate `1.9.0-m4air.1-rc1` was built on it (official 1.9.0 + PR #1308 + M4 profiling hooks, branch `m4-air-qwen4-1.9`) and compared three ways against official 1.9.0 and `1.8.2-m4air.4` (now `1.0.0`).

Setup: QAT 5.2-bit, RadixArk DFlash2, NVFP4 KV, 128K, 24G, each build on its own port and temporary cache; 8K/32K/64K (8,329 / 32,998 / 65,916 tokens), 2 cold/hot rounds per build, 512 output, `temperature=0`; order `m4air4 → stock190 → fork190 → fork190 → stock190 → m4air4`. All 36 requests succeeded.

| Input | Metric | m4air.4 | Official 1.9.0 | 1.9.0-m4air.1 |
|---|---|---:|---:|---:|
| 8K | Cold TTFT | 28.91 s | 29.36 s | 29.04 s |
| 8K | Cold / hot decode (tok/s) | 43.9 / 41.2 | 40.9 / 37.5 | 37.5 / 42.0 |
| 32K | Cold TTFT | 114.06 s | 111.25 s | 109.44 s |
| 32K | Cold / hot decode (tok/s) | 33.6 / 35.7 | 35.0 / 32.1 | 39.4 / 33.0 |
| 64K | Cold TTFT | 242.24 s | 224.90 s | 220.75 s |
| 64K | Cold / hot decode (tok/s) | 34.4 / 32.6 | 31.1 / 31.4 | 34.1 / 32.3 |
| All | Verify cycle (all rows / `fair` rows only) | 86.66 / 90.21 ms | 90.03 / 90.03 ms | 90.48 / 90.48 ms |

- Verify cycle = (total − TTFT) / (completion − accepted), which removes DFlash2 acceptance swings. The lower all-row mean for m4air.4 comes from its first-round 8K cold/hot rows running at `nominal` (73.0 / 64.8 ms); restricted to rows at `fair`, the three builds measure 90.2 / 90.0 / 90.5 ms, no measurable difference.
- Cold TTFT is dominated by run order and thermal drift: m4air.4's first round measured 102.5 / 224.9 s at 32K/64K, and its second round, run last, rose to 125.6 / 259.6 s, so its mean is not a version difference.
- Memory: 1.9.0 plans memory for concurrent lanes by default, so resident routed experts drop from 9,421 to 9,234 / 10,240 (9,298 with `--max-concurrent-requests 1`); `memory_pressure` stayed normal/warning, system free memory 15–17%, swap 0.74–1.65 GB.
- Other costs: 1.9.0's #1339 RoPE fix bumps the persistent cache format from 2 to 3, so switching rebuilds Plan A's 23G cache; summation order changed, so outputs are not bit-identical to 1.8.2.
- Validation: CI build and package with SHA-256; local M4 GPU `MTL_SHADER_VALIDATION=1` tests `lora-projection`, `linear-plan`, `expert-store`, `gdn-metal`, `target-sampling` and `qwen4-kernels` passed; `paged-attention-plan` timed out twice (1,500 s with validation, 900 s without) with all 682 / 496 completed cases passing; 4/4 functional smoke checks passed (the Go fix was checked statically, as Go is not installed).

Verdict: No-Go. 1.9.0 gives no measurable single-request speedup on this M4 Air, which does not pay for the cache rebuild and fewer resident experts; Plan A stays on `1.0.0` (same engine code as `1.8.2-m4air.4`). The `1.9.0-m4air.1-rc1` prerelease and branch `m4-air-qwen4-1.9` are kept for a rerun once upstream ships 1.9.x; the test runtimes and caches were deleted.

Raw data: `results/plan-a-190-threeway-abba.tsv`

### 3.5 Official 1.9.1 vs 1.0.0 on Plan B (uncensored GGUF), 2026-12-22

Official Splash 1.9.1 (`4250b866`) and Splash-fast 1.0.0 ran ABBA on Plan B (AtomicChat Uncensored v6 AD-IQ4_XS + Inco DFlash2, 256K, 24G, nvfp4, separate temporary caches): 8K/32K/64K/128K, 2 cold/hot rounds each, 512 output, `temperature=0`.

| Input | Official 1.9.1 cold TTFT / prefill / decode | 1.0.0 cold TTFT / prefill / decode | Official 1.9.1 hot TTFT / decode | 1.0.0 hot TTFT / decode |
|---|---:|---:|---:|---:|
| 8K | **19.45 s / 430 tok/s / 50.6** | 22.06 s / 378 / 50.3 | 0.12 s / 56.0 | 0.14 s / 47.5 |
| 32K | 92.80 s / 364 / 47.3 | 92.26 s / 360 / 44.0 | 0.15 s / 48.0 | 0.15 s / 44.8 |
| 64K | 190.66 s / 350 / 39.9 | 198.76 s / 333 / 39.1 | 0.24 s / 53.0 | 0.24 s / 37.0 |
| 128K | **401.73 s / 330 / 36.4** | 417.32 s / 316 / 36.8 | 0.17 s / 41.0 | 0.18 s / 33.8 |

- 8K cold prefill is the most consistent gain: two-round TTFT 18.43 / 20.48 s vs 21.47 / 22.66 s (median −11.8%, prefill +13.8%); 128K median is −3.7%, while 32K/64K are inside `nominal → fair` thermal drift and are not reliable version gains. Cold decode is close; hot decode medians favor official 1.9.1, but acceptance and thermal states vary widely.
- Restart + 128K near-miss follow-up (same prompt, only the final question changed): official 1.9.1 restored `6 restore points / 7464 KV blocks / 2948 MiB` at startup, but the request reported `KV matched 131,616 tokens past the last state`, `cached_tokens=0`, and did a full prefill (430.52 s); 1.0.0 restored 0 points and also did a full prefill (427.88 s). Neither had a usable state boundary here; true multi-turn message-boundary prefix reuse remains untested.
- This shows a real prefill update from 1.9.1 on Qwen4 GGUF, but Plan A uses QAT MLX weights and a different cache/residency path, so it cannot be extrapolated; 1.9.0 had no measurable single-request gain on Plan A (3.4). Do not switch defaults yet; build a 1.9.1 candidate and retest on Plan A per section 7. Details: [alternatives section 17](alternatives.md); raw rows: `results/plan-b-atomicchat-v6-191-abba.tsv`, `results/plan-b-atomicchat-v6-191-restart-128k.tsv`.

### 3.6 Official 1.9.1 on Plan A and promotion to 1.0.1 (2026-12-22)

1. **`1.9.1-m4air.1-rc1` (official 1.9.1 + PR #1308 + M4 hooks) vs `1.0.0`**: Plan A (QAT 5.2-bit + RadixArk DFlash2 + NVFP4, 256K manual limit, 24G, 8K/32K/64K/128K, 2 cold/hot rounds each, ABBA). Cold TTFT medians: candidate **20.38 / 88.59 / 184.93 / 386.74 s** vs `1.0.0` 23.39 / 98.68 / 203.09 / 416.69 s (**−12.9% / −10.2% / −8.9% / −7.2%**); cold prefill: 410 / 375.5 / 358 / 340.5 vs 357 / 335 / 324.5 / 316 tok/s. 8K cold decode 42.5 vs 51.7 tok/s (acceptance 0.343 vs 0.491), while 32K/64K/128K cold decode was close (42.0 / 41.1 / 36.9 vs 40.3 / 41.5 / 36.8). Raw: `results/plan-a-191-cand-vs-100-abba.tsv`.
2. **rc1 vs official 1.9.1**: same-config ABBA (8/32/64/128, 2 rounds each). Candidate cold TTFT medians 21.81 / 89.03 / 181.62 / 381.94 s vs official 21.59 / 87.23 / 181.22 / 374.83 s (+1.0% / +2.1% / +0.2% / +1.9%, all within fanless thermal drift); candidate cold prefill 1.2–2.9% lower; 128K cold decode 37.1 vs 44.8 tok/s and acceptance 0.357 vs 0.456. Conclusion: PR #1308 gives no prefill gain on Plan A and lowers decode/acceptance. Raw: `results/plan-a-191-official-vs-cand-abba.tsv`.
3. **rc2 (PR #1308 removed, official 1.9.1 + M4 hooks only) vs official 1.9.1**: 128K balanced three-round ABBA (`official r1 → rc2 r1 → rc2 r2 → official r2 → official r3 → rc2 r3`), all 12 requests succeeded. Cold TTFT median **400.38 vs 410.69 s (−2.5%)**, cold prefill 329 vs 321 tok/s, cold decode **35.3 vs 36.3 tok/s**, cold acceptance **0.369 vs 0.363**; differences are inside fanless thermal drift/acceptance variation, with no independent gain. Hot decode median 33.9 vs 42.0 tok/s, but official rounds varied 46.0 / 34.5 / 42.0. Swap stayed at 428 MB; resident routed experts 9,300 / 10,240. Raw: `results/plan-a-191-rc2-128k-3r.tsv`.
4. **Promoted as `1.0.1`**: rc2 was finalized on 2026-12-22 as independent version `1.0.1` (upstream 1.9.1 + M4 hooks, no #1308). The prefill gain over `1.0.0` comes from upstream 1.9.1; versus official 1.9.1 it is equivalent. Costs: persistent cache format v3 needs a rebuild; resident routed experts 9,300 vs 9,368; outputs are not bit-identical to 1.8.2. `1.0.0` remains as `SPLASH_PROFILE=m4air100` fallback. This round measured speed/acceptance only; the 4 functional smoke checks and output-quality regression were not rerun.

### 3.7 Two negative results on 1.0.1: `--expert-file-cache` and PR #1417 (2026-12-23)

Current Plan A configuration: Unsloth `UD-Q4_K_M` + RadixArk DFlash2, 128K context, 24G, `nvfp4`. Both ABBA runs used 8K/32K with two cold/hot rounds per pass (512 output, `temperature=0`), restarting the server with an empty cache for each pass; each cell is the median of 4 samples. Per-pass `/status` decode counter deltas (cycles, GPU time, output tokens) are also reported because they are less noisy than per-request tok/s. `system_pressure=normal` throughout, swap 418 MB, resident routed experts 9,292 / 10,240.

**`--expert-file-cache on/off` (1.0.1 only, order `off → on → on → off`)**

| Metric | off | on |
|---|---:|---:|
| 8K / 32K cold TTFT | 20.09 / 81.89 s | 19.67 / 82.17 s |
| 8K / 32K cold decode | 47.7 / 48.5 tok/s | 47.0 / 47.0 tok/s |
| 8K / 32K hot decode | 56.2 / 54.0 tok/s | 54.7 / 50.8 tok/s |
| Decode GPU time per token (two passes) | 18.78 / 19.73 ms | 20.01 / 19.00 ms |
| Expert decode hit rate | 99.87% | 99.86% |

With the flag off, each pass reads only about 1,500 experts from SSD, so the macOS file cache has nothing to save. Upstream issue #1371 recovers decode with the file cache when many experts stream (24 GB machines); this configuration does not. **The flag is not passed (engine default off).**

**PR #1417 (Apple9 register tile fuses Hyper-Connection)**

Upstream PR #1417 (open, head `45c6b12c`) folds the Hyper-Connection low step and mix of 8–32-row drafted decode into the register tile's dispatches; the author measured −2.1% per cycle on M3 Ultra. This model's `hc_*` projections are single-segment Q8_0 (one layer Q5_K), so they take that path. It cherry-picked cleanly onto 1.0.1 and was packaged as candidate `1.0.2-rc.1` (CI build, SHA-256 `3bd9f37e…d050`).

- Correctness: the PR's own `linear-plan` and `qwen4-kernels` tests pass on this M4 GPU with Metal shader validation on, including the new hyper low/mix table bit-exact checks. This covers the "other Apple9 Mac" validation the author had not done.
- Speed (order `1.0.1 → candidate → candidate → 1.0.1`, 16 requests and 8,192 decode tokens per engine):

| Metric | 1.0.1 | Candidate | Change |
|---|---:|---:|---:|
| GPU time per decode cycle | 70.77 ms | 71.12 ms | +0.5% |
| Tokens per cycle | 3.451 | 3.398 | −1.5% |
| 8K cold decode | 49.8 tok/s | 49.8 tok/s | 0 |
| 32K cold decode | 47.6 tok/s | 45.3 tok/s | −4.8% |
| 8K / 32K cold TTFT | 19.93 / 93.04 s | 19.92 / 92.97 s | 0 |

Per-cycle GPU time drifted between 68.4 and 73.1 ms across the four passes of the same engine (the fanless Air moved from `nominal` to `fair`); +0.5% is inside that drift. The two hot-decode cells move in opposite directions (8K 46.7 vs 60.5, 32K 47.5 vs 41.2 tok/s) and follow DFlash2 acceptance, not the PR. **Verdict: no measurable gain on M4 Air; the candidate was deleted and is not part of Splash-fast.**

**Output is not repeatable under `--verify-rows auto`**

Greedy probe on one 53-token prompt (`temperature=0`):

- Default `--verify-rows auto`: two 1.0.1 runs (ABBA passes 1 and 4) produced different outputs; the two candidate runs matched each other. Per `splash serve --help`, when experts stream, `auto` picks the rows each cycle verifies from measured cycle cost, which lets outputs differ from run to run. A cross-version hash mismatch under `auto` is therefore not evidence that a patch changed numerics.
- `--verify-rows all`: three cold requests per engine (384 tokens); all six outputs are identical, so PR #1417 does not change greedy output.

To compare two versions' outputs, use `VERIFY_ROWS=all`, one request at a time, cold cache. Daily use keeps the default `auto` (faster).

Raw data: `results/plan-a-fast101-expert-file-cache-abba.tsv`, `results/plan-a-fast101-vs-pr1417-rc-abba.tsv`, `results/plan-a-fast101-vs-pr1417-rc-greedy-probe.tsv`.

### 3.8 Prefill time breakdown on 1.0.1 (2026-12-23)

Goal: find how much Prefill time could be saved by moving the attention input projections to the Neural Engine (similar to oMLX PR #6808). Splash's existing ANE Prefill supports dense models only; for MoE models such as Qwen4 the whole Prefill runs on the GPU today.

Method: a profiling-only extension on top of 1.0.1 (branch `m4-air-prefill-census`, not part of any release). `decode-profile --prefill-only` runs one fused cold Prefill, then submits and times every dispatch separately. The new `--prefill-shapes` reads each dispatch's matrix shape K×N from its parameters and groups time by "kernel + K×N". This is what separates the GDN input projection, the output projection and Hyper-Connection, which all use the same kernel (`gguf_prefill_q80_a`). Model directory, draft and `nvfp4` KV match Plan A; no thermal warning before or after, swap 410 MB.

| Part | 8K | 32K |
|---|---:|---:|
| GDN input projection (`attn_qkv_gate`, 2048×12352) | 15.5% | 15.0% |
| QSA q/k/v input projection (2048×9216) | 3.8% | 3.7% |
| Indexer projection (2048×640, 2048×128) | 0.3% | 0.3% |
| **Attention input projections, subtotal** | **19.6%** | **19.0%** |
| Routed expert GEMM (`moe_expert_gguf_m32_gate_up` + `down`) | 39.0% | 37.8% |
| Expert loading `moe_expert_load` | 13.6% | 13.4% |
| Hyper-Connection (low 8192×256 / up 256×8192 / combine) | 9.6% | 9.3% |
| Output projection (4096×2048) | 6.9% | 6.7% |
| QSA sparse attention | 6.0% | 8.5% |
| GDN scan | 2.3% | 2.2% |
| Other | 3.0% | 3.1% |

Shares are of the per-dispatch time: 4,695 dispatches / 23.85 s at 8K, 19,251 / 102.05 s at 32K. The fused run's real GPU time is 17.25 s at 8K and 74.77 s at 32K; the difference is mostly submission overhead of many small dispatches. The attention input projections are large GEMMs (about 31 ms each), where that overhead is negligible, so their share of real time is **27.1% at 8K (4.67 / 17.25 s) and 25.9% at 32K (19.38 / 74.77 s)**.

Conclusions:

- This clears the 20% threshold set beforehand, so the ANE offload route stays open. If the ANE fully hid this part, 8K cold TTFT would drop from 21.2 s to about 16.6 s at best, and 32K from 107 s to about 88 s (estimate, not measured).
- At longer contexts attention itself takes a larger share (6.0% → 8.5%) and the projections a smaller one, so 128K would gain less than 32K.
- Routed expert GEMM plus expert loading is still about 52%, the largest GPU part. Expert loading is 13.6% of Prefill: each 2048-token chunk touches almost all 256 experts, so the ~9% that are not resident are read again for every chunk. That is a separate direction from the ANE.
- Server-side 32K TTFT (107 s) is about 32 s more than the GPU Prefill here (74.8 s). This was not broken down: it may come from the `fair` thermal state during the earlier bench (this run was `nominal`) or from waits outside the GPU. The ANE cannot save that part.

Raw data: `results/plan-a-fast101-prefill-census.tsv`.

Follow-up: M4 ANE measurements and the port design are in [ANE prefill port design](ane-prefill-design.md). The verdict is to proceed in stages; stage 1 is estimated at −9% 8K cold TTFT, and measured −9.8% at 8K and −15.3% at 128K (section 9 of that document). Stage 3 (two-chunk pipeline) measured a further −9.8% at 8K against stage 1, even at 32K and 124K (section 10).

### 3.9 `1.1.1`: same as 1.0.1 with the ANE off (2026-12-24)

`1.1.1` merges the ANE GDN prefill (P1/P3, see [ANE prefill port design](ane-prefill-design.md)) into the `1.0.1` engine, off by default. Before promoting it, Plan A was checked to behave the same as 1.0.1 with the ANE unset, on the candidate `1.1.0-rc.1` (CI build, commit `0cc7bfee`), which has the same engine code:

- **Tests:** the 8 CI-built Metal tests passed on this M4 GPU with shader validation (`ane-projection`, `qwen4-kernels`, `linear-plan`, `lora-projection`, `gdn-metal`, `paged-attention-plan`, `expert-store`, `target-sampling`). `paged-attention-plan` takes about 28 minutes under shader validation.
- **Bit-identical outputs:** under `--verify-rows all`, 1.0.1 and 1.1.0-rc.1 were each started 4 times in `1.0.1 → rc → rc → 1.0.1` order, each time on an empty cache with 3 requests: a ~4.4K-token tool-call turn, a ~29.6K-token multi-chunk cold prefill, and the same request served from the prefix cache. All 24 requests gave identical answers and tool calls (hashes `49ee2dfc…` / `2f10eee3…`).
- **Same memory plan:** resident KV 159,744 tokens and 9,292 / 10,240 resident routed experts in both; 1.1.0-rc.1 reports `ane_gdn.state: off` with no ANE program loaded.
- **Speed ABBA:** `1.0.1 → rc → rc → 1.0.1`, empty cache per pass, 8K and 32K with 2 cold/hot rounds each, default `--verify-rows auto`.

| Metric | 1.0.1 | 1.1.0-rc.1 |
|---|---:|---:|
| Prefill GPU time per pass (passes 1 / 4, passes 2 / 3) | 280.1 / 280.2 s | 278.0 / 278.5 s |
| Decode GPU time per verify cycle | 84.9 / 82.2 ms | 82.6 / 82.5 ms |
| 8K cold TTFT median | 22.2 s | 20.9 s |
| 32K cold TTFT median | 112 s | 115 s |
| Acceptance per pass | 0.513 / 0.499 | 0.568 / 0.561 |

- GPU time differs by under 1%, and cold TTFT moves in opposite directions at 8K and 32K, inside the fanless machine's thermal drift. 1.0.1's 8K was 2–3 s slower in pass 1 and even with the rc in pass 4.
- Decode tok/s was 10–15% higher on the rc this time, but GPU time per cycle is nearly the same; the gap comes from draft acceptance (which varies run to run under `--verify-rows auto`), not from the engine.
- One failed start along the way (`runtime_reserve_exceeded`) came from `MTL_SHADER_VALIDATION=1` left in the environment after the unit tests; the Metal validation layer used extra memory. With it cleared, both 1.0.1 and the rc started normally. The test scripts now unset it before starting the server.
- **Verdict:** with the ANE unset, 1.1.1 is equivalent to 1.0.1, and it is promoted to Plan A's default engine with the ANE off.

Raw data: `results/plan-a-fast111-vs-101-greedy.tsv` (bit-identity, 24 rows), `results/plan-a-fast111-vs-101-abba.tsv` (speed ABBA, 32 rows).

### 3.10 Decode time breakdown on 1.1.1 (2026-12-24)

Purpose: find how much room is left in rewriting the decode GPU kernels, and in particular whether to port inferrax's `quant_simt_q512` (a 4-row SIMD quantized GEMV). The only earlier decode breakdown was on the old QAT 5.2-bit model (section 3 of the [Splash optimization investigation](splash-optimization-investigation.md)); its kernels have since changed, so it does not carry over.

Method: Plan A's model (UD-Q4_K_M + RadixArk DFlash2, `nvfp4` KV), engine 1.1.1, ANE off. `decode-profile --census on --census-cycles 8 --experts on`, B1, 256 output tokens after a cold prefill, one run each at 8K / 32K / 64K; thermal state stayed `nominal` and swap stayed at 310 MB. CI failed twice to get a macOS runner, so `decode-profile` was compiled on this machine (C++ only) against the metallib from the 1.1.1 release package (same SHA); the three census runs used unmodified 1.1.1 code. To separate the matrices behind one kernel, about 30 lines of measurement-only code were added for one extra 8K run that reads K×N from each dispatch's parameters; that split was then applied to each size's kernel times.

**Per verify cycle:**

| Size | Timed cycle median | Captured cycle | Sum of each pipeline alone | Tokens per cycle |
|---|---:|---:|---:|---:|
| 8K | 74.6 ms | 69.6 ms | 62.3 ms | 2.00 |
| 32K | 73.0 ms | 66.3 ms | 63.1 ms | 3.25 |
| 64K | 73.1 ms | 58.1 ms | 52.8 ms | 3.25 |

Each cycle submits a single command, and wall time is within 0.6 ms of GPU time, so CPU scheduling is not the bottleneck.

**Time split (share of the sum of each pipeline alone):**

| Part | 8K | 32K | 64K |
|---|---:|---:|---:|
| GDN input projection (2048×12352, 30) | 15.0% | 14.4% | 17.4% |
| QSA input projection (2048×9216, 10) | 3.8% | 3.7% | 4.4% |
| Target output head (2048×248320) | 8.3% | 8.2% | 10.0% |
| Mixer output projection (4096×2048, 40) | 7.5% | 7.5% | 9.1% |
| Hyper-Connection (8192×256 / 256×8192, 81 each) | 8.4% | 8.3% | 10.1% |
| **Target dense projections (Q8_0)** | **43.0%** | **42.1%** | **51.0%** |
| Routed expert GEMM | 28.9% | 34.2% | 8.7% (too low, see below) |
| Expert load | 7.5% | 2.2% | 9.1% |
| Draft (output head, layers, attention) | 7.4% | 7.5% | 10.1% |
| Other | 13.2% | 14.1% | 21.0% |

**Effective bandwidth (weight bytes read per cycle ÷ kernel time):**

| Part | Read per cycle | 8K | 32K | 64K |
|---|---:|---:|---:|---:|
| All dense Q8_0 (incl. draft head) | 2,359 MiB | 85 GB/s | 86 GB/s | 85 GB/s |
| Target output head | 515 MiB | 105 GB/s | 104 GB/s | 102 GB/s |
| GDN / QSA input projections | 769 / 191 MiB | 86 / 84 GB/s | 89 / 87 GB/s | 88 / 86 GB/s |
| Mixer output projection | 340 MiB | 76 GB/s | 76 GB/s | 74 GB/s |
| Hyper-Connection down / up | 172 / 172 MiB | 66 / 73 GB/s | 66 / 72 GB/s | 65 / 71 GB/s |
| Routed experts gate_up / down | 8K 999 / 610 MiB, 32K 1,116 / 682 MiB | 90 / 100 GB/s | 85 / 92 GB/s | not reliable |

Expert bytes are estimated as distinct experts per layer × 40 layers × bytes per expert; the median distinct experts per layer was 20.9 / 23.3 / 16.0.

Conclusions:

- The largest matrix (target output head) reaches about 104 GB/s, which can be taken as the practical ceiling for this kind of kernel on this machine. If every dense projection reached it, a cycle would save about 5.0–5.5 ms, 7% of the timed cycle. That is the upper bound for rewriting the dense kernels, and most of it is in the small Hyper-Connection and mixer-output matrices.
- The routed experts already run at 85–100 GB/s, leaving even less room. Their time is set by the number of rows verified per cycle: more rows touch more distinct experts and read more bytes.
- inferrax's `quant_simt_q512` is built for at most 4 tokens per call; Splash verifies 3–8 rows per cycle with an 8-row tile. Existing bandwidth is already close to the ceiling, so it is **not ported**.
- What is left is single-digit percent each: the captured cycle at 8K/32K is 3–7 ms longer than the sum of each pipeline alone, which with 1,263 dispatches per cycle may be switching between adjacent kernels (inferred, not measured separately); bringing Hyper-Connection and mixer output near 104 GB/s would save at most about 3 ms; and reading fewer bytes per cycle, since the 515 MiB target head and the 199 MiB draft head are read in full at Q8_0 every cycle. Lower precision changes outputs and needs a quality regression first.

Caveats:

- The 64K routed-expert times are not reliable. When the census replays an indirect grid such as MoE alone it uses only the last visit's routes, so 64K gate_up jumped between 2.4 and 14.2 ms and the computed bandwidth exceeds the physical limit; the table omits it. 8K/32K have the same bias to a smaller degree.
- Expert load is overstated: `decode-profile` starts each run with an empty expert cache that only fills to 66–69%, while a long-running server hits more often (section 3.7 measured a 99.87% decode expert hit rate).
- Tokens per cycle cannot be converted to real tok/s: there were only 4 timed cycles on a synthetic prompt, and acceptance differs from real conversations.
- The per-projection split comes from 8K one-by-one replays, where submission overhead makes small matrices' shares somewhat high.

Raw data: `results/plan-a-fast111-decode-census.tsv`. The measurement code stays local and is not merged into splash-fast.

### 3.11 `1.1.2`: upstream Splash 1.9.2 merged (2026-12-27)

`1.1.2` merges upstream Splash 1.9.2 (`9b9c018a`) into `1.1.1` (the 1.0.1 engine + default-off ANE GDN prefill). Candidate `1.1.2-rc.1` has the same engine code as the final `1.1.2`; see the [1.1.2 release notes](https://github.com/flying1574/splash-fast/blob/main/docs/release-notes/1.1.2.md). Upstream 1.9.2 empties the persistent cache once; `--activations auto` still logs `bf16 throughout for this model on this GPU`.

**Matched-thermal ABBA: `1.1.1` vs `1.1.2-rc.1` (8K/32K, fresh cache per pass, one cold/hot round per pass, order `1.1.1 → rc.1 → rc.1 → 1.1.1`)**

| Input/metric | 1.1.1 passes | 1.1.2-rc.1 passes | Verdict |
|---|---:|---:|---|
| 8K cold TTFT | 19.53 / 22.32 s (mean 20.93) | 21.76 / 21.55 s (mean 21.66) | no stable difference (A1 started `nominal` then `fair`; the rest `fair`) |
| 8K cold prefill | 426 / 373 tok/s | 383 / 386 tok/s | inside thermal drift |
| 32K cold TTFT | 90.34 / 93.55 s (mean 91.95) | 91.23 / 89.67 s (mean 90.45) | inside thermal drift |
| 32K cold prefill | 365 / 353 tok/s | 362 / 368 tok/s | unchanged |
| 8K cold decode | 42.7 / 47.8 tok/s | 42.3 / 47.7 tok/s | tracks acceptance (0.388–0.593 vs 0.558–0.620) |
| 32K cold decode | 45.2 / 40.9 tok/s | 42.5 / 50.5 tok/s | tracks acceptance (0.390–0.515 vs 0.558–0.595) |

Verdict: upstream 1.9.2 gives **no measurable single-request speed gain** on this M4 Air with BF16 prefill; its value here is upstream fixes/features while keeping the ANE. The single-arm three-round absolute figures (8K/32K/64K/128K cold TTFT 18.15 / 76.48 / 159.70 / 358.37 s, cold decode 55.2 / 48.7 / 49.8 / 44.7 tok/s) were measured at the cooler `nominal` state for 8K/32K; the historical 1.0.1 data was `fair` from 8K onward, so that difference is not a version gain.

- Memory: resident routed experts 9,460 / 10,240 (92%) at 128K context and 9,407 / 10,240 (91%) at 256K; PLE 10,986 MiB on SSD; request pressure 14–18%, swap ~215 MiB.
- ANE (`1.1.2-rc.1`, one 8K cold request per mode): off 17.68 s → P1 16.42 s (−7.1%) → P3 14.51 s (−17.9%); P3 `/status` `ane_gdn` is `state: on`, `pipelined: true`, all commands pipelined, 0 reruns; off by default.
- 128K input: all three rounds at the default 128K context were rejected by the input limit (131,651 > 131,071 tokens) and dropped from the 8/32/64 TSV; rerun with 256K context succeeded (cold TTFT median 358.37 s, `fair` throughout).
- Raw data: `results/plan-a-fast112-vs-111-abba.tsv`, `results/plan-a-fast112-vs-official192-abba.tsv`, `results/plan-a-fast112-unsloth-ud-q4-km-8-32-64k-3r.tsv`, `results/plan-a-fast112-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`, `results/plan-a-fast112-ane-8k-1r.tsv`. Quality/Coding regression was not run.

**Follow-up: official Splash 1.9.2 (`9b9c018a`, `splash-1.9.2-arm64-macos26.tar.gz`, SHA-256 `1fd96f5e...`) vs Splash-fast 1.1.2 (8K/32K, fresh cache per pass, one cold/hot round per pass, order `official → 1.1.2 → 1.1.2 → official`, Plan A settings, 128K context, 24G, nvfp4, RadixArk DFlash2, 512 output, `temperature=0`)**

| Input/metric | Official 1.9.2 passes | Splash-fast 1.1.2 passes | Verdict |
|---|---:|---:|---|
| 8K cold TTFT | 18.61 / 19.61 s (mean 19.11) | 19.36 / 19.69 s (mean 19.53) | ours +2.2%, inside fanless drift |
| 8K cold prefill | 447 / 425 tok/s (mean 436) | 430 / 423 tok/s (mean 426.5) | ours −2.2% |
| 32K cold TTFT | 77.50 / 81.43 s (mean 79.47) | 79.98 / 81.62 s (mean 80.80) | ours +1.7% |
| 32K cold prefill | 426 / 405 tok/s (mean 415.5) | 413 / 404 tok/s (mean 408.5) | ours −1.7% |
| 8K cold decode | 50.4 / 42.9 tok/s (acceptance 0.540 / 0.379) | 50.5 / 45.1 tok/s (acceptance 0.520 / 0.430) | tracks acceptance |
| 32K cold decode | 45.1 / 47.7 tok/s (acceptance 0.402 / 0.491) | 52.1 / 48.5 tok/s (acceptance 0.532 / 0.503) | tracks acceptance |
| 8K hot TTFT | 0.10 / 0.10 s | 0.10 / 0.12 s | unchanged |
| 32K hot TTFT | 0.21 / 0.21 s | 0.21 / 0.21 s | unchanged |

Verdict: Splash-fast 1.1.2 and official Splash 1.9.2 are **equivalent** on this machine's single-request path; cold TTFT/prefill differ by ≤ 2.2%, with official slightly ahead but inside the fanless noise band, and decode differences track DFlash2 acceptance variation. The default-off ANE patches introduce no measurable regression, and upstream 1.9.2 itself adds no single-request speedup. Thermal state was not separately recorded for this run; raw data: `results/plan-a-fast112-vs-official192-abba.tsv`.

### 3.12 `1.1.3`: PM1 copy drafting merged from Sparrow (2026-12-27)

`1.1.3` builds on `1.1.2` (upstream Splash 1.9.2) and ports **PM1 Change-Tracking Copy-Drafting** from [Sparrow](https://github.com/YanTianlong-01/sparrow) (Apache-2.0, commit `cd3529e4`): `LookupIndex` gains a CopyTrack that bridges local edits across a 64-token window and learns repeated substitution rules (`old → new`); `SPLASH_COPY_TRACK=0/1/2`, default 2. **Only PM1 is adopted**: H1 Thin-KV, B3 Prefill↔Decode memory borrowing, Cache-Aware MoE Routing (`SPLASH_CACHE_DELTA`), H2 Persistent Cold Sessions and PM3 Top-K are not included; H2's equivalent is upstream's existing `--persistent-cache`. Attribution is in splash-fast's "References and credits" and `THIRD_PARTY_NOTICES`.

**Same-machine ABBA: pure rename coding task (2980 chars, 6 runs with fresh server/cache, 128K, 24G, nvfp4, RadixArk DFlash2, ANE off, `temperature=0`, `max_tokens=1800`)**

| Configuration | Decode tok/s (3 runs) | Mean | Mean acceptance | Output tokens (3 runs) | Final output |
|---|---:|---:|---:|---:|---|
| `SPLASH_COPY_TRACK=0` | 91.50 / 91.48 / 91.12 | 91.37 | 77.3% | 798 / 798 / 798 (reasoning 105) | 2980 chars, 6/6 identical |
| `SPLASH_COPY_TRACK=2` | 104.95 / 113.68 / 104.78 | 107.80 | 85.7% | 849 / 755 / 849 (reasoning 156 / 62 / 156) | same |

- Mean decode **+18.0%**, median **+14.7%**; the slowest ON run (104.78) still beat the fastest OFF run (91.50) by **+14.5%**; all 6 `finish=stop`, identical output hash (`f886a3c03029…`), `legacyAccountId=0`, `accountId=38`; cold TTFT 3.94–4.07 s.
- Earlier 4-run same-family task (3293 chars): `track=0` 96.91 / 94.81 → `track=2` 110.56 / 120.85 tok/s, mean 95.86 → 115.71 (**+20.7%**), acceptance 78.7% → 92.3%, final output 4/4 identical.
- Generic 8K single-round control: OFF cold TTFT 19.15 s / prefill 435 tok/s / cold decode 56.6 tok/s / acceptance 0.622 / hot decode 60.5; ON 20.16 s / 413 / 56.9 / 0.595 / 61.5; decode +0.5% / +1.7%, no regression; the ~1 s TTFT gap is single-round thermal noise (prefill code unchanged).
- Under `--verify-rows all`, the same configuration repeats identically; OFF/ON final code content matched (3293 chars), while hidden reasoning wording differed at one near-tie (834 vs 874 chars). Under `--verify-rows auto`, hidden reasoning length varies while final output matched.
- Limit: gains are concentrated in high-copy coding edits; another bugfix coding prompt had large reasoning-token variance and only +3.9% decode, inside noise, so this is not a universal gain. No full long-context 8K–128K three-round rerun; the `1.1.2` baseline table still applies.
- Raw data: `results/plan-a-fast113-pm1-rename-6r.tsv`, `results/plan-a-fast113-pm1-rename-abba4.tsv`, `results/plan-a-fast113-pm1-8k-control.tsv`, `results/plan-a-fast113-pm1-exactness.tsv`.

### 3.13 `1.1.4`: upstream Splash 1.9.3 + Glimmer / Pixtral support (2027-01-01)

`1.1.4` builds on `1.1.3` and merges upstream Splash `1.9.3` (`0f6074d4`, 21 commits), keeping PM1, the M4 tuning and the default-off ANE GDN prefill. Six conflicts were resolved (`RuntimeResources.mm`, `Runtime.cpp`, `QwenTarget.cpp`, `Qwen4ExpTarget.cpp`, `dev/native.mk`, `README.md`); `LookupProposals` and the new `AneProjection` merged cleanly. Upstream brings Qwen GDN normalization/decay alignment, expert prefetch, ANE FFN startup fixes, strict tool schemas, Muse Glimmer 1.5 / Pixtral (Mistral 5 Nano) support and encrypted persistent cache. **The persistent cache is rebuilt once on first start; GDN alignment may change greedy output.**

Local M4 Air result (Unsloth UD-Q4_K_XL, RadixArk DFlash2, 128K, 24G, nvfp4, ANE off, one cold/hot round, 512 output, `temperature=0`):

| Input | Cold TTFT | Cold prefill | Cold decode | Cold accept | Hot TTFT | Hot decode |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 19.95 s | 417 tok/s | 49.5 tok/s | 0.584 | 0.10 s | 46.3 tok/s |
| 32K | 86.80 s | 380 tok/s | 36.1 tok/s | 0.386 | 0.24 s | 38.0 tok/s |

- `ANE=p3` 8K single round: cold TTFT **16.90 s**, prefill **493 tok/s**, cold decode **48.2 tok/s**, cold accept 0.536; hot 0.13 s / 54.6 tok/s / 0.567; `/status` `ane_gdn.state=on`, pipelined true, 2 commands, 120 evaluations, 0 reruns.
- Plan B (AtomicChat v6) 1.1.4 smoke: `schema_version=9`, `ane_gdn/ane_ffn=off`, `system_pressure=normal`; short request returned `2`, decode **54.72 tok/s**, accepted 18/48 (short smoke only; no 8K/32K benchmark yet).
- Muse Glimmer 1.5 30B was also tested on the same 1.1.4 runtime (UD-Q4_K_XL + mmproj Q8_0 + BF16 assistant draft): 2K/8K/32K cold decode 15.4 / 12.2 / 10.9 tok/s; see [Glimmer test](glimmer-1.5-test.md). Glimmer is dense 30B and is not comparable to Qwen4 MoE on speed.
- Limitation: single cold/hot round and smoke, not a three-size three-round ABBA; Glimmer/Pixtral code is integrated but no full quality regression yet. Raw data: `results/plan-a-fast114-q4kxl-8-32k-1r.tsv`, `results/plan-a-fast114-ane-p3-8k-1r.tsv`, `results/glimmer-1.5-fast114-2-8-32k-1r.tsv`.

### 3.15 `1.1.5`: upstream PR #1633 Chained MoE (2027-01-01)

`1.1.5` adds upstream open PR [#1633](https://github.com/incoai/splash/pull/1633) (commit `303d981d`; changes `MoE.h`, `MoE.cpp`, `moe.metal`, `moe_gguf.metal` and related tests/golden) on top of `1.1.4`: Chained MoE is used for `MOE_TILES_ALL`, `MOE_TILES_RESIDENT`, and `MOE_TILES_LOADED`, with chained kernels addressing the selected `first..end` range. Candidate `1.1.4-rc.pr1633` CI run `53129359820` passed; final `1.1.5` CI run `53137075444` passed.

On-machine ABBA (1.1.4 vs 1.1.5; Unsloth `UD-Q4_K_XL`, RadixArk DFlash2, 128K/24G/nvfp4, ANE off, 512 output, `temperature=0`; order `1.1.4 → 1.1.5 → 1.1.5 → 1.1.4`, fresh server/cache per pass):

| Case | 1.1.4 mean | 1.1.5 mean | Change |
|---|---:|---:|---:|
| 8K cold decode | 42.20 tok/s | 50.50 tok/s | **+19.7%** |
| 8K hot decode | 52.35 tok/s | 55.70 tok/s | +6.4% |
| 32K cold decode | 43.40 tok/s | 47.10 tok/s | **+8.5%** |
| 32K hot decode | 44.85 tok/s | 38.40 tok/s | −14.4% |
| 64K cold decode | 47.50 tok/s | 50.30 tok/s | **+5.9%** |
| 64K hot decode | 39.40 tok/s | 48.90 tok/s | +24.1% |

- Cold TTFT means: 8K 20.13 → 20.39 s, 32K 82.03 → 84.77 s, 64K 169.43 → 176.62 s (prefill about −1.9% / −3.8% / −4.4%; the two baseline passes alone vary by ~10–20% TTFT, so this is not yet separated from thermal drift).
- Under `--verify-rows all`, the same request produced identical `content` (186 chars) and `reasoning_content` (10 chars) SHA-256 on 1.1.4 and #1633; #1633 does not change outputs.
- Cold requests were positive at all three sizes; hot 32K was lower together with lower acceptance (0.415 vs 0.464). This is a one-round-per-size ABBA; treat hot 32K and prefill as noisy, not definitive.
- Raw data: `results/plan-a-fast114-vs-pr1633-abba.tsv`.

### 3.16 1.1.4/1.1.5 decode census and next-candidate review (2027-01-01)

Decode census was rerun on **Splash-fast 1.1.4 + Unsloth UD-Q4_K_XL + RadixArk DFlash2 + nvfp4** (B1, 256 cycles, 8 census cycles, fp32 state, ANE off) to replace the old QAT/1.1.1 bandwidth estimates:

| Input | Prefill | Cycle median | Captured cycle | Pipeline alone sum | Tokens/cycle | ms/token |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 18.996 s | 73.98 ms | 71.39 ms | 71.76 ms | 2.48 | 29.95 |
| 32K | 93.027 s | 87.80 ms | 84.07 ms | 97.67 ms | 2.72 | 33.26 |
| 64K | 232.184 s | 94.27 ms | 79.07 ms | 88.11 ms | 2.54 | 40.57 |

Main kernels (ms per cycle):

| Kernel | 8K | 32K | 64K |
|---|---:|---:|---:|
| `gguf_decode_sg_q80_l1` | 18.79 | 19.65 | 20.91 |
| `gguf_decode_sg_q80_l2` | — | 24.02 | 23.26 |
| `gguf_decode_sg_fused_l1` | 12.29 | 12.49 | 12.98 |
| `gguf_decode_sg_fused_l2` | — | 15.11 | 16.23 |
| `moe_expert_gguf_m8_gate_up` | 16.08 | 23.68 | 12.21 |
| `moe_expert_gguf_m8_down` | 10.12 | 16.23 | 9.08 |
| `moe_expert_load` | 1.06 | 6.35 | 11.50 |
| `gguf_decode_sg_af4g64_l1` | 2.56 | 3.04 | 3.22 |
| `attention_nvfp4_sparse_kv2_g8_vt` | 1.93 | 2.83 | 3.08 |

- Expert residency: 8K 8,018/10,240, 32K 8,336/10,240, 64K 8,521/10,240; about 6.4–6.8 non-resident experts per cycle, reading 26–31 MiB.
- MoE `gate_up + down` costs **26.2 / 39.9 / 21.3 ms** at 8K/32K/64K; `moe_expert_load` costs **1.06 / 6.35 / 11.50 ms**. Dense `gguf_decode_sg_*` is still the largest single block; do not optimize only GEMV or look only at TPS.
- Draft ABBA (same 1.1.4 + UD-Q4_K_XL, RadixArk vs Inco, 8K/32K/64K one cold/hot round each): mean cold decode RadixArk/Inco was 8K 35.95/35.35, 32K 33.00/30.15, 64K 39.75/34.65 tok/s; Inco cold TTFT was 4–18% slower. Per-pass acceptance varies substantially, but there is no evidence to replace RadixArk; RadixArk remains the default. Raw data: `results/plan-a-fast114-draft-abba.tsv`.
- **Next candidates** (none changes the current default):
  1. **PR #1617 (Vectorized GGUF Repack + Coalesced Expert Load)**: 786-line diff, only `runtime/metal/kernels/shared/gguf_repack.metal`; `git apply --check` passes cleanly on current 1.1.5 — lowest-risk next step. Focus on 8K/32K/64K cold Prefill rather than repack kernel time; if `moe_expert_load` is already hidden behind GPU work, end-to-end gain will be small. (Tested later in section 3.17; not promoted.)
  2. **PR #1539 / #1607 (ANE MoE prompt read / dynamic ANE mixer share)**: ~6,524 / 8,623-line diffs; both fail `git apply --check` at `Makefile` on current tree and need manual rebase; M4 Air has one 16-core ANE and cannot reuse M3 Ultra dual-ANE 21–22% claims; wait until after #1617 and keep default-off ANE GDN P3.
  3. **PR #1595 (Speculative Expert Dropping)**: 944-line diff, applies cleanly, but opt-in approximate optimization that drops low-weight experts on speculative verify rows and does not guarantee equivalence; quality experiment only, not default.
  4. **inferd GG_LIVE / GG_NOGATHER / 2048-row Prefill chunk**: design reference; needs MoE gather/GEMM changes, lower priority than #1617; later test chunk 2048/3072/4096 for Prefill and p99 Decode.
  5. **QDA-Qwen4-35B-A3B-Q4-GGUF**: ~36.2 GB quality-control model; author LiveCodeBench numbers not validated natively on M4 Metal; do not replace UD-Q4_K_XL yet.

### 3.17 Follow-up PR validation on 1.1.5 (2027-01-02): #1617 / #1693 / #1627 / #1684 show no stable gain; #1609 cancelled

Four upstream candidates were built and tested on Splash-fast 1.1.5 without changing the Plan A/B default engine, model or launcher. Common configuration: Unsloth UD-Q4_K_XL, RadixArk DFlash2, 128K, 24G, nvfp4, ANE off, 512 output, `temperature=0`; ABBA order `1.1.5 → candidate → candidate → 1.1.5`, fresh server and cache per pass, one cold/hot round at 8K/32K/64K.

| Candidate | Change | 8K cold TTFT | 32K cold TTFT | 64K cold TTFT | Cold decode change (8K / 32K / 64K) | Verdict |
|---|---|---:|---:|---:|---:|---|
| PR #1617 | Vectorized GGUF Repack + Coalesced Expert Load | +0.9% | +3.7% | +4.3% | +7.9% / −0.8% / +9.9% | No-Go; mean Prefill was 2.1–5.0% slower and decode differences sat in acceptance noise |
| PR #1693 (includes #1690) | stacked scheduler change | +12.8% | +11.9% | +3.4% | −3.6% / −6.7% / +6.7% | No-Go; 8K/32K cold TTFT and decode both worse, 64K not significant |
| PR #1627 | required manual rebase (conflict with #1633 at `moe_gguf.metal:646`) | +4.0% | +3.7% | +7.4% | −12.0% / +3.6% / −17.0% | No-Go; 64K cold TTFT 7.4% slower and cold decode 17% lower; 8K cold decode also 12% lower |
| PR #1684 | ExpertStore scheduling | +21.4% | +12.6% | +0.3% | −7.9% / −9.4% / +5.1% | No-Go; 8K/32K slower even in the hot baseline comparison, 64K cold TTFT flat |

- Raw data: `results/plan-a-fast115-vs-pr1617-abba.tsv`, `plan-a-fast115-vs-pr1693-abba.tsv`, `plan-a-fast115-vs-pr1627-abba.tsv`, `plan-a-fast115-vs-pr1684-abba.tsv` (each includes `pass` and `engine` columns).
- Fanless thermal drift remains large: for #1684, 8K cold TTFT was 18.77 → 22.26 s across the two baseline passes and 24.28 / 25.53 s across the two candidate passes, while 64K stayed flat at 187–189 s. These negative results therefore **do not prove every candidate caused a real regression**; what is established is **no reproducible positive gain**, so none is promoted.
- All four candidates matched 1.1.5's `content` / `reasoning_content` SHA-256 on a short request under `--verify-rows all`; correctness alone does not meet the performance bar.
- Candidate engines, branches and tags for #1617, #1627 and #1684 were deleted; #1693 was not promoted. The current default remains 1.1.5 and these small patches are not being added.
- **PR #1609 (Muse Glimmer 1.5 30B `--ane-layers`) cancelled**: it is based on upstream 1.9.2, touches 170 files (+20,057/−2,889) and has 46 conflicts against 1.1.5. A standalone 1.9.2 + PR evaluation was planned, but the Glimmer direction was stopped by user decision; no `--ane-layers` files were generated, no measurements exist, and the evaluation branch/tag were deleted. Muse Glimmer is no longer a candidate.
- Remaining candidates: #1539 / #1607 still need manual rebasing and M4 Air has a single 16-core ANE; #1595 is an opt-in approximate optimization; inferd's GG_LIVE / GG_NOGATHER and the QDA model remain research items and are not part of 1.1.5.

## 4. Prefix-cache practice

Splash already has `--persistent-cache` and `--cached-states exact`; no code change is needed. With a ~35.8K prompt, a fixed prefix and different suffixes, using an isolated cache:

| Case | Prompt | Cached | TTFT |
|---|---:|---:|---:|
| Cold unique request | 35,804 | 0 | 119.73 s |
| Same prefix + new suffix B | 35,800 | 32,768 | 10.89 s |
| Same prefix + new suffix C | 35,797 | 35,744 | 0.67 s |
| Change first character, same suffix | 35,800 | 0 | 119.79 s |
| Exact repeat of first request | 35,804 | 35,776 | 0.29 s |

Takeaways:

- The prefix must match from the first token; changing the beginning makes cache hits drop to zero.
- The first reuse may hit only a checkpoint near 32K; after the next request warms the state, it hits 35.7K and TTFT falls below one second.
- For daily agents, keep the System Prompt, tool definitions, project rules and history first; put the current task, timestamps and session IDs last.

Raw data: `results/plan-a-prefix-cache-practice.tsv`

## 5. Negative result: `--activations auto`

Upstream [issue #1249](https://github.com/incoai/splash/issues/1249) reports a 15–24% cold-prefill gain from `--activations auto` on M5 Pro. On this M4 Air (GPU family 9, 10 cores) it has no effect; the startup log states:

```text
activations auto, bf16 throughout for this model on this GPU
```

ABBA tests (8K/32K, two cold/hot rounds each) showed no systematic difference from `--activations bf16`; variation was within fanless run noise. The INT8 prefill path of `auto` targets M5-and-later (Apple10/11) matrix units, so M4 falls back to BF16. **The daily launcher does not set this flag and stays on BF16.**

Raw data: `results/plan-a-activations-auto.tsv`

## 6. Daily use and fallback

In the local `localai` directory:

```bash
# Default: 1.1.5 with the ANE off (1.1.4 / upstream Splash 1.9.3 + PM1 copy drafting + PR #1633 chained MoE; SPLASH_COPY_TRACK defaults to 2)
./scripts/start-A.sh

# Turn on the ANE GDN prefill (available since 1.1.1): p3 = pipelined across chunks (8K cold TTFT about −12%, 32K about −20%), p1 = serial
# Cost: resident KV about 159,744 → 114,688 tokens; it is active only when /status shows ane_gdn.state: on
ANE=p3 ./scripts/start-A.sh
ANE=p1 ./scripts/start-A.sh

# Fall back to 1.1.4, 1.1.3, 1.1.2, 1.1.1, 1.0.1, 1.0.0 (old 1.8.2 baseline) and older 1.8.2-m4air.3/.2/.1
SPLASH_PROFILE=m4air114 ./scripts/start-A.sh
SPLASH_PROFILE=m4air113 ./scripts/start-A.sh
SPLASH_PROFILE=m4air112 ./scripts/start-A.sh
SPLASH_PROFILE=m4air111 ./scripts/start-A.sh
SPLASH_PROFILE=m4air101 ./scripts/start-A.sh
SPLASH_PROFILE=m4air100 ./scripts/start-A.sh
SPLASH_PROFILE=m4air3 ./scripts/start-A.sh
SPLASH_PROFILE=m4air2 ./scripts/start-A.sh
SPLASH_PROFILE=m4air1 ./scripts/start-A.sh

# Fallback to official Homebrew 1.8.2 (install with brew first if needed)
SPLASH_PROFILE=stock ./scripts/start-A.sh

# Inspect resolved config
./scripts/start-A.sh --print-config

# Diagnostics only: pin verify rows when comparing two builds' outputs bit for bit (do not set for daily use)
VERIFY_ROWS=all ./scripts/start-A.sh
```

`EXPERT_FILE_CACHE`, `VERIFY_ROWS`, `PLE_MEMORY`, `PLE_FILE_CACHE`, `STATE_FORMAT` and `MAX_CONC` are optional environment variables; when unset the launcher passes no flag and the engine default applies. None gave a stable gain on this machine (section 3.7 and Plan A section 6), so leave them unset for daily use.

The public repository's `scripts/start-plan-a.sh` supports the same profiles (`m4air`, `m4air113`, `m4air112`, `m4air111`, `m4air101`, `m4air100`, `m4air3`, `m4air2`, `m4air1`, `stock`; `1.1.4` falls back via `m4air114`) and `ANE=off|p1|p3`. Download and extract the release into `engines/splash-1.1.5/` first:

```bash
VER=1.1.5
DL=splash-$VER-arm64-macos26.tar.gz
mkdir -p engines/splash-$VER
curl -fL -o "/tmp/$DL" "https://github.com/flying1574/splash-fast/releases/download/$VER/$DL"
curl -fL -o "/tmp/$DL.sha256" "https://github.com/flying1574/splash-fast/releases/download/$VER/$DL.sha256"
test "$(tr -d '[:space:]' < "/tmp/$DL.sha256")" = "$(shasum -a 256 "/tmp/$DL" | awk '{print $1}')"
tar -xzf "/tmp/$DL" -C engines/splash-$VER --strip-components=1
```

## 7. Promotion / retirement criteria

Keep Splash-fast only while:

- 32K/64K cold TTFT stays at least ~3–5% faster than official;
- decode, acceptance, memory pressure and stability do not regress;
- tool calls, IAM JSON, Go fixes and real coding tasks pass regression;
- no new crash or long-context reliability issue appears.

The Plan A verification on 2026-12-22 (section 3.6) is complete: the 1.9.1 candidate was about −8.9% / −7.2% cold TTFT at 64K/128K versus `1.0.0`, but had no independent gain over official 1.9.1; after removing PR #1308 it was promoted as **`1.0.1`**. Rules going forward:

1. `1.1.5` is the Plan A daily default (`SPLASH_PROFILE=m4air`, ANE off, PM1 copy drafting on by default); `1.1.4` falls back via `m4air114`, `1.1.3` remains as `m4air113` fallback, `1.1.2` as `m4air112` fallback, `1.1.1` as `m4air111`, `1.0.1` as `m4air101` and `1.0.0` as `m4air100`; legacy `1.8.2-m4air.3/.2/.1` and official 1.8.2 remain available.
2. The ANE becomes the default only after about a week of daily use with `ANE=p3` without a bracket-only answer or an ANE rerun; then `start-A.sh`'s default changes and is recorded here.
3. Any future upstream version (later 1.9.x) must pass same-thermal ABBA on this machine (32K/64K/128K, recording cache rebuild, experts, decode, acceptance and memory pressure); promote only if cold TTFT is stably 3–5% faster with no regression.
4. 1.1.5 is a one-round ABBA; before relying on it daily, run the tool-call / IAM JSON / Go-fix / real coding regression and verify the first encrypted persistent-cache rebuild under 1.9.3.
5. Prefer focused microbenchmarks (for example choosing MoE prefill `m64/m128` tiles by rows per expert) instead of switching engines only because upstream bumps a version number.
