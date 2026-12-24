# Plan A / Splash optimization investigation (2026-12-17)

This is an evidence log from profiling and tuning on the MacBook Air M4 32 GB.
It records **what was tested, what failed, and what was deliberately left unchanged**.
No speed patch from this investigation was kept; Plan A's files and runtime configuration are unchanged.

Companion engine-side notes on the Splash fork branch `local/m4-air-tuning`:

- <https://github.com/flying1574/splash/blob/local/m4-air-tuning/docs/local-m4-air.md>
- <https://github.com/flying1574/splash/blob/local/m4-air-tuning/docs/local-m4-decode-profile.md>
- <https://github.com/flying1574/splash/blob/local/m4-air-tuning/docs/local-m4-decode-census.md>

## 1. Test setup

- Device: MacBook Air M4, 32 GB unified memory, 10-core CPU / 10-core GPU, fanless.
- Stack: Plan A — QAT 5.2-bit MLX + Splash 1.8.2 + RadixArk DFlash2, `nvfp4` KV, 24 GiB engine budget, 256K manual context for long runs.
- Tools: Splash `/status` counters, 0.5 s polling, `sample` stacks of engine threads, a local `decode-profile` build (`--census on`), and 512-token `temperature=0` requests.
- There is no Xcode/Metal System Trace or GPU hardware counter access on this laptop. Occupancy statements below are proxies, not hardware measurements.

## 2. Whole-engine profile (8K / 32K / 64K)

Conditions: Plan A, one cold and one hot request per size, 512 output tokens, 4-cycle decode profile.

| Metric | 8K | 32K | 64K |
|---|---:|---:|---:|
| Cold TTFT | 19.55 s | 84.80 s | 180.83 s |
| Cold decode | 53.9 tok/s | 49.1 tok/s | 52.8 tok/s |
| Hot TTFT / decode | 0.09 s / 54.3 | 0.24 s / 52.1 | 0.16 s / 41.4 |
| DFlash accept rate (cold / hot) | 0.557 / 0.563 | 0.473 / 0.511 | 0.556 / 0.378 |
| Prefill GPU busy (`gpu/wall`) | 99.84% | 99.90% | 99.92% |
| Decode GPU busy (`gpu/wall`) | 100.44% | 100.44% | 100.46% |
| Engine CPU (prefill) | 0.08 cores | 0.05 cores | 0.04 cores |
| Engine CPU (decode) | 0.94 cores | 0.97 cores | 0.98 cores |
| Server CPU (decode) | ~0.01 cores | ~0.01 cores | ~0.01 cores |
| Decode `decode_gap_causes` | all 0 | all 0 | all 0 |
| PLE decode synchronous `stage_ms` total | 0.22 s | 0.30 s | 0.33 s |
| Streamed expert decode read (cold+hot) | 5.22 GB | 6.10 GB | 6.92 GB |
| Expert decode hit rate | 99.44% | 99.60% | 99.69% |
| Resident footprint | 22.48 GiB | 22.52 GiB | 22.52 GiB |

Interpretation:

- GPU command execution is effectively 100% busy in both prefill and decode; CPU dispatch/scheduling is not the bottleneck.
- `sample` shows the engine main loop mostly in `poll` and the step runner waiting on `MTLSharedEvent` (`iokit_user_client_trap`), with only background SSD reader threads doing `pread`.
- PLE and streamed-expert SSD activity overlaps GPU work; synchronous gap accounting is zero. PLE is not a useful first target.
- The single 64K hot sample dropped to 0.378 acceptance, which drove its 41.4 tok/s. Later multi-round retesting showed this is part of run-to-run variance, not a stable 64K cliff.

## 3. Per-kernel decode census

> This section is from the old QAT 5.2-bit model. The decode breakdown for the current Plan A (UD-Q4_K_M + 1.1.1) is in [Splash-fast section 3.10](splash-fast-m4-air.md).

`decode-profile` was built locally against CI-compiled `splash.metallib`/`host-step.metallib`; `--census on` captures one cycle's dispatches inside a fused command. Times below are per captured cycle, averaged over the census captures:

| Kernel | 8K | 32K | 64K |
|---|---:|---:|---:|
| `moe_expert_gguf_m8_gate_up` | 9.037 ms | 10.733 ms | 14.003 ms |
| `moe_expert_gguf_m8_down` | 4.471 ms | 5.324 ms | 5.978 ms |
| `moe_expert_load` | 4.644 ms | 11.018 ms | 11.820 ms |
| `gguf_decode_sg_fused_l1` | 8.688 ms | 8.796 ms | 9.465 ms |
| `gguf_decode_sg_af8g64_l1_a_f32` (logits heads) | 7.845 ms | 8.160 ms | 8.221 ms |
| `gguf_decode_sg_af8g64_l1_a` | 4.925 ms | 4.924 ms | 5.370 ms |
| `gguf_decode_sg_af6g64_l1_a` | 3.243 ms | 3.243 ms | 3.643 ms |
| `attention_nvfp4_sparse_halves_kv2_g8_vt` | 1.973 ms | 2.200 ms | 3.179 ms |
| `verify_gdn_fused_table16_vh32_f32` | 1.848 ms | 1.957 ms | 2.680 ms |
| Captured cycle total | 56.69 ms | 42.74 ms | 64.26 ms |

Approximate categories of the captured decode cycle:

| Category | 8K | 32K | 64K |
|---|---:|---:|---:|
| Dense/GGUF linear (excluding fp32 heads) | 38.4% | 32.4% | 30.9% |
| fp32 logits heads | 14.8% | 12.9% | 11.3% |
| MoE expert GEMM (`gate_up` + `down`) | 25.5% | 25.4% | 27.4% |
| MoE expert load | 8.8% | 17.4% | 16.2% |
| Attention/QSA | 4.8% | 4.5% | 5.5% |
| GDN | 3.5% | 3.1% | 3.7% |
| Indexer | 0.5% | 1.2% | 1.6% |
| Draft/DFlash execution | 0.4% | 0.4% | 0.4% |
| PLE/ngram | 0.2% | 0.2% | 0.2% |

Note: profile runs are 4 warm/timed cycles after a fresh load. Expert cache state can move significantly between timed cycles and census captures (for example 32K timed median 168.7 ms vs captured 42.7 ms), so absolute cycle times are not a steady-state official benchmark.

### 8K prefill attribution

- Fused prefill: 19.56 s; separate per-dispatch replay: 25.72 s (~31% replay/command overhead).
- Leading kernels: GGUF prefill `af6g64` 27.1%, MoE `m32_gate_up` 22.1%, `m32_down` 13.8%, expert load 12.0%, sparse attention 6.8%.
- 32K / 64K fused prefill: 91.07 s / 210.21 s. Prefill replay for those sizes was not repeated to avoid doubling long tests.
- Main lever for cold TTFT is also MoE/prefill weight bandwidth, not attention kernels.

## 4. C++/policy sweeps that did not beat defaults

All quick A/B runs were at 8K, 512 output, fresh server per config. Single rounds are noisy on this fanless machine; only changes repeatedly ahead would be kept. None were.

| Configuration | 8K cold decode | 8K hot decode | Outcome |
|---|---:|---:|---|
| default `--verify-rows auto` | 51.6 tok/s | 61.4 tok/s | best reference |
| `--verify-rows all` | 51.1 | 57.4 | no gain |
| fixed verify rows 4 / 5 / 6 / 7 / 8 | 40.9 / 37.4 / 38.5 / 43.5 / 45.1 | 43.8 / 39.5 / 58.5 / 53.9 / 51.4 | no gain |
| DraftSelector shards 2 / 8 / 16 | 57.1 / 44.9 / 38.4 | 58.3 / 42.1 / 40.9 | default is effectively 2; 8/16 worse |
| `--max-concurrent-requests 1` | 41.0 | 50.2 | no gain |

Experimental opt-in hooks exist only on the private lab branch `local/m4-air-tuning`; they are off by default and were not adopted.

### Logits-head trial (reverted)

- The three `gguf_decode_sg_af8g64_l1_a_f32` dispatches per decode cycle are:
  - target verify head: 8 rows, full vocabulary 248,320 (1 dispatch);
  - DFlash draft head: 8 rows, narrow vocabulary 96,064 split into 2 segments (2 dispatches).
- Combined weight read is about 793 MB/cycle over 7.85–8.22 ms (~100 GB/s). It is bandwidth-bound; the apparent 1.07× first 512-prompt result did not reproduce at 8K (7.845 → 7.862 ms).
- staged `m8` and `m16` tiles produced identical output digests on the small test but no stable speed gain. Code was reverted; no selection rule was kept.

## 5. DFlash2 acceptance retest (32K / 64K, 3 rounds)

Plan A was run with its existing 256K configuration, unchanged. Each round: one cold request and one immediate hot request, 512 output tokens, `temperature=0`.

| Size | Kind | Acceptance per round | Mean | tokens/cycle | Decode tok/s |
|---|---|---:|---:|---:|---:|
| 32K | cold | 0.352 / 0.395 / 0.458 | 0.402 | 2.8 / 3.1 / 3.1 | 37.1 / 42.1 / 40.4 |
| 32K | hot | 0.410 / 0.505 / 0.431 | 0.449 | 2.8 / 3.9 / 2.9 | 38.1 / 51.5 / 39.2 |
| 64K | cold | 0.433 / 0.685 / 0.437 | 0.518 | 2.8 / 4.5 / 2.7 | 36.4 / 53.0 / 33.6 |
| 64K | hot | 0.536 / 0.438 / 0.358 | 0.444 | 3.6 / 2.6 / 2.5 | 46.5 / 34.2 / 31.4 |

- TTFT: 32K cold 92.14–106.42 s; 64K cold 220.81–233.36 s; hot TTFT 0.20–0.27 s.
- Memory pressure 11–13%, swap ~830–838 MB.
- Correlation between acceptance rate and decode tok/s across these 12 requests: ~0.807.
- The observed acceptance range (0.352–0.685), tokens/cycle range (2.5–4.5) and decode range (31.4–53.0 tok/s) are all sample variation under the same configuration.
- Even the same request's cold and hot streaming outputs were not identical at `temperature=0`, so the issue includes numerical/scheduling nondeterminism or draft-selection variation, not only thermal state.
- No parameter was changed based on this finding. Root-cause work would need deterministic output/logit comparisons and per-cycle draft/cache tracing.

## 6. MoE effective-bandwidth and occupancy check

Expert weights are 6-bit affine group 64 (`af6g64`), 6.5 stored bits/weight:

- one expert gate+up: 1,703,936 B; down: 851,968 B.

Using census times and routed-expert counts from the profile:

| Size | distinct experts/cycle (routed/40) | gate_up apparent bandwidth | down apparent bandwidth | load time / read per cycle |
|---|---:|---:|---:|---|
| 8K | 760.5 | 143.4 GB/s | 144.9 GB/s | 4.64 ms / 71.3 MiB |
| 32K | 950.8 | 150.9 GB/s | 152.2 GB/s | 11.02 ms / 182.3 MiB |
| 64K | 807.2 | 98.2 GB/s | 115.0 GB/s | 11.82 ms / 68.0 MiB |

These are coarse estimates and can exceed the nominal 120 GB/s figure because `routed` is a counter whose exact weighting overlaps caching/prefetch. They do indicate the MoE GEMM kernels are already high-bandwidth rather than leaving obvious low-hanging headroom.

Grid proxy (no hardware occupancy counter available):

- single-lane verify step, expert tile rows = 8;
- `gate_up` 16 column threadgroups × about 19–24 active expert tiles; `down` 32 × tiles;
- 64 threads per threadgroup → roughly 300–800 threadgroups per layer, about 30–75 per GPU core.
- The grid is not obviously too small. Real occupancy/stall diagnosis needs Metal System Trace or in-engine timestamp counters.

`moe_expert_load` mixes asynchronous SSD reads, staging/repack, slot copies and waits; cache states differ between census captures, so its 5–16 GB/s apparent values are not a pure SSD-bandwidth measurement. It remains a candidate for overlap/trace work, not a proven easy win.

## 7. tokenizers 1.0.0 evaluation

- Splash 1.8.2 bundles Python 3.13 with `transformers 5.15.1` and `tokenizers 0.22.2`; `transformers` metadata pins `tokenizers>=0.22.0,<=0.23.0`.
- Isolated test against the actual Qwen4 `tokenizer.json` (no edits to Splash):

| Input | 0.22.2 median encode | 1.0.0 median encode | Token IDs |
|---|---:|---:|---|
| 8K | 3.81 ms | 0.55 ms | identical in test corpus |
| 32K | 15.19 ms | 2.19 ms | identical in test corpus |
| 64K | 31.24 ms | 4.66 ms | identical in test corpus |

- 512-token decode stream: 0.34 ms → 0.09 ms. Load+compile: ~168 ms → ~298 ms.
- Splash `/status` during profiling: 8 requests totaled only 72.47 ms in tokenization (~9 ms average; all buckets under 50 ms), tokenizer cache 7 hits / 1 miss, 115,572 reused tokens.
- End-to-end TTFT effect would be ~0.015–0.017%; decode server CPU is ~0.01 core. v1 requires `Tokenizer.compile()` and bound `DecodeStream` API changes; Splash's server code uses old APIs. Not integrated.

## 8. Brainstorming notes from the X post / Lean

- The X post reports ~1.9× on an M3 36 GB (different device), not on this M4 Air; our measured Plan A baseline is ~50 tok/s at 8K.
- The actionable methodology is: profile first; fuse operations only in the same order; keep explicit invariants for indices/layout/verify rows/spec rollout; prove/verify them only when making a kernel rewrite.
- This laptop currently has only Command Line Tools (no full Xcode/Metal compiler). A fork CI workflow with a GitHub-hosted Intel macOS runner successfully builds metallibs; engine C++ and local linking work via CLT. Kernel code rewriting is possible only through that CI loop.
- No kernel rewrite from this round was retained, so no Lean proof was added; there was nothing new to prove yet.

## 9. Disposition

- **No performance patch was kept.** Plan A models, cache, scripts and config remain unchanged; service is stopped after testing.
- The Splash fork branch `local/m4-air-tuning` is an experimental record only (profiling docs, disabled env hooks, benchmark `--attribute-prefill off` helper, CI workflow). The local checkout and temporary logs were removed after this record was published.
- Ranked next work if resumed:
  1. investigate DFlash2 acceptance/nondeterminism (largest observed variance: up to ~20–30% decode if stabilized; root cause unknown);
  2. add real GPU timestamp/counter instrumentation and revisit MoE gate_up/down and expert-load overlap;
  3. separately improve long-context cold prefill (MoE m32/prefill); mostly affects TTFT;
  4. leave logits head alone (bandwidth-saturated), tokenizers 1.0.0 detached, and engine-switching off (all previously tested alternatives were slower).
