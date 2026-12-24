# Moving Qwen4's attention input projections to the Neural Engine: M4 measurements and port design (2026-12-23)

This is a design for an ANE prefill port in Splash-fast. It is research only and does not change Plan A's scripts, model, cache or default engine.

## 1. Verdict

**Go, in stages.** Stage 1 offloads only the GDN input projection, run serially (the GPU waits for the ANE). Estimated 8K cold TTFT goes from 21.2 s to about 19.3 s (−9%). Stage 3, a two-chunk pipeline, is estimated at about 17.2 s (−19%). These are estimates from the measured parts below, not end-to-end measurements.

**P1 measured (section 9):** on the same binary with the ANE switched on and off, 8K cold TTFT median −9.8% (mean −12.6%), 32K −6.6%, 128K single run −15.3% (400.04 → 338.71 s). It clears the 5% gate; decode GPU time per token is unchanged. P3 may go ahead, but P1 stays an experimental branch and Plan A's default engine is unchanged.

**P3 measured (section 10):** on the same binary with the ANE on, switching only the pipeline, 8K cold TTFT median is a further 9.8% faster than P1 (adjacent pairs mean −9.0%); 32K and 124K are even with P1. P3's greedy output is bit-identical to P1's. These runs had background load (Chrome and others).

**Clean three-way comparison (section 11, 2026-12-24):** with Chrome closed, the same binary ran ANE off, P1 and P3 in the symmetric order `off → P1 → P3 → P3 → P1 → off`. 8K cold TTFT: ANE off 19.95 s, P1 18.02 s (−9.7%), P3 17.51 s (**−12.2%**, −2.8% against P1). 32K cold TTFT: ANE off 94.48 s, P1 82.18 s (−13.0%), P3 75.52 s (**−20.1%**, −8.1% against P1); half of the 32K requests overlapped CPU spikes from system indexing, so 32K varies more than 8K. Section 10's inferred −19% at 8K was too high; the measured combined figure is −12%. Still an experimental branch; Plan A's default engine is unchanged.

**30-minute agent stability test (section 12, 2026-12-24):** with the external disk at 10 Gb/s, P3 failed 47 of 171 tasks, all with contentless bracket-only answers such as `[assistant_turn_message_used_tools]`, concentrated in sessions 1 and 5. Under the same conditions ANE off failed 2 of 244 (genuine wrong answers). After the disk link was fixed to 40 Gb/s, P3 ran the full 30 minutes and passed all 232 tasks. The cause was not found and did not reproduce in isolated replays, so **this does not count as fixed**; P3 stays out of Plan A's defaults.

**Rerun under disk read stress (section 13, 2026-12-24):** at 40 Gb/s, with continuous background reads on the external disk (about 3,000 MiB/s) and about 3.9K new tokens per turn so that 72% of ANE commands went through the pipeline, P3 passed 86/87 over 30 minutes and ANE off 75/75. Neither produced a bracket-only answer; P3's single failure was a malformed tool call. Section 12's failures did not reproduce, and P3 still stays out of Plan A's defaults.

The three numbers that decide it (this M4, macOS 27.2.1):

| Item | Measured |
|---|---|
| ANE time for one GDN input projection (2048 rows, Q8_0 weights as stored) | 13.4 ms, against 30.8 ms on the GPU (2.3× faster) |
| Memory the ANE service holds for one loaded program | about 125–134 MiB |
| GPU prefill slowdown with the ANE fully busy | 11.4–12.9% |

## 2. Background

- Splash's existing ANE prefill (`runtime/ops/AneFfn.cpp`) splits only dense models' FFNs; its docs state that MoE targets, the mixers and decode stay on the GPU. Plan A's Qwen4 is MoE, so all of its prefill runs on the GPU.
- Section 3.8 of the Splash-fast notes shows the attention input projections take 27.1% (8K) / 25.9% (32K) of real GPU prefill time. The GDN input projection (`attn_qkv_gate` + `ssm_beta_alpha`, 2048×12352) is about 21% of it, QSA q/k/v (2048×9216) about 5%.
- In Plan A's current model both groups are **Q8_0**: all 30 GDN layers, and 10 QSA layers (3, 7, …, 39); layer 40 is Q5_K. The indexer projections are BF16 and small, and are left out.
- oMLX PR #6808 uses the same idea and reports about +27% prefill throughput on an M3 Ultra, but it keeps a resident INT8 copy of every projection. For Plan A's shapes that copy is about 960 MiB, while Plan A has about 877 MiB of headroom at 128K.

## 3. Method

A profiling-only probe on top of the 1.0.1 source (`dev/benchmarks/ane_projection_probe.mm`, not part of any release) calls Splash's own `ane::Program`, the same private client the FFN split uses:

- MIL programs of the GDN (N=12352) and QSA (N=9216) projections, with the weights as inputs, so that one program serves every layer, as `AneFfn` does.
- Three arithmetic variants:
  - **W8A8**: per-row int8 weights, per-token int8 activations (as `AneFfn` does).
  - **W8A16 per row**: per-row int8 weights, fp16 activations.
  - **W8A16-g32**: Q8_0's own int8 codes and fp16 scale per 32 inputs, so the ANE multiplies exactly the Q8_0 weights, with no requantization.
- Per program: compile + load time, one evaluation, the mean of 16 chained evaluations, and the error against a CPU reference.
- Memory: 8 distinct programs held at once; the change in the host's free memory (free + speculative) and wired pages divided by 8 gives the service's memory per program.
- Interference: 8K cold prefill with 1.0.1's profiling tool, in the order `alone → beside a fully busy ANE → alone → beside a fully busy ANE`, comparing fused GPU time.

Thermal state nominal throughout, swap fixed at 402 MB, nothing serving on port 18800.

## 4. Results

### 4.1 Speed and error (2048 rows, chained evaluations)

| Variant | GDN (12352) | QSA (9216) | Error vs CPU | Note |
|---|---:|---:|---:|---|
| GPU `gguf_prefill_q80_a` (section 3.8 replay) | 30.8 ms | 22.9 ms | — | Plan A today |
| ANE W8A8 per row | 6.5 ms | 4.9 ms | 3.5e-4 | GPU must requantize weights and activations |
| ANE W8A16 per row | 9.1 ms | — | 2.9e-4 | GPU must requantize weights |
| **ANE W8A16-g32 (Q8_0 as stored)** | **13.4 ms** | **9.9 ms** | 3.4e-4 | Layout change only, no requantization |
| ANE W16A16 | failed | — | — | Evaluation with a 12352×2048 fp16 weight input fails |

- Errors are against the CPU on the same weights, so they show only the ANE's fp16 accumulation, about 3e-4. W8A8 and per-row W8A16 add the error of requantizing Q8_0 to per-row int8, which was not measured here; `AneFfn` records about 2.5–2.8% for that on Qwen3.8.
- **W8A16-g32 is the choice**: 2.3× the GPU's speed, numerically the Q8_0 weights, and the easiest to verify. W8A8 is faster but adds requantization error; revisit it after stage 1.
- One program of 13 row counts (512–2048, step 128) compiles; the first compile + load takes 5.5 s, later loads from the cache about 10 ms. Splash's docs record that 22 functions fail to compile on an M4, so the row buckets should stay at about 13.

### 4.2 Memory

| Program | Service memory per program (host / wired) |
|---|---:|
| W8A8, GDN 2048 rows | about 96 / 95 MiB |
| W8A16 per row, GDN 2048 rows | about 76 / 85 MiB |
| W8A16-g32, GDN 2048 rows | about 134 / 133 MiB |
| W8A16-g32, GDN + QSA functions | about 125 / 123 MiB (the functions share it) |

- This memory lies outside Metal: the engine's Metal accounting does not see it, only the host's free memory does, as Splash's docs say of the FFN split.
- Add the GPU-side allocations: double-buffered weights 51 MiB, fp16 input 8 MiB, output 48 MiB, for a total of about **230–240 MiB**, a quarter of the resident-INT8 approach (about 960 MiB).
- A routed expert slot is about 1.93 MiB, so 240 MiB is about 124 slots, about 1.3% of the resident experts (9,292 / 10,240). Prefill already reloads non-resident experts each chunk; scaling expert loading's 13.6% linearly, this adds about 3% to prefill. Decode's expert hit rate is 99.87%, so the effect there should be small (inference).

### 4.3 GPU and ANE interference

| Pass | Condition | 8K fused GPU time |
|---|---|---:|
| A1 | alone | 18.67 s |
| B1 | ANE fully busy (99.6%) | 21.74 s |
| A2 | alone | 19.86 s |
| B2 | ANE fully busy (99.5%) | 22.13 s |

- With the ANE fully busy, GPU prefill is 11.4–12.9% slower: both share unified-memory bandwidth, and the ANE reading weights takes some of the GPU's.
- The design keeps the ANE busy about 18% of the time, which scales to about 2% interference. That is a linear estimate; stage 3 must measure it.
- With the GPU fully busy, one ANE evaluation goes from 13.4 ms to 14.9–16.1 ms (11–20% slower).

## 5. Design

### 5.1 Data path (per layer, per 2048-row chunk)

1. The GPU converts `normalized` (bf16, 2048×2048) to fp16 into the ANE input IOSurface, channel-major: about 0.5 ms per layer (estimate, after `ane_ffn_pack`).
2. One layer ahead, the GPU copies the next layer's Q8_0 int8 codes and fp16 group scales into double-buffered IOSurfaces. Q8_0 is already int8 plus one fp16 scale per 32, so this is a layout change, not requantization: about 25.6 MiB per layer, about 0.4 ms at 120 GB/s (estimate).
3. The ANE evaluates, ordered by a shared event (`ane::Handoff`).
4. The ANE writes fp16 output; the GPU waits on the event, converts it into `gdnPacked`'s bf16 layout, and continues with the existing conv/scan.

There is one insertion point: `linear.add(... mixer.inputProjection ...)` in `QwenTarget::addPrefillMixer`, once for GDN and once for QSA.

### 5.2 Reuse

- `ane::Program`, `ane::Surface`, `ane::Handoff`: reused as they are.
- Failure handling as `AneFfn` does it: any ANE failure stops the offload for the life of the process and the chunk reruns on the GPU alone; an ANE slower than the GPU pauses it (`ane_ffn::Breaker`).
- Startup check as `AneFfn::verify`: compare ANE and GPU on the first two layers, and stop if the error exceeds its bound.
- Not reusable: `AneFfn`'s program generation, weight layout and join kernel are written for a SwiGLU FFN. A new `AneProjection` is needed (likely `runtime/ops/AneProjection.{hpp,cpp}` plus a few Metal kernels).

### 5.3 Stages

| Stage | Scope | Est. 8K / 32K cold TTFT | Risk |
|---|---|---|---|
| 1.0.1 today | — | 21.2 / 107.1 s | — |
| P1 | 30 GDN input projections, serial | about 19.3 / 98.9 s (−9% / −8%) | Low: the GPU waits for the ANE, layer order unchanged |
| P2 | plus 10 QSA q/k/v (layer 40's Q5_K stays on the GPU) | about 18.9 / 96.9 s (−11% / −10%) | Low |
| P3 | two-chunk pipeline: the ANE runs chunk B's layer-L projection while the GPU runs chunk A's layer-L scan, attention and MoE | about 17.2 / 89.5 s (−19% / −16%) | Medium: changes the layer loop order in `addPrefillLayers` |

The estimates include about 1.5 ms of packing and handoff per layer per chunk, the ANE's 15% slowdown under concurrency, and about 2% GPU interference for P3. They do not include the ~3% from fewer expert slots.

Why P3 is possible: each of Plan A's prefill commands holds 4 chunks of 2048 rows (`kPrefillGroupChunks = 4`), and the layer loop runs each layer over every chunk in turn, so the overlap is already there to use.

### 5.4 Constraints

- **127 evaluations in flight**: the ANE client queues at most 127 evaluations per program. P1 offloads GDN only: 30 layers × 4 chunks = 120, which fits. P2 adds QSA: 40 × 4 = 160, which does not; it must split one prefill command into two Metal commands, or leave the 4th chunk's QSA on the GPU.
- **ANE in prefill only**: decode and verify stay on the GPU, so decode speed is unchanged.
- **Short inputs gain little**: below 512 new rows the ANE is not used, and P3 needs at least 2 chunks (about 4K tokens). Most daily agent turns hit the cache and process a few thousand new tokens, so the gain is mainly on cold long prompts.
- **Memory accounting**: the ANE service's ~130 MiB is outside Metal and must count as host memory in the memory governor, or 128K may hit memory pressure.

## 6. Acceptance

- Correctness: relative RMS error of ANE vs GPU projection output < 1e-3 (W8A16-g32 measured 3.4e-4); greedy output compared with 1.0.1 under `VERIFY_ROWS=all`; existing tests such as `qwen4-kernels` pass.
- Speed: 8K / 32K cold TTFT, two ABBA rounds each. P1 must cut 8K by at least 5% to go on to P2. (Measured in section 9: 8K −9.8%, it passes.)
- Memory: at 128K, resident expert slots, host free memory, swap and memory pressure against 1.0.1.
- Decode: GPU time per cycle matches 1.0.1 (the ANE has no part in decode).

## 7. Open points

- The end-to-end gain is an estimate from parts; P1 gives the first real number.
- The requantization error of per-row int8 (W8A8) was not measured, so W8A8 is not used yet.
- Why W16A16 evaluation fails was not investigated; it is not part of the plan.
- The ~32 s by which 32K server-side TTFT exceeds GPU prefill (section 3.8) is still not broken down; the ANE cannot save it.

## 8. Raw data

- `results/ane-probe-m4-20261223.tsv`: speed, error, memory and interference summary.
- The probe source is on the splash-fast branch `m4-air-ane-probe` (`dev/benchmarks/ane_projection_probe.mm`), profiling only, not part of any release.
- `results/plan-a-fast101-ane-p1-abba.tsv`: P1's ANE on/off comparison (section 9).

## 9. P1 measured (2026-12-23)

### 9.1 Implementation

- splash-fast branch `m4-air-ane-p1` (on 1.0.1, commit `f2af0f36`), enabled only by the environment variable `SPLASH_ANE_GDN=1`; without it every path is 1.0.1's.
- The input projections of the 30 GDN layers (12,544 outputs = q/k/v 8192 + z 4096 + beta/alpha 64 + padding, 3 Q8_0 segments) run on the ANE during prefill, W8A16-g32: the ANE multiplies Q8_0's own codes and group scales. Per layer the GPU packs the fp16 input, raises a shared event, copies the next layer's weights into the other IOSurface set (alongside the ANE), waits for the ANE, and unpacks to bf16. 13 functions (512–2048 rows, step 128); a chunk under 512 rows stays on the GPU.
- Only whole commands (one pass over all layers) use it, so with it on, prefill no longer splits into layer passes; a failed command reruns whole on the GPU and the ANE path stops for the process.
- Memory: 107 MiB of IOSurfaces plus about 136 MiB held by the ANE service, both charged to the memory plan's Neural Engine category (`ane_ffn_bytes` 0 → 245 MiB). Resident KV capacity 159,744 → 114,688 tokens. The program compiles and loads in 1.06 s the first time.
- `/status` gains `ane_gdn`: state, commands, evaluations, ANE milliseconds, reruns.

### 9.2 Correctness

The `ane-projection` test (this M4's GPU and ANE) passes:
- 512 / 677 / 2048 rows over 3 layers of the real GDN shape: the ANE's output matches the GPU's Q8_0 tile and a CPU reference within fp16's error, padding columns 0.
- Two chunks of one command interleaved by layer compute bit for bit what each computes alone.
- One layer, LoRA, Q4_K and two shapes are refused.
- Activations past fp16's range mark the command unusable and stop the ANE path. (The ANE saturates an infinite fp16 weight scale to a finite one, so an infinity in the weights alone does not trigger it.)

### 9.3 Speed

One candidate binary, only `SPLASH_ANE_GDN` changed, Plan A's model, draft and flags (128K, 24G, nvfp4). 8K/32K ran in two orders to cancel drift: `off → on → on → off` (8K and 32K, 2 rounds each) and `on → off → off → on` (8K, 3 rounds); a fresh cache a pass, 512 output, `temperature=0`. 128K ran `off → on` once each, an order that disfavours the ANE (the Mac warms as it goes). Thermal state nominal throughout, swap 394–402 MB.

| Item | ANE off | ANE on | Change |
|---|---:|---:|---:|
| 8K cold TTFT median (10 runs each) | 22.49 s | 20.29 s | **−9.8%** (mean −12.6%) |
| 8K cold TTFT, adjacent off/on passes paired | — | — | −4.2 / −14.4 / −18.1 / −10.9%, mean −11.9% |
| 8K cold TTFT, first request of each pass | 21.34–22.54 s | 20.26–20.65 s | faster every time |
| 32K cold TTFT median (4 runs each) | 94.19 s | 88.01 s | −6.6% |
| 128K cold TTFT (1 run each) | 400.04 s | 338.71 s | **−15.3%** |
| 8K cold decode median | 47.7 | 48.8 tok/s | +2.2% |
| Decode GPU time per token | 19.9–22.6 ms | 20.7–22.7 ms | same within noise |
| 128K decode GPU time per token | 32.63 ms | 28.90 ms | single run, noise |

- An ANE evaluation averages 17.3 ms (concurrent), against 30.8 ms for the same projection on the GPU. At 8K each evaluation saves about 8 ms; the other ~5.5 ms goes to packing, unpacking and the handoff.
- The ANE-off passes slowed as the run went on (first order: pass 1 mean 20.69 s, pass 4 23.06 s) while ANE-on held at 19.4–21.8 s, so the first order's first two passes alone understate the gain (−4.2%).
- With the ANE on, the 127,576-token 128K request still stayed fully resident (no KV spill), so the 28% smaller resident KV did not affect this test; requests past about 112K start spilling to the SSD.
- 8K hot decode median −5.3%, but the ANE takes no part in decode and GPU time per token is unchanged: read as noise from acceptance and request placement.

### 9.4 Verdict

- **P1 passes the gate** (8K ≥ 5%), so P3 may go ahead. The gain matches the −9% estimate; 32K is lower (attention takes a bigger share), 128K higher.
- **Not ready to promote:** every prefill command runs in one pass, so long prefills interleave with decode differently from 1.0.1; resident KV is 45,056 tokens smaller; only Unsloth UD-Q4_K_M's Q8_0 GDN projections are covered; no long-run stability or output-quality regression has been done.
- **Headroom for P3:** the GPU now waits 17.3 ms a layer for the ANE. A two-chunk pipeline hides that wait behind another chunk's GPU work, an estimated further 8–10% at 8K (inference); the risks are GPU and ANE contending for memory bandwidth (GPU 11–13% slower with the ANE fully busy) and reordering the layer loop.

## 10. P3 measured (2026-12-23)

### 10.1 Implementation

- splash-fast branch `m4-air-ane-p3` (on P1's `f2af0f36`, commit `e5809972`). It is enabled by `SPLASH_ANE_GDN_PIPELINE=1` on top of `SPLASH_ANE_GDN=1`; without it, P1's serial order runs.
- GDN layers split in two: a head up to the mixer input, and a tail from the mixer on. Before the GPU runs chunk c's tail, the pipelined layer loop hands chunk c+1's projection to the ANE, so the ANE's time hides behind another chunk's GPU work. Attention layers and MoE are unchanged.
- `AneProjection` gains `submit()` / `collect()` with order checks; `add()` keeps P1's serial path. There are no new Metal kernels; the metallib is P1's.
- `/status` `ane_gdn` gains `pipelined` and `pipelined_commands` (commands in which at least two chunks of one layer interleaved). A command with a single chunk left cannot interleave, so 14 of 15 commands pipelined is expected.

### 10.2 Correctness

- The `ane-projection` test (this M4's GPU and ANE) adds a case: interleaved `submit` / `collect` with GPU work in between matches `add()` bit for bit, and out-of-order calls throw.
- Greedy output (`--verify-rows all`, a 13,166-token prompt, 384 output tokens, cold cache, 2 runs each): P3's output hash equals P1's (`c62d7814…`), the same on both runs. With the ANE off the hash differs (`59b68eba…`) because the ANE computes in fp16. The pipeline changes the execution order, not the result.

### 10.3 Speed

One candidate binary with the ANE on, only `SPLASH_ANE_GDN_PIPELINE` changed, Plan A's model, draft and flags. 8K/32K ran in two orders: `P1 → P3 → P3 → P1` (8K and 32K, 2 rounds each) and `P3 → P1 → P1 → P3` (8K, 3 rounds). 124K ran one set in each order (`P1 → P3` and `P3 → P1`). Fresh cache each pass, 512 output, `temperature=0`. Thermal state nominal throughout, 0 ANE reruns, no KV spill.

| Item | P1 | P3 | Change |
|---|---:|---:|---:|
| 8K cold TTFT median (10 runs each) | 22.25 s | 20.07 s | **−9.8%** |
| 8K cold TTFT, adjacent P1/P3 passes paired | — | — | −3.0 / −7.7 / −17.5 / −7.6%, mean −9.0% |
| 8K cold TTFT, first request of each pass | 20.46–24.96 s | 19.82–22.17 s | — |
| 32K cold TTFT median (4 runs each) | 88.39 s | 88.26 s | −0.1% (pairs +0.5 / −5.2%) |
| 124K cold TTFT, `P1 → P3` | 335.31 s | 369.66 s | +10.2% |
| 124K cold TTFT, `P3 → P1` | 382.39 s | 330.14 s | −13.7% |
| 124K cold TTFT, mean of both sets | 358.85 s | 349.90 s | −2.5% (mean of pairs −1.7%) |
| 8K cold decode median | 45.1 | 43.2 tok/s | within noise |
| Decode GPU time per token (8K/32K passes) | 21.2–23.7 ms | 20.6–23.6 ms | same |

- In both 124K sets the first pass landed at 330–335 s and the second was 35–50 s slower, whichever mode it ran. One set alone gives the opposite answer; together, P3 and P1 are about even.
- The gain shrinks as the context grows: 8K −9.8%, 32K even, 124K even. With a longer context, attention takes a bigger share of prefill and the GDN projection a smaller one. The pipeline also has the GPU and ANE reading memory at the same time, and the probe measured the GPU 11–13% slower with the ANE fully busy, which eats into the hidden wait. The second part is inference, not separately measured.
- Not directly comparable with P1's numbers (section 9). During the P3 runs Chrome was open (its GPU process and video decoding; GPU utilisation 16–29% with Splash idle), other processes averaged 137–188% CPU with a 528% peak, startup warned that 4 decode lanes were not created for lack of memory, and swap rose from 394 MB to 586 MB. P1 and P3 alternated in the same period, so these conditions applied to both sides.

### 10.4 Verdict

- **P3 clears the gate at 8K** (about 9–10% faster than P1), matching the 8–10% estimate. Multiplying two separately measured results gave an inferred −19% at 8K for P1 + P3 against the ANE off; section 11 measured it directly in one clean session at −12.2%, so that inference was too high.
- **No extra gain on long contexts:** 32K and 124K are even with P1, and not slower.
- **Not ready to promote:** P1's limits still apply (every prefill command runs in one pass, resident KV is 45,056 tokens smaller, only Q8_0 GDN projections are covered, no long-run stability or quality regression), and these runs had background load. Plan A's default engine stays Splash-fast 1.0.1.
- **Raw data:** [`results/plan-a-fast101-ane-p3-abba.tsv`](../../results/plan-a-fast101-ane-p3-abba.tsv) (`run` is `abba`, `baab`, `124k`, `124k-rev`).

## 11. Clean three-way comparison (2026-12-24)

### 11.1 Method

- One candidate binary (`m4-air-ane-p3` at `e5809972`, linked locally, metallib from CI `ane-p1-1` with SHA-256 checked; the `ane-projection` test passed on this machine before the run), switching only environment variables: ANE off (`SPLASH_ANE_GDN=0`), P1 (`=1`), P3 (`=1` plus `SPLASH_ANE_GDN_PIPELINE=1`).
- Order `off → P1 → P3 → P3 → P1 → off`: two passes per mode in symmetric positions, to cancel thermal drift on this fanless machine. Each pass started from an empty cache and ran 8K and 32K cold/hot twice each, 512 output tokens, `temperature=0`. Plan A's model, draft, 128K, 24G and nvfp4 unchanged; the engine was pointed at the candidate directory with `SPLASH_BIN` for the run only, and `start-A.sh` was not edited.
- Environment: Chrome closed; total CPU across all processes about 52% at the start, 89% memory free, swap 562 MB. Background load was logged every 10 s and aligned to each request's prefill window.

### 11.2 Results

| Item | ANE off | P1 | P3 |
|---|---:|---:|---:|
| 8K cold TTFT (each run) | 19.74 / 19.85 / 19.88 / 20.33 s | 18.12 / 17.94 / 18.11 / 17.90 s | 17.38 / 16.65 / 18.12 / 17.88 s |
| 8K mean of symmetric passes | 19.95 s | 18.02 s (**−9.7%**) | 17.51 s (**−12.2%**, −2.8% against P1) |
| 32K cold TTFT (each run) | 86.60 / 93.54 / 101.83 / 95.97 s | 79.68 / 82.08 / 76.88 / 90.08 s | 69.19 / 72.17 / 80.75 / 79.95 s |
| 32K mean of symmetric passes | 94.48 s | 82.18 s (**−13.0%**) | 75.52 s (**−20.1%**, −8.1% against P1) |
| 8K cold decode median | 55.4 tok/s | 54.6 tok/s | 56.6 tok/s |
| Decode GPU time per token (per pass) | 20.1 / 22.3 ms | 21.3 / 22.2 ms | 21.5 / 23.4 ms |
| ANE commands / evaluations / pipelined commands / reruns | 0 | 15 / 1,230 / 0 / 0 | 15 / 1,230 / 14 / 0 |
| ANE time (per pass) | — | 21.2 / 21.5 s | 19.3 / 19.8 s |

- 8K is stable: P1's four runs sit between 17.90 and 18.12 s, and the ANE-off runs between 19.74 and 20.33 s. P1 against the ANE off is about −9.7%, matching section 9's −9.8%. P3 adds another 2.8%; the first P3 pass was much faster (17.02 s) and the second close to P1 (18.00 s), so drift over consecutive passes eats part of the pipeline's gain.
- 32K varies more: 4 of the 8 cold 32K requests had a CPU spike of 161–228% from system processes (Spotlight `corespotlightd`, `spotlightknowledged.updater`, `Storage`, `PerfPowerServices`) inside their prefill window, including the two slowest outliers (ANE off 93.54 s, P1 90.08 s). The two ANE-off runs in the last pass (101.83 and 95.97 s) were slow without overlapping a spike, so thermal drift is stronger at 32K. The direction of the 32K −13% / −20% is reliable; the exact size carries roughly ±5% of error. Each request's peak and mean background CPU are in the TSV's `bg_other_cpu_max_pct` / `bg_other_cpu_avg_pct` columns.
- Against section 10: under background load, P3 was even with P1 at 32K; in this clean run P3 is 8.1% faster than P1. Background load hurts long prefill more than 8K and probably masked P3's 32K gain (inferred).
- Thermal state stayed nominal throughout, swap stayed at 562 MB, every pass built all its decode lanes (no low-memory warning), and no KV spilled. With the ANE on, resident KV capacity is 114,688 tokens against 159,744 with it off, as in section 9.

### 11.3 Verdict

- **Measured P1 + P3 combined: −12.2% at 8K, −20.1% at 32K**, replacing section 10's inferred −19% at 8K. P1 supplies most of it (−9.7% at 8K); P3 adds 2.8% at 8K and 8.1% at 32K.
- **Unchanged conclusion:** still an experimental branch. Promotion still needs a long-run stability test and an output quality regression, with the same limits as sections 9 and 10 (single-pass prefill, 45,056 fewer resident KV tokens, Q8_0 GDN projections only). Plan A's default engine stays Splash-fast 1.0.1.
- **Raw data:** [`results/plan-a-fast101-ane-3way-clean.tsv`](../../results/plan-a-fast101-ane-3way-clean.tsv) (`mode` is `off`, `p1`, `p3`; 48 rows).

## 12. 30-minute agent stability test (2026-12-24)

### 12.1 Method

- Same candidate binary as section 11 (`e5809972`), with `--verify-rows auto` (Plan A's daily setting). Per arm: clear cache → start → 4 functional smoke tests (`read_file` / `s3_list_objects` tool calls, IAM policy JSON, Go bounds fix) → 30 minutes of continuous agent sessions → stop.
- Agent sessions: the model reads splash-fast source through `read_file` / `grep` tools to answer 29 questions, each with a fixed answer (a constant, an exact error message, and so on), graded by answer keywords. A session asks all 29, then a new one starts. Conversations grow turn by turn (longest about 39K tokens) and most turns hit the prefix cache.
- `/status` sampled every 20 s (thermal state, memory pressure, swap, KV spill, ANE counters); background process CPU logged every 10 s.
- Plan A's model, draft, 128K, 24G and nvfp4 unchanged; the engine points at the candidate through `SPLASH_BIN` only, `start-A.sh` untouched.

External disk link: after the enclosure was swapped in the morning, macOS's accessory security check blocked the new enclosure and it fell back to USB 10 Gb/s (`system_profiler` showed it on the USB 3.1 bus). After allowing the accessory and replugging, it came back as USB4 40 Gb/s (NVMe over PCIe x4, cold read about 3.3 GB/s). At 10 Gb/s, measured cold sequential read was about 918 MiB/s.

### 12.2 Results

| Item | ANE off (10 Gb/s) | P3 (10 Gb/s) | P3 (40 Gb/s) |
|---|---:|---:|---:|
| Duration | 30.0 min | 18.6 min (stopped by hand to swap the enclosure) | 30.2 min |
| Smoke | 4/4 | 4/4 | 4/4 |
| Tasks passed | 242/244 | **124/171** | **232/232** |
| Failure type | 2 genuine wrong answers | 47 bracket-only answers | — |
| Turns / request errors | 635 / 0 | 443 / 0 | 618 / 0 |
| Decode median (first / middle / last third) | 61.2 (60.8 / 59.9 / 62.6) tok/s | 59.4 (60.1 / 60.0 / 57.9) | 59.7 (64.8 / 57.1 / 57.6) |
| Hot-request TTFT median | 0.61 s | 0.65 s | 0.66 s |
| Acceptance rate | 0.656 | 0.631 | 0.632 |
| ANE commands / pipelined / reruns | — | 67 / 17 / 0 | 83 / 14 / 0 |
| Engine memory peak / swap / KV spill | 22.74 GiB / 546 MB / 0 | 22.78 GiB / 546 MB / 0 | 22.78 GiB / 310 MB / 0 |
| Thermal state / memory pressure | nominal→fair / warning | nominal→fair / warning | nominal→fair / warning |
| Other-process CPU median (max) | 68% (315%) | 32% (181%) | 90% (238%, screen sharing on) |

- **P3 failures at 10 Gb/s:** all 47 failures are answers made of a single bracketed token: 29 are `[assistant_turn_message_used_tools]`, the other 18 look like `[1878 lines]`, as if the model returned the tool-result format instead of an answer. They cluster in two sessions: session 1 failed all 29, session 5 failed 18 of 29, the other 4 sessions passed everything. The 2 ANE-off failures are genuine wrong answers (the model read a comment instead of the implementation and quoted the wrong text).
- **P3 at 40 Gb/s:** 8 sessions, all 232 questions passed, no bracket-only answers.
- **Decode:** both P3 runs end lower than they start (10 Gb/s 60.1 → 57.9, 40 Gb/s 64.8 → 57.6 tok/s); ANE off stays flat (60.8 / 59.9 / 62.6). The ANE has no part in decode, so one possible cause is ANE heat during prefill adding to the fanless machine's thermal load (inferred; the 40 Gb/s run also had screen sharing and higher CPU use, not ruled out).
- **Pipeline coverage:** only 17–25% of P3's ANE commands went through the pipeline (17/67, 14/83). Most agent turns hit the prefix cache and add too few new tokens to split into two chunks, so this test puts little load on the pipeline itself.

### 12.3 Failure investigation

| Check | Result |
|---|---|
| Replay of the first failed 10 Gb/s P3 task, v1: a nonce prepended to the system prompt (every request cold from token 0), 30 each for ANE off and P3 | 0/30 correct on both sides; normal answers without the numbers. Conditions differed from the original failure, so discarded |
| v2: nonce placed in the user message, keeping the 480-token prefix hit and about 3,282 new tokens as in the original failure; 30 each (`off → P3 → P3 → off`, 15 per segment) | **30/30** correct on both sides; all 30 P3 requests went through the pipeline; 0 bracket-only answers |
| Same conversation under `--verify-rows all`, restarting the engine each time: ANE off 5, P3 5 (12:41) | ANE off 5/5 bit-identical; P3 4 identical and 1 different (run 3); both outputs correct |
| Same, P1 8 and P3 8 interleaved (14:26) | All 16 bit-identical, and P1 matches P3 |
| Standalone ANE projection repeatability probe: fixed weights and inputs, 600 commands each in serial order, pipeline order and with the GPU saturated alongside (3 program rebuilds), then once in each of 5 fresh processes | 10,800 evaluations in one process and across 5 processes, all bit-identical (golden `a72c463ab20aed9a`) |

- The ANE projection itself is deterministic, and P3's order does not change the result in the probe.
- The single differing P3 output at 12:41 did not recur in the 8 runs at 14:26; cause unknown.
- The 10 Gb/s failures did not reproduce in any replay. The most likely explanation is that slow disk reads shifted the timing of GPU/ANE interleaving and exposed a race in the P3 pipeline (inferred, not verified). If so, 40 Gb/s only makes it rarer: reads also slow down with a cold page cache, other processes reading the disk, or high memory pressure.

### 12.4 Verdict

- **P3 stays out of Plan A's defaults.** It passed 232/232 over 30 minutes at 40 Gb/s, but the cause of the 10 Gb/s failures is still unknown.
- **Next:** at 40 Gb/s, slow disk reads down artificially (large sequential reads on the external disk in the background) while giving every turn enough new content that most ANE commands use the pipeline; run P3 and ANE off for 30 minutes each. If the failures return, the P3 synchronization code is next; if everything still passes, P3's credibility goes up considerably.
- **Raw data:** [`results/plan-a-fast101-ane-p3-stability.tsv`](../../results/plan-a-fast101-ane-p3-stability.tsv) (one row per session; `link` is `10g` / `40g`, `arm` is `off` / `p3`; 23 rows).

## 13. 30-minute rerun under disk read stress (2026-12-24)

### 13.1 Method

- Follows the plan in 12.4: external disk at 40 Gb/s, the same candidate binary (`e5809972`), `--verify-rows auto`, Plan A's model, draft and parameters unchanged, `start-A.sh` not modified.
- **Read stress:** during the agent sessions, 2 background threads read Plan B's two GGUF shards on the external disk sequentially in 8 MiB blocks (`F_NOCACHE`, bypassing the page cache, wrapping to the start at end of file). It is off during smoke tests and startup. Measured median throughput: 2,999 MiB/s in the P3 arm and 3,033 MiB/s in the ANE-off arm, about 90% of this link's cold read capacity (about 3.3 GB/s). Plan A's own weights (PLE and others) sit on the same disk, so prefill reads compete with the stress threads for bandwidth.
- **Getting the pipeline to actually run:** each question's user message is prefixed with about 14K characters of unrelated repository source (rotating through `runtime/` source files over 20 KB), so each turn adds about 3.9K new tokens (median), enough to split into two chunks. The cost is that conversations grow faster: a session hits the 90K-token limit after about 8–21 questions and a new session starts.
- 30 minutes per arm, P3 first, then ANE off. Everything else (question set, grading, sampling) matches section 12.

### 13.2 Results

| Item | P3 | ANE off |
|---|---:|---:|
| Duration / sessions | 30.3 min / 6 | 30.4 min / 5 |
| Smoke tests | 4/4 | 4/4 |
| Tasks passed | 86/87 | 75/75 |
| Bracket-only answers | **0** | 0 |
| Malformed tool calls | 1 | 0 |
| Turns / request errors | 230 / 0 | 178 / 0 |
| Turns adding ≥2048 new tokens | 89 | 80 |
| ANE commands / pipelined / reruns | 123 / **89** / 0 | — |
| Cold TTFT median (≥2048 new) | 13.0 s | 16.3 s |
| Cold prefill median | 296 tok/s | 242 tok/s |
| Decode median / acceptance | 46.1 tok/s / 0.650 | 41.1 tok/s / 0.663 |
| Longest prompt | 93,631 | 92,280 |
| Read stress throughput median | 2,999 MiB/s | 3,033 MiB/s |
| Thermal / swap | nominal / 310 MB | nominal / 310 MB |

- **Pipeline coverage:** 89 P3 commands went through the pipeline, against 17 and 14 in the two P3 runs of section 12: 5–6× more, 72% coverage (89/123).
- **Bracket-only answers did not recur.** With the disk saturated and the pipeline in heavy use, both P3 and ANE off had 0.
- **P3's single failure (task 8, `service_bytes`):** the model wrote its tool call into the message body, and the call was malformed in itself (`<tool_call>grep>` followed by a mix of `<parameter name="…">` and `<parameter=…>`, with a nested `<function=grep>`), so the server could not parse it into `tool_calls`. This is a different kind of failure from section 12's bracket-only answers. Replaying the conversation up to that point under the original conditions (33,792-token prefix hit, about 3,738 new tokens each time, the same read stress, a nonce at the start of the last user message): ANE off 6 times and P3 6 times all produced normal tool calls (`grep` or `read_file`), none written into the body, and 11 of P3's 12 ANE commands went through the pipeline. The failure did not reproduce, so it counts as an occasional model formatting error.
- **Speed:** P3 cold TTFT is about 20% lower than ANE off (13.0 vs 16.3 s), matching section 11's −20% at 32K; the median new tokens per turn is nearly identical in both arms (3,865 vs 3,871). The 12% higher decode comes mainly from how decode samples fell in the P3 arm (the ANE plays no part in decode, and acceptance was slightly lower), so it is not counted as a P3 gain.

### 13.3 Verdict

- Section 12's 10 Gb/s failures did not reproduce at 40 Gb/s with the disk saturated and 72% pipeline coverage. This does not support the inference that slow reads shift the timing and expose a race, but it doesn't rule it out either: this stress ran on a 40 Gb/s link, single-read latency at 10 Gb/s is distributed differently, and this machine no longer uses 10 Gb/s, so it can't be retested.
- **P3 still stays out of Plan A's defaults**, but its credibility is clearly higher than in section 12: the two 40 Gb/s runs together passed 318/319, the single failure was a malformed tool call, and no bracket-only answer appeared.
- **Raw data:** [`results/plan-a-fast101-ane-p3-stress.tsv`](../../results/plan-a-fast101-ane-p3-stress.tsv) (one row per session; `arm` is `p3` / `off`; 11 rows).
