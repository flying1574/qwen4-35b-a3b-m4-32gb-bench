# Moving Qwen4's attention input projections to the Neural Engine: M4 measurements and port design (2026-12-23)

This is a design for an ANE prefill port in Splash-fast. It is research only and does not change Plan A's scripts, model, cache or default engine.

## 1. Verdict

**Go, in stages.** Stage 1 offloads only the GDN input projection, run serially (the GPU waits for the ANE). Estimated 8K cold TTFT goes from 21.2 s to about 19.3 s (−9%). Stage 3, a two-chunk pipeline, is estimated at about 17.2 s (−19%). These are estimates from the measured parts below, not end-to-end measurements.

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
- Speed: 8K / 32K cold TTFT, two ABBA rounds each. P1 must cut 8K by at least 5% to go on to P2.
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
