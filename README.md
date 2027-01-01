# Qwen4-35B-A3B on a 32 GB MacBook Air M4

One fanless **MacBook Air (M4, 13-inch, 32 GB unified memory, 10-core CPU/GPU)**; one 35B-A3B MoE model. This repository records what actually ran on the machine, the exact server flags, and 512-token cold/hot benchmarks. **No model weights or cache files are included**; every model with a public source links to it; removed ones are noted.

> 中文版：[README.zh-CN.md](README.zh-CN.md)
>
> **Current status (2027-01-01):** Plan A uses **Unsloth Dynamic v3.5 `UD-Q4_K_XL`**, with **Splash-fast 1.1.5** as the daily engine (1.1.4 / upstream Splash 1.9.3 + PM1 copy drafting + upstream PR #1633 Chained MoE; ANE GDN prefill off by default). 1.1.5 ABBA cold decode 8K/32K/64K: **42.20→50.50 / 43.40→47.10 / 47.50→50.30 tok/s (+19.7% / +8.5% / +5.9%)**; single-round 1.1.4 8K/32K cold TTFT **19.95 / 86.80 s**, cold decode **49.5 / 36.1 tok/s** kept as the previous baseline; `ANE=p3` 8K cold decode **48.2 tok/s**. At 128K context, resident routed experts **8,807 / 10,240 (86%)**. Old Q4_K_M and 1.1.2/1.1.3/1.1.4 runs remain history.

**TL;DR — Plan A wins.** Splash 1.8.x + QAT 5.2-bit MLX + RadixArk DFlash2 + nvfp4 KV. Across 1.8.0/1.8.1/1.8.2 runs: **8K cold decode 39.8–51.1 tok/s, 16K 37.3–47.4 tok/s** (512 output). In the latest Splash 1.8.2 3-round retest (256K manual mode, thermal `fair` from 16K onward): 8K cold **22.3 s TTFT / 49.6 tok/s**, 16K **53.4 s / 45.7 tok/s**, 32K **121.7 s / 34.7 tok/s**, 64K **259.9 s / 36.7 tok/s**. Every alternative tested on this machine was slower.

**Daily engine is Splash-fast 1.1.5 (2027-01-01).** [`1.1.5`](https://github.com/flying1574/splash-fast/releases/tag/1.1.5) = `1.1.4` + upstream PR [#1633](https://github.com/incoai/splash/pull/1633) Streamed MoE Chained Execution; it changes no model, draft, KV or cache format. Cold decode means 8K/32K/64K: 42.20→50.50, 43.40→47.10, 47.50→50.30 tok/s; cold TTFT is slightly slower (inside thermal drift; needs a rerun), and `--verify-rows all` outputs are bit-identical.

**Plan A and Plan B local launchers both default to Splash-fast 1.1.5 (2027-01-02).** Plan B 1.1.5 has only a launch/short-request smoke test; its latest full 8K/32K benchmark is still 1.1.2, with the model, draft, KV and 24G budget unchanged. Upstream PR #1617 / #1693 / #1627 / #1684 tested on 1.1.5 showed no stable gain and were not promoted; PR #1609 and the Muse Glimmer direction were cancelled (no prepared layers, no measurements). See [Splash-fast section 3.17](docs/en/splash-fast-m4-air.md).

**Previous daily engine: Splash-fast 1.1.4 (2027-01-01).** [`1.1.4`](https://github.com/flying1574/splash-fast/releases/tag/1.1.4) = `1.1.3` (upstream 1.9.2 + PM1) plus **upstream Splash 1.9.3**, keeping Sparrow PM1 copy drafting, default-off ANE GDN prefill and adding Muse Glimmer / Pixtral support; the encrypted persistent cache is rebuilt once on first start. Local 1.1.4 single round (Unsloth `UD-Q4_K_XL`, 128K/24G/nvfp4): 8K/32K cold TTFT **19.95/86.80 s**, cold decode **49.5/36.1 tok/s**, acceptance 0.584/0.386; `ANE=p3` 8K cold TTFT **16.90 s**, cold decode **48.2 tok/s**. `1.1.3` falls back via `SPLASH_PROFILE=m4air113`.

**Previous daily engine: Splash-fast 1.1.3 (2026-12-27).** [`1.1.3`](https://github.com/flying1574/splash-fast/releases/tag/1.1.3) = `1.1.2` (upstream Splash 1.9.2) + **PM1 Copy Drafting** ported from [Sparrow](https://github.com/YanTianlong-01/sparrow) (`SPLASH_COPY_TRACK=0/1/2`, default 2; references and technical points are listed in the splash-fast README). On a pure rename coding task (2980 chars, 6 independent passes, fresh cache): decode **91.37 → 107.80 tok/s (+18.0%, median +14.7%)**, acceptance **77.3% → 85.7%**, final output **6/6 identical**; earlier 4-pass ABBA +20.7%, 4/4 identical. Generic 8K single-round control: 56.6→56.9 cold / 60.5→61.5 hot tok/s, no regression (cold TTFT 19.15→20.16 s is single-round thermal noise; prefill code untouched). Fallbacks: `m4air112` → 1.1.2, `m4air111` → 1.1.1, `m4air101` → 1.0.1. Details: [Splash-fast section 3.12](docs/en/splash-fast-m4-air.md); raw TSVs `results/plan-a-fast113-*`.

**Previous daily engine: Splash-fast 1.1.2 (2026-12-27).** [`1.1.2`](https://github.com/flying1574/splash-fast/releases/tag/1.1.2) merges upstream Splash **1.9.2** into the `1.1.1` engine (upstream 1.9.1 + default-off ANE GDN prefill). On the Unsloth `UD-Q4_K_M` model, three-round medians on this machine: cold TTFT **18.15 / 76.48 / 159.70 / 358.37 s** and cold decode **55.2 / 48.7 / 49.8 / 44.7 tok/s** at 8K/32K/64K/128K; the matched-thermal ABBA against 1.1.1 and official 1.9.2 is in [Splash-fast section 3.11](docs/en/splash-fast-m4-air.md). `ANE=p3` was verified on this build (8K cold TTFT 17.68 → 14.51 s, `ane_gdn` pipeline active with 0 reruns) and stays off by default; `SPLASH_PROFILE=m4air111` falls back to 1.1.1 and `m4air101` to 1.0.1. Upstream 1.9.2 empties every persistent cache once, so the first long session needs a rebuild; `--activations auto` still resolves to BF16 prefill on this Mac.

The 1.1.1 and 1.0.1 records follow:

**Daily engine was Splash-fast 1.0.1.** Plan A defaults to [`flying1574/splash-fast`](https://github.com/flying1574/splash-fast) release `1.0.1`, an independent version mapped to upstream Splash 1.9.1 (`4250b866`) plus default-off M4 measurement hooks (PR #1308 removed). Versus `1.0.0`, upstream 1.9.1 prefill/prefix changes cut Plan A cold TTFT medians at 8K/32K/64K/128K by about **12.9% / 10.2% / 8.9% / 7.2%**; against official 1.9.1 in a 128K three-round matched-thermal ABBA it is equivalent (cold TTFT 400.38 vs 410.69 s, cold decode 35.3 vs 36.3 tok/s, cold acceptance 0.369 vs 0.363), with no independent gain. Costs: persistent cache format v3 needs a rebuild; outputs are not bit-identical to 1.8.2; resident routed experts 9,300 vs 9,368 / 10,240. This round measured speed only; the 4 functional smoke checks and output-quality regression were not rerun. `SPLASH_PROFILE=m4air100` falls back to `1.0.0`; `m4air3/.2/.1` and official Homebrew 1.8.2 (`stock`) remain. Details: [Splash-fast M4 Air runtime](docs/en/splash-fast-m4-air.md). Version map: [VERSIONS](https://github.com/flying1574/splash-fast/blob/main/VERSIONS.md).

**Plan B (uncensored GGUF)** was also prepared and measured: AtomicChat Uncensored v6 AD-IQ4_XS + Inco DFlash2. On 2026-12-22, official Splash 1.9.1 and splash-fast 1.0.0 were compared at 256K, 24G, nvfp4 (8K/32K/64K/128K, ABBA, 2 rounds each, 512 output): official 1.9.1 cold TTFT medians were **19.45 / 92.80 / 190.66 / 401.73 s** and cold decode **50.6 / 47.3 / 39.9 / 36.4 tok/s**; versus 1.0.0, 8K cold TTFT was ~11.8% lower and 128K 3.7% lower, while 32K/64K sat inside fanless thermal drift. After restart, both still did a full prefill for the 128K near-miss follow-up. This is an uncensored GGUF alternative whose quality and safety properties differ from Plan A's QAT 5.2-bit; **it does not change the Plan A default**. On 2026-12-23, Inco and RadixArk drafts were compared on Splash-fast 1.0.1 (ABBA, 4 passes, 8K/32K/64K): GPU time per token 18.17 vs 17.91 ms, within thermal drift, so they are judged equivalent and Inco stays the default. Since 2026-12-27 `start-B.sh` defaults to Splash-fast 1.1.3, matching Plan A, with the ANE fixed off; `SPLASH_PROFILE=m4air112` falls back to 1.1.2, `m4air111` to 1.1.1 and `m4air101` to 1.0.1. On 1.1.2, the single-round 8K/32K cold TTFT was **18.38 / 78.50 s** and cold decode **69.9 / 62.0 tok/s**. Details: [Plan B (alternatives section 17)](docs/en/alternatives.md).

**Plan A 1.1.2 baseline (2026-12-27): Unsloth UD-Q4_K_M + Splash-fast 1.1.2 (daily engine now 1.1.5).** The main model is the two GGUF shards of `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`, with RadixArk DFlash2, nvfp4 KV, a 24G budget and the ANE off by default; the engine is Splash-fast `1.1.2-rc.1` (same engine code as the final `1.1.2`, mapped to upstream Splash 1.9.2). 8K/32K/64K used the default 128K context; 128K input used 256K context. Three cold/hot rounds per size, 512 output, `temperature=0`:

| Input | Actual prompt tokens | Cold TTFT | Cold prefill | Cold decode | Cold acceptance | Hot TTFT | Hot decode | Hot acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 18.15 s | 459 tok/s | 55.2 tok/s | 0.574 | 0.11 s | 57.4 tok/s | 0.598 |
| 32K | 32,994 | 76.48 s | 431 tok/s | 48.7 tok/s | 0.473 | 0.23 s | 49.5 tok/s | 0.462 |
| 64K | 65,912 | 159.70 s | 409 tok/s | 49.8 tok/s | 0.577 | 0.20 s | 55.4 tok/s | 0.573 |
| 128K | 131,651 | 358.37 s | 375 tok/s | 44.7 tok/s | 0.533 | 0.28 s | 44.8 tok/s | 0.547 |

Thermal state: 8K/32K stayed `nominal`, 64K crossed `nominal → fair`, and 128K was `fair` from the start; the historical 1.0.1 run was `fair` from 8K onward, so differences against 1.0.1 include thermal state. Matched-thermal ABBA against `1.1.1` (8K/32K, fresh cache per pass): symmetric mean cold TTFT 20.93 vs 21.66 s (8K), 91.95 vs 90.45 s (32K), prefill 400 vs 385 / 359 vs 365 tok/s — no stable difference: **upstream 1.9.2 gives no measurable single-request speed gain on this M4 with BF16 prefill**; its value here is upstream fixes/features while keeping the ANE ([Splash-fast section 3.11](docs/en/splash-fast-m4-air.md)). Memory: resident routed experts 9,460 / 10,240 (92%) at 128K context and 9,407 / 10,240 (91%) at 256K context, PLE 10,986 MiB on SSD, `system_pressure` normal, swap ~215 MiB. ANE quick check: 8K cold TTFT 17.68 → 16.42 (P1) → 14.51 s (P3); P3 pipelined all commands with 0 reruns, off by default. Quality regression was not rerun. Raw TSVs: `results/plan-a-fast112-unsloth-ud-q4-km-8-32-64k-3r.tsv`, `results/plan-a-fast112-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`, `results/plan-a-fast112-ane-8k-1r.tsv`, `results/plan-a-fast112-vs-111-abba.tsv`. Details: [Plan A](docs/en/plan-a-qat-splash.md).

**Current Plan A (2026-12-23): Unsloth UD-Q4_K_M + Splash-fast 1.0.1.** The main model changed from QAT 5.2-bit MLX (removed) to the two-shard `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`; the engine stays Splash-fast 1.0.1, with RadixArk DFlash2, nvfp4 KV and a 24G budget. 8K/32K/64K used the default 128K context; 128K input used 256K context (same 1.0.1 engine). Three cold/hot rounds per size, 512 output, `temperature=0`:

| Input | Actual prompt tokens | Cold TTFT | Cold prefill | Cold decode | Cold acceptance | Hot TTFT | Hot decode | Hot acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 21.23 s | 390 tok/s | 55.8 tok/s | 0.556 | 0.10 s | 54.2 tok/s | 0.596 |
| 32K | 32,994 | 107.11 s | 320 tok/s | 41.6 tok/s | 0.437 | 0.28 s | 41.9 tok/s | 0.520 |
| 64K | 65,912 | 194.47 s | 341 tok/s | 49.6 tok/s | 0.568 | 0.20 s | 47.4 tok/s | 0.539 |
| 128K | 131,651 | 394.89 s | 337 tok/s | 45.3 tok/s | 0.570 | 0.30 s | 35.1 tok/s | 0.400 |

The first 128K input attempt at default 128K context was rejected with `400 context_length_exceeded` (131,651 > 131,071 tokens); it was rerun with 256K context and three rounds completed; the failed request is excluded. Thermal state started `nominal` and moved to `fair` at the end of 8K round 2; 32K/64K/128K stayed `fair`. Initial 128K-context stats: resident experts 9,292 / 10,240, PLE 10,986 MiB, headroom ~877 MiB; after the 256K-context test headroom ~168 MiB, `system_pressure=normal`, swap ~418–426 MiB. Quality regression was not run. Raw data: `results/plan-a-fast101-unsloth-ud-q4-km-8-32-64-128k-3r.tsv` and `results/plan-a-fast101-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`. The QAT 5.2-bit conclusion and tables below are historical and not directly comparable to the current Unsloth model.

**2026-12-23 tuning check:** two more options were tested on the current setup, both without gain: `--expert-file-cache on` (expert decode hit rate is already 99.87%) and upstream PR #1417 (bit-exact tests pass on this GPU, but GPU time per cycle is 70.77 vs 71.12 ms). The daily launch keeps the flags above and adds no tuning flags. Also, under the default `--verify-rows auto` two greedy runs of the same build can differ; compare builds' outputs with `--verify-rows all`. Details: [Splash-fast section 3.7](docs/en/splash-fast-m4-air.md).

**2026-12-23 Prefill breakdown:** the GPU time of 8K/32K cold Prefill on 1.0.1 was split by matrix shape. The attention input projections (GDN + QSA) take about 26–27% of real time; routed expert GEMM plus expert loading about 52%. The former is the candidate part for the Neural Engine. Details: [Splash-fast section 3.8](docs/en/splash-fast-m4-air.md). Measured on this Mac: the ANE runs the GDN input projection 2.3× faster than the GPU, the ANE service holds about 130 MiB, and a fully busy ANE slows the GPU by 11–13%. The port is planned in three stages, stage 1 estimated at −9% 8K cold TTFT: [ANE prefill port design](docs/en/ane-prefill-design.md).

**2026-12-23 ANE stage 3 (P3) measured:** the splash-fast experimental branch `m4-air-ane-p3` pipelines the GDN projections across a layer's chunks so the ANE's time hides behind the GPU (`SPLASH_ANE_GDN_PIPELINE=1` on top of `SPLASH_ANE_GDN=1`). Against P1 on the same binary: 8K cold TTFT median a further −9.8%, 32K and 124K even, greedy output bit-identical to P1. Still an experimental branch; Plan A's default engine is unchanged. Details: [ANE prefill port design, section 10](docs/en/ane-prefill-design.md).

**2026-12-24 clean three-way comparison:** with Chrome closed, the same binary ran ANE off, P1 and P3 in a symmetric order. Cold TTFT against the ANE off: 8K P1 −9.7%, P1+P3 **−12.2%** (19.95 → 17.51 s); 32K P1 −13.0%, P1+P3 **−20.1%** (94.48 → 75.52 s). This replaces the earlier inferred −19% at 8K. Details: [ANE prefill port design, section 11](docs/en/ane-prefill-design.md).

**2026-12-24 ANE P3 30-minute agent stability test:** with the external disk on 40 Gb/s, P3 passed all 232 agent tasks over 30 minutes with no request errors; only 17% of ANE commands used the pipeline. Details: [ANE prefill port design, section 12](docs/en/ane-prefill-design.md).

**2026-12-24 ANE P3 under disk read stress:** at 40 Gb/s, with background reads saturating the external disk (about 3,000 MiB/s) and about 3.9K new tokens per turn so that 72% of ANE commands used the pipeline, P3 passed 86/87 over 30 minutes and ANE off 75/75. No bracket-only answer appeared; P3's one failure was a malformed tool call that did not reproduce in 6 replays. P3 still stays out of Plan A's defaults. Details: [ANE prefill port design, section 13](docs/en/ane-prefill-design.md).

**2026-12-24 decode breakdown (1.1.1, ANE off):** the GPU time of each verify cycle at 8K/32K/64K was split by matrix shape. The target model's dense Q8_0 projections take about 42–51% at about 85 GB/s effective bandwidth; routed expert GEMM takes 29–34% at 8K/32K at 85–100 GB/s. The largest matrix (the output head) reaches about 104 GB/s; bringing every dense projection to that level would save only about 7% of the cycle, so inferrax's `quant_simt_q512` is not ported. Details: [Splash-fast section 3.10](docs/en/splash-fast-m4-air.md).

**2026-12-23 ANE stage 1 (P1) measured:** the splash-fast experimental branch `m4-air-ane-p1` runs the 30 GDN input projections on the Neural Engine (enabled only by `SPLASH_ANE_GDN=1`). Same binary, switched on and off: 8K cold TTFT median −9.8%, 32K −6.6%, 128K −15.3% (400.04 → 338.71 s), decode unchanged; the cost is resident KV down from 159,744 to 114,688 tokens. It clears the 5% gate but stays an experimental branch; Plan A's default engine is unchanged. Details: [ANE prefill port design, section 9](docs/en/ane-prefill-design.md).

### Where to start
- **Deploy the recommended setup:** [Plan A](docs/en/plan-a-qat-splash.md)
- **Read why the daily engine is Splash-fast:** [Splash-fast 1.1.5 (1.1.4 / upstream 1.9.3 + PR #1633 + PM1 copy drafting; default-off ANE prefill; Glimmer/Pixtral support; 1.1.4 via `m4air114`, 1.1.3 / 1.1.2 / 1.1.1 / 1.0.1 fallbacks)](docs/en/splash-fast-m4-air.md)
- **See why it wins:** [At a glance](#at-a-glance) and [Why Plan A](#why-plan-a)
- **Compare the dead ends:** [Alternatives](docs/en/alternatives.md)
- **Read the Strata (Mac Metal) test:** [loads, but 8K stalls — No-Go](docs/en/alternatives.md)
- **Read the oMLX 0.8.6rc2 test:** [oQ4e, 20.5 tok/s at 8K — No-Go](docs/en/alternatives.md)
- **Read the Qwegn 0.53.0 test:** [50K cold 250.7 s, code 32.2 tok/s — No-Go](docs/en/alternatives.md)
- **Read the Pi-Agent v4.0 LoRA test:** [Splash `--lora`: 16K cold TTFT 50.8→101.3 s — No-Go](docs/en/alternatives.md)
- **Read the OXIL test (0.1.7 / 0.1.10):** [0.1.10 Direct Metal decode 8K–128K 39.3/32.2/33.7/33.8 tok/s, still behind Plan A at 8K–64K; 24 GiB rejects 64K+ — No-Go](docs/en/alternatives.md)
- **Read the LiteRT-LM Q3 test:** [runs 128K and returns facts, but decode 19–25 tok/s vs Plan A 28–50 — No-Go](docs/en/alternatives.md)
- **Read the Anemll Forge 0.2.1 test:** [24.3→6.5 tok/s decode at 8K→64K, tools/IAM/Go pass 4/4 — No-Go](docs/en/alternatives.md)
- **Read the PolyStrata 0.1.63 test:** [Qwen4 UD-IQ2_XS + DFlash2, decode 28.2 vs 49.6 tok/s at 8K — No-Go](docs/en/alternatives.md)
- **Read the Muse Glimmer 1.5 test:** [30B dense, 8K decode 12.2 tok/s, tool/vision OK — not the daily main model](docs/en/glimmer-1.5-test.md)
- **Reproduce the numbers:** [Methodology](docs/en/hardware-and-methodology.md) and [`results/`](results/)
- **Read the BF16 PLE experiment:** [BF16 PLE experiment](docs/en/bf16-ple-experiment.md) (no measurable quality/speed gain; not adopted)

## At a glance

| Plan | Stack | 8K cold / hot decode | 16K cold / hot decode | Server memory | Verdict |
|---|---|---|---:|---:|---|
| **A (current, 2027-01-01)** | Unsloth Dynamic v3.5 UD-Q4_K_XL (GGUF) + Splash-fast 1.1.5 (1.1.4 / upstream Splash 1.9.3 + PR #1633 + PM1; ANE off by default; Glimmer/Pixtral support) + RadixArk DFlash2 | **50.5 / 55.7** (1.1.5 ABBA mean; 1.1.4 single round 49.5/46.3; ANE p3 8K 48.2) | not tested (32K cold 47.1; see above) | 24G budget | ✅ current (old Q4_K_M removed; 1.1.5 is one-round ABBA, no full quality regression) |
| A (historical QAT 5.2-bit, removed) | QAT 5.2-bit MLX + Splash 1.9.1 / splash-fast 1.0.1 + RadixArk DFlash2 | **39.8–51.1 / 38.2–57.4** | **37.3–47.4 / 39.1–53.7** | 23.7 GiB | historical reference |
| Legacy B | mlx-community 4-bit + Splash + DFlash2 | 36.2–32.9 / 38.3–30.1 | 34.3 / 32.2 | 21.1 GiB | ❌ slower, removed |
| **B (uncensored)** | AtomicChat Uncensored v6 AD-IQ4_XS (GGUF) + official Splash 1.9.1 / splash-fast 1.0.0 + Inco DFlash2 | **50.6 / 56.0** (official 1.9.1) | — (not tested) | 22.7 GiB fixed runtime (24G budget) | ⚠️ 8K cold prefill gains; uncensored GGUF, alternative only, no quality/safety regression |
| C | ISTA IQ3_XXS + llama.cpp Metal + native MTP | 27.5 / — | 24.7 / — | 17.6 GiB | ⚠️ much lighter, 55–65% of A |
| G | Sushi 1.9.3 + STQ 3 bpw | 32.3–27.0 / 31.9–24.8 | 21.2 / 24.8 | ~16 GiB footprint | ❌ slower, removed |
| L1 | Swift MLX 4-bit, converted to BF16 scales/biases | 41.7–37.7 / 41.0–35.4 | 29.7 / — | — | ❌ slower, removed |
| — | Plan A with an Inco DFlash2 draft | 40.2 / 44.0 | — | — | ❌ draft only, slower (1.8.2 retest; 64K cold/hot 35.4/37.7) |
| — | OXIL 0.1.10 + existing QAT 5.2-bit + RadixArk DFlash2 | 39.3 / 40.0 | — | 21.9 GiB idle; peak 27.7–28.0 GB at 64–128K | ❌ slower at 8K–64K; 24 GiB rejects 64K+, removed |
| — | LiteRT-LM 0.21 Qwen4 Q3 Balanced (single `.litertlm`) | 24.8 / 25.0 | 23.0 / 22.7 | 14.1 GiB GPU + PLE SSD | ❌ slower, removed |
| — | Anemll Forge 0.2.1 + GSQ-RCO IQ2_S + ANE ShExp + MTP5 | 24.3 / 23.4 | — | 0.3–1.5 GiB dirty (mmap/UBC) | ❌ slower, removed |
| — | PolyStrata 0.1.63 + Qwen4 UD-IQ2_XS + DFlash2 | 28.2 / 28.4 | 27.4 / 27.1 | ~16.4 GiB GPU alloc / 24G RAM used | ❌ slower decode, removed |

A’s range spans the original 1.8.0 benchmark, the 1.8.1 retest and the 1.8.2 3-round retest; the fanless machine moves ±20–40% between sessions, so do not compare one sample across versions. The 1.8.2 retest used the 256K manual mode, 24G budget and default concurrency; raw rows are in `results/plan-a-1.8.2-256k.tsv`. Numbers are 512-output-token decode, temperature 0. “Cold/hot” means first request vs. the same request immediately replayed with a matching prefix cache (for LiteRT it is a follow-up turn in the same conversation — multi-turn KV reuse). Full per-size tables, TTFT, prefill, acceptance rates and caveats are in the linked documents. Single-run noise on this fanless machine is ±20–40%; treat one sample as a trend, not a score.


**Strata 0.2.30 (Qwen4 Compact, Mac Metal)** was tested after the table: it loads, but 2K runs at only 17.6 tok/s decode and 8K stalls the Qwen4 Metal prompt path; it is not a candidate. Details: [alternatives](docs/en/alternatives.md).

**Strata 0.2.33 re-test (2026-12-17)**: latest Terminal 0.2.33 / Metal engine 0.1.83 + Compact v3 + MTP completes 8K without the old stall/SIGABRT, but 2K cold TTFT is **48.9 s** / decode **29.9 tok/s** (Plan A 5.69 s / 47.4), and 8K cold prompt read is **200.1 s** / decode **28.8 tok/s** (Plan A median TTFT 22.29 s / 49.6); hot decode is ~29–30 tok/s. Qwen4 on this Mac only runs MTP; the launch log states `DFlash2 is for Qwen3.8-Flash-Next only`. 2K/8K are enough for **No-Go**; 16K/32K were not run. Strata and its model files were removed; only Plan A remains.

**oMLX 0.8.6rc2 (native Mac engine, oQ4e)** was also tested: 8K reaches 20.5 tok/s with Lightning MTP and 16.4 with DFlash2, because the 34.4 GB model forces PLE to SSD; Plan A is 46.4. oQ3h would only add ~4 GB headroom and does not fix the PLE bottleneck. Details: [alternatives](docs/en/alternatives.md).

**Qwegn 0.53.0 (QAT QWP_4 + DFlash2, native Apple Silicon)** was tested at 128K: 50K tool task cold TTFT **250.7 s**, hot replay **0.96 s**; 8K cold **71.3 s**, hot **0.16 s**; 177-token code generation **32.2 tok/s**. Tool/IAM/SCP smoke passed 4/4 and generated unittests passed, but cold prefill and decode are slower than Plan A. Qwegn’s M5 Max numbers do not carry over to this 10-core M4 Air. Details: [alternatives](docs/en/alternatives.md).

**Pi-Agent v4.0 LoRA on Plan A via Splash 1.8.1 `--lora`** was also tested at 256K: the PEFT adapter loaded into the runtime model on the QAT 5.2-bit base, but 8K cold TTFT rose **23.51→36.72 s**, 8K cold decode fell **47.6→31.2 tok/s**, 16K cold TTFT rose **50.82→101.25 s**, and 50K tool cold TTFT rose **234.36→316.29 s**. Tool/IAM/SCP smoke stayed 3/4 (IAM JSON failed in both arms); one code-generation check went FAIL→PASS. Verdict: **No-Go**; the adapter was removed and Plan A restored. Details: [alternatives](docs/en/alternatives.md).

**harness-hub LoRAs** (attention-only, 26 MB) were tested on real omp agent tasks (pagination fix, TTL+LRU cache, IAM policy; 128K, `m4air.4`, ABBA). `pi-adapted` did not save tokens: total output **+15%**, wall time **+9%**. `omp-adapted-xhigh-preview` cut total output **−43%** and wall time **−37%** with 6/6 success; at 64K/128K under the same thermal state cold TTFT was −3% to −1% and decode −4% to 0%, with needle retrieval 8/8 correct. Verdict: **omp-preview is an opt-in switch, `SPLASH_LORA=omp`, off by default** (2 rounds per task, a preview release, and enabling it needs one cold prefill into a separate cache). Details: [alternatives §9.1](docs/en/alternatives.md).

**OXIL 0.1.7 with Plan A's existing QAT 5.2-bit + RadixArk DFlash2** loaded the weights (`qwen4_moe`, DFlash2 on, MTP off) and passed basic smoke tests, but at a 24 GiB ceiling its 8K–128K cold decode was **24.0 / 20.7 / 19.4 / 18.4 tok/s** and 128K cold TTFT was **761.5 s** with `memory_pressure=hard`. A 2026-12-20 retest with **OXIL 0.1.10** (Direct Metal decode) raised cold decode to **39.3 / 32.2 / 33.7 / 33.8 tok/s** and 128K cold TTFT to **669.5 s**, but 8K–64K stayed 7–21% slower than Plan A, 128K TTFT stayed ~60% slower, and at a 24 GiB ceiling 64K/128K were rejected (`memory ceiling reached (23.14 GiB / 24.00 GiB)`); the default 26 GiB ceiling needed peaks of 27.7–28.0 GB with `memory_pressure=hard`. Verdict: **No-Go** on this 32 GB M4 Air; OXIL, its Homebrew `mlx 0.33.0` dependency and caches were removed and Plan A restored. Details: [alternatives](docs/en/alternatives.md).

**LiteRT-LM 0.21 with Qwen4 Q3 Balanced** loaded through native Metal and passed 128K conversation-cache retrieval, tool calling and code generation, with stable memory (about 30% system memory free after load, swap flat). But even with `reasoning_effort=none` it was slower than Plan A at every size: 8K cold decode **24.8 vs 49.6 tok/s**, 16K **23.0 vs 45.7**, 64K **21.1 vs 36.7**, 128K **19.0 vs 27.8** (cold TTFT **826.3 s vs 418.2 s**). No speculative decoding is implemented. Verdict: **No-Go** as a Plan A replacement on this 32 GB M4 Air; model and runtime were removed. Details: [alternatives](docs/en/alternatives.md).

**Anemll Forge 0.2.1 (Qwen4-35B-A3B GSQ-RCO IQ2_S + ANE ShExp + MTP5)** loaded 26.99 GB of weights in about 20 s (including one-time ANE compile) with low dirty footprint via zero-copy mmap/UBC (0.3–1.5 GiB, swap flat ≈886 MiB, 38–90% system memory free); tool/IAM/Go smoke passed 4/4 when thinking was off. But on this 10-core M4 Air (Metal 4 NAX=0) decode fell from **24.3 tok/s at 8K to 13.5 at 32K and 6.5 at 64K** (Plan A: 49.6 / 34.7 / 36.7), and cold TTFT was **36.1 / 208.0 / 608.8 s** (Plan A: 22.3 / 121.7 / 259.9 s). 128K was not benchmarked because the 64K result was already decisive. Verdict: **No-Go**; engine and 27 GB model were removed. Details: [alternatives](docs/en/alternatives.md).

**Unsloth Qwen4-35B-A3B-GGUF `UD-Q4_K_M` + Splash 1.8.2** was tested at 128K (24G, nvfp4, RadixArk DFlash2). Initial 3-round medians were 8K/16K/32K cold **56.7 / 49.3 / 38.5 tok/s**, with 64K cold **30.6** (range 30.5–54.0, acceptance-driven). An isolated 5-round rerun with other apps closed gave cold TTFT **20.4 / 43.4 / 95.6 / 211.9 s** and cold decode **51.6 / 54.8 / 43.5 / 44.2 tok/s** at 8K/16K/32K/64K; cold TTFT stayed within 2–5%, swap flat at 284 MB, 40/40 requests completed, but 64K cold decode still ranged **33.9–48.2** (acceptance 0.377–0.664), so speed is not fully stable. Long-context retest (272K cap): 64K/128K cold **41.5 / 37.3 tok/s**, 256K in 2 rounds **24.8 tok/s** (cold TTFT 17.4–19.6 min, hot 1.95 s). Tool/IAM/Go smoke passed 4/4, but there was no full capability regression; verdict: **do not replace Plan A**, and the test model/cache were removed. Details: [alternatives](docs/en/alternatives.md).

**ISTA-DASLab GSQ-RCO `Q3_K` + Q8_0 n-gram + Splash 1.8.2** was also tested (128K, 24G, nvfp4, RadixArk DFlash2, separate cache): 8K cold/hot decode **62.2 / 60.0 tok/s** (Plan A 49.6 / 51.3, about **+25% / +17%**); but 16K/64K cold medians 41.9 / 33.6 were below A's 45.7 / 36.7, 32K 38.6 was slightly higher, and acceptance was generally lower than A. TSV `pressure` (system memory free) was 17–28% vs Plan A ~13–14%, swap 589.88 MB vs 855.38 MB, giving more memory headroom. Tool/IAM/Go smoke passed 4/4, but Q3_K quality was not fully regression-tested; verdict: **do not replace Plan A** — faster at 8K with more headroom, no consistent advantage at 16K/64K. Model, n-gram table, cache and service were removed. Details: [alternatives](docs/en/alternatives.md).

**ISTA-DASLab GSQ-RCO `IQ3_XXS` + Q8_0 n-gram + Splash 1.8.2** was also tested (128K, 24G, nvfp4, RadixArk DFlash2): 8K cold/hot medians **52.3 / 50.0 tok/s** (Plan A 49.6 / 51.3), 16K **39.7 / 48.0** (A 45.7 / 48.5), 32K **48.0 / 38.1** (A 34.7 / 34.1), 64K **29.8 / 37.4** (A 36.7 / 31.2); results were mixed across cold/hot and acceptance varied widely. System memory free was 16–27% vs A ~13–14%, swap 589.88 MB vs 855.38 MB. Functional smoke was **3/4**: `s3_list_objects`, IAM JSON and Go fix passed, but `read_file` refused to call the tool twice (“我无法直接调用工具”). Verdict: **not a default replacement for Plan A**; the test model, service and temp cache were removed. Details: [alternatives](docs/en/alternatives.md).

**PolyStrata 0.1.63 (`strata-poly` Metal) + Qwen4 `UD-IQ2_XS` + DFlash2** was tested at 128K on this M4 Air (source build commit `b5605db`, 2 cold/hot rounds at 8K/16K/32K, 512 output). Even with all 10,240 routed experts in GPU memory (9.6 GiB) and DFlash2 active (Q8_0, 5 layers), cold decode was **28.2 / 27.4 / 24.8 tok/s** versus Plan A's **49.6 / 45.7 / 34.7** (about 28–45% slower); hot decode was 28.4 / 27.1 / 24.7. Cold TTFT was 23.37 / 48.82 / 104.06 s versus Plan A 22.29 / 53.38 / 121.69 s (8K slower, 16K/32K faster); acceptance was 0.53–0.60 and memory pressure stayed normal. The tested UD-IQ2_XS is a 2-bit model with lower quality than QAT 5.2-bit, and 64K/128K plus tool/IAM/Go regression were not run because the 32K decode result was already decisive. Verdict: **No-Go**; test engine/model/cache were removed and Plan A was untouched. Details: [alternatives](docs/en/alternatives.md). Raw rows: `results/polystrata-0.1.63-metal-qwen4-ud-iq2_xs-dflash2-128k.tsv`.

## Why Plan A

The reasons below apply to the historical QAT 5.2-bit baseline only; the current Unsloth `UD-Q4_K_XL` (v3.5) model has not had a full quality regression and follows different quantization.

1. **Higher draft acceptance.** QAT 5.2-bit + RadixArk DFlash2 accepts 0.42–0.65 of drafted tokens; the 4-bit community model only reaches 0.27–0.32, which erases its smaller weight-read advantage.
2. **Sensitive layers keep higher precision.** QAT keeps 6-bit expert tiers instead of uniform PTQ, and the model still ships the MTP head.
3. **Splash streams the rest well.** With a 24 GiB budget it keeps 9,090–9,142 of 10,240 expert slots resident (~89%) and streams the 12.2 GiB PLE table from local storage; 128K is the daily context, 256K is a manual mode.

## Quick start (Plan A)

```bash
git clone https://github.com/YOUR_GITHUB_NAME/qwen4-35b-a3b-m4-32gb-bench.git
cd qwen4-35b-a3b-m4-32gb-bench

# Plan A default runtime: splash-fast 1.1.5 (1.1.4 / upstream 1.9.3 + PR #1633 + PM1 copy drafting from Sparrow, default-off ANE GDN prefill; Glimmer/Pixtral support)
VER=1.1.5
DL=splash-$VER-arm64-macos26.tar.gz
mkdir -p engines/splash-$VER
curl -fL -o "/tmp/$DL" "https://github.com/flying1574/splash-fast/releases/download/$VER/$DL"
curl -fL -o "/tmp/$DL.sha256" "https://github.com/flying1574/splash-fast/releases/download/$VER/$DL.sha256"
test "$(tr -d '[:space:]' < "/tmp/$DL.sha256")" = "$(shasum -a 256 "/tmp/$DL" | awk '{print $1}')"
tar -xzf "/tmp/$DL" -C engines/splash-$VER --strip-components=1
# Optional official fallback: brew install incoai/tap/splash
python3 -m pip install -U "huggingface_hub[cli]"

mkdir -p models/unsloth-qwen4-35b-a3b-gguf/UD-Q4_K_XL
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-Q4_K_XL/*" \
  --local-dir models/unsloth-qwen4-35b-a3b-gguf
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/dflash2-radixark

SPLASH_API_KEY='change-me' ./scripts/start-plan-a.sh 128K
```

Then point any OpenAI-compatible client at `http://127.0.0.1:18800/v1` with model name `qwen4`.

- Daily 128K: `./scripts/start-plan-a.sh`; default `SPLASH_PROFILE=m4air` (Splash-fast 1.1.5, ANE off; 1.1.4 fallback via `SPLASH_PROFILE=m4air114`, 1.1.3 fallback via `SPLASH_PROFILE=m4air113`), `1.1.2` fallback via `SPLASH_PROFILE=m4air112`, `1.1.1` fallback via `SPLASH_PROFILE=m4air111`, `1.0.1` via `m4air101`, `1.0.0` via `m4air100`, official Homebrew 1.8.2 via `SPLASH_PROFILE=stock`. Upstream 1.9.3 upgrades and encrypts the persistent cache, so 1.1.4 rebuilds it once on first start.
- ANE prefill: `ANE=p3 ./scripts/start-plan-a.sh` (on 1.1.1, 8K/32K cold TTFT about −12% / −20%; on 1.1.2-rc.1, 8K 17.68 → 14.51 s; resident KV down to about 114,688 tokens; active only when `/status` shows `ane_gdn.state: on`). See [ANE prefill port design](docs/en/ane-prefill-design.md).
- Large-context mode: `./scripts/start-plan-a.sh 256K`; 256K cold prefill is ~16 minutes, so prefix caching matters.
- Optional LoRA: `SPLASH_LORA=omp ./scripts/start-plan-a.sh` (off by default; adapters go in `models/lora/`, and LoRA runs use a separate cache `cache/splash-lora-*`; see [alternatives §9.1](docs/en/alternatives.md)).
- Stop: `./scripts/start-plan-a.sh stop`.

### Run the benchmark

```bash
export SPLASH_API_KEY='change-me'
BASE=http://127.0.0.1:18800 MODEL=qwen4 SIZES="8 16 32" ROUNDS=3 \
  ./scripts/bench-daily.sh
```

The script writes a TSV: prompt/cached/completion tokens, TTFT, prefill tok/s, decode tok/s, total seconds, drafted/accepted tokens, acceptance rate, memory pressure and swap. See [methodology](docs/en/hardware-and-methodology.md).

## Repository layout

```
README.md / README.zh-CN.md       English / 中文 overview
docs/en/, docs/zh-CN/             hardware + methodology, Plan A, Splash-fast runtime, alternatives
results/                          raw 512-token benchmark TSVs
scripts/start-plan-a.sh       reproducible Plan A launcher
scripts/bench-daily.sh        cold/hot benchmark harness
```

- [Hardware & methodology](docs/en/hardware-and-methodology.md) · [硬件与测评口径](docs/zh-CN/hardware-and-methodology.md)
- [Plan A deployment & results](docs/en/plan-a-qat-splash.md) · [方案 A 部署与结果](docs/zh-CN/plan-a-qat-splash.md)
- [Splash-fast: the M4 Air runtime for Plan A](docs/en/splash-fast-m4-air.md) · [Splash-fast：方案 A 的 M4 Air 运行时](docs/zh-CN/splash-fast-m4-air.md)
- [Alternatives: B/C/G/L1, drafts, engines and runtime LoRA](docs/en/alternatives.md) · [其他方案：B/C/G/L1、草稿、其他引擎与运行时 LoRA](docs/zh-CN/alternatives.md)
- [Splash optimization investigation: profile, per-kernel census, acceptance variance and rejected trials](docs/en/splash-optimization-investigation.md) · [Splash 优化调查记录：profile、逐 kernel 归因、接受率波动与已排除试验](docs/zh-CN/splash-optimization-investigation.md)

## Models and engines

| Item | Original link |
|---|---|
| Current Plan A model (2026-12-23) | <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF> |
| DFlash2 draft (RadixArk) | <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2> |
| Splash (upstream) | <https://github.com/incoai/splash> |
| Splash-fast (Plan A default runtime) | <https://github.com/flying1574/splash-fast> · <https://github.com/flying1574/splash-fast/releases/tag/1.1.5> |
| PolyStrata engine (tested alternative) | <https://github.com/simplexai-labs/PolyStrata> |
| Plan B (uncensored) model | <https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF> |
| Legacy Plan B model (removed) | <https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit> |
| Historical Plan A model (QAT 5.2-bit, removed) | <https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX> |
| ISTA Qwen4 GSQ-RCO Q3_K / IQ3_XXS / Q8_0 n-gram | <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> |
| Plan C model / PLE | <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> |
| Inco DFlash2 draft | <https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2> |
| Qwegn model | <https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP_4> |
| Qwegn DFlash2 draft | <https://huggingface.co/qwegnai/Qwen4-35B-A3B-DFlash2-QWP_4> |
| Qwegn engine | <https://github.com/qwegnai/qwegn/releases/tag/v0.53.0> |
| Pi-Agent v4.0 LoRA | <https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA> |
| harness-hub pi-adapted / omp-preview LoRA | <https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted> · <https://huggingface.co/harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview> |
| OXIL engine | <https://github.com/zach0028/oxil/releases/tag/v0.1.10> |
| LiteRT-LM Qwen4 Q3 Balanced | <https://huggingface.co/litert-community/Qwen4-35B-A3B> |
| Anemll Forge engine (qwen4-35B branch) | <https://github.com/Anemll/anemll-forge/tree/qwen4-35B> |
| Anemll Forge Qwen4 weights | <https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE> |

The Sushi, Swift, Qwegn, Pi-Agent, OXIL, LiteRT, Anemll, ISTA Q3_K, ISTA IQ3_XXS and PolyStrata test artifacts were removed after testing; the Sushi and Swift original URLs were not retained. The other links are retained in the table above; all measurements and configuration are recorded in [alternatives](docs/en/alternatives.md). The current Plan A Unsloth Dynamic v3.5 `UD-Q4_K_XL` model is retained locally (the old `UD-Q4_K_M` was removed). The splash-fast release is retained on GitHub as the Plan A runtime; only its local runtime archive is installed under `engines/`, with no model weights.




## Measurement scope

- Machine: MacBook Air (M4, 13-inch), 32 GB unified memory, 10-core CPU / 10-core GPU, fanless, macOS 27.2.1.
- Server budget: `--max-memory 24G`; context 128K for daily runs.
- 512 completion tokens, `temperature=0`, streaming; decode excludes TTFT.
- Cold: unique nonce breaks prefix matching; hot: identical request replayed immediately.
- The 2026-12-23 current Unsloth run used three rounds at 8K/32K/64K/128K with 512 output; 128K input ran at 256K context. Historical QAT 1.8.x 128K/256K rows are single long-context samples with 320 output tokens.
- No hardware identifiers, network addresses, user names or API keys are recorded.

## Caveats

- This is one fanless laptop. Thermal state moves between `nominal` and `fair`; sustained runs lose 10–20%.
- DFlash acceptance fluctuates 0.36–0.65 between rounds, so decode can move ±20–40% without any config change.
- Long-context cold prefill is the real bottleneck: 50K ≈ 2.5 min, 128K ≈ 7 min, 256K ≈ 16 min.
- Thinking tokens consume `max_tokens`; small budgets (≤256) can produce empty answers or missing tool calls. That is a budget issue, not a model capability issue.

Models and engines keep their own licenses; this repository only contains notes, scripts and measured numbers. Reuse freely.
