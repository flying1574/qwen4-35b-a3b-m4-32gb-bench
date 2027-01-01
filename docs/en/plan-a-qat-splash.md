# Plan A: Splash-fast 1.1.5 + RadixArk DFlash2 (current model: Unsloth UD-Q4_K_XL)

> 中文版：[方案 A 部署与结果](../zh-CN/plan-a-qat-splash.md)
>
> **2027-01-01 update:** the engine is upgraded to **Splash-fast 1.1.4** (upstream Splash 1.9.3: Qwen GDN alignment, expert prefetch, ANE FFN startup fix, Muse Glimmer / Pixtral support, strict tool schemas, encrypted SSD cache; PM1 copy drafting and default-off ANE GDN prefill kept). The persistent cache is rebuilt once on first start; `1.1.3` remains as `SPLASH_PROFILE=m4air113`. The top of section 4 has the 1.1.4 measurements; the 1.1.3 single-round result is kept as history.
>
> **2027-01-01 1.1.5 update:** adds upstream PR #1633 Streamed MoE Chained Execution on top of 1.1.4. ABBA cold decode 8K/32K/64K 42.20→50.50 / 43.40→47.10 / 47.50→50.30 tok/s (+19.7% / +8.5% / +5.9%); `--verify-rows all` outputs are bit-identical; 1.1.4 falls back via `m4air114`. See [Splash-fast 3.15/3.16](splash-fast-m4-air.md).
>
> **2027-01-02:** follow-up upstream PR #1617 / #1693 / #1627 / #1684 tested on 1.1.5 showed no stable gain and were not promoted; PR #1609 and the Muse Glimmer direction were cancelled. See [Splash-fast section 3.17](splash-fast-m4-air.md).
>
> **2026-12-29 update:** Plan A's main model switched from `UD-Q4_K_M` to **Unsloth Dynamic v3.5 `UD-Q4_K_XL`** (`unsloth/Qwen4-35B-A3B-GGUF`, updated 2026-12-28). The old `UD-Q4_K_M` was removed from this machine; the engine stays Splash-fast 1.1.3, draft RadixArk DFlash2, KV `nvfp4`, 24G budget. The new-model measurements are at the top of section 4; Q4_K_M results are kept as history.
>
> **2026-12-27 update:** the engine is upgraded to **Splash-fast 1.1.3** (1.1.2 / upstream Splash 1.9.2 plus PM1 copy drafting ported from Sparrow; default-off ANE GDN prefill kept; model weights, KV and persistent cache format unchanged). Section 4 keeps the 1.1.2 8K–128K three-round baseline; see [Splash-fast section 3.12](splash-fast-m4-air.md) for the PM1 coding measurements.
>
> **2026-12-23 update:** Plan A's main model has changed from QAT 5.2-bit MLX (model removed) to the two-shard **Unsloth `Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`** model. Sections 1–3 describe the current setup; section 4 lists the 2026-12-23 current-model run first and keeps the historical QAT 5.2-bit results for reference. Do not compare the two model families directly.

This is the current daily configuration on this machine.

## 1. Stack

| Part | Choice | Link |
|---|---|---|
| Engine | Splash-fast 1.1.5 (based on 1.1.4 / upstream Splash 1.9.3 + upstream PR #1633 chained MoE; keeps PM1 copy drafting from Sparrow (`SPLASH_COPY_TRACK` default 2), default-off ANE GDN prefill and Glimmer/Pixtral support; [Splash-fast runtime](splash-fast-m4-air.md)) | <https://github.com/flying1574/splash-fast/releases/tag/1.1.5> |
| Main model | `unsloth/Qwen4-35B-A3B-GGUF` · `UD-Q4_K_XL` (Unsloth Dynamic v3.5, 2 shards, ~36.62 GB) | <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF> (the ModelScope mirror has no v3.5 update yet) |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2` (753 MiB) | <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2> |
| KV | `nvfp4` (trained 4-bit KV) | — |
| Context | 128K daily, 256K manual | — |
| Memory budget | 24 GiB | — |

The current main model is Unsloth Dynamic v3.5 GGUF `UD-Q4_K_XL`: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (25,096,552,544 bytes, SHA-256 `a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce`) and `...00002-of-00002.gguf` (11,520,258,240 bytes, SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`, the IQ4_NL engram table), **36,616,810,784 bytes (~36.62 GB)** total; the PLE table streams from local storage. The old `UD-Q4_K_M` shards were removed from this machine; the historical QAT 5.2-bit MLX model was removed on 2026-12-23. `--language-only` skips the vision tower; speculative decoding still uses RadixArk DFlash2.

## 2. Install and download

```bash
# Default Plan A engine: download/extract 1.1.5 into engines/splash-1.1.5/ first (see splash-fast-m4-air.md)
# 1.1.5 = 1.1.4 + upstream PR #1633 (Streamed MoE Chained Execution; PM1 copy drafting, default-off ANE GDN prefill, Glimmer/Pixtral kept).
# 1.0.x / 1.1.x use persistent cache format v3; the old 23-25G v2 cache is not reused and the first long session needs a rebuild.
# Fallback to 1.1.2: SPLASH_PROFILE=m4air112 ./scripts/start-plan-a.sh; fallback 1.1.1: m4air111, 1.0.1: m4air101, 1.0.0: m4air100
# Official Homebrew 1.8.2 is only needed for the stock fallback:
# brew install incoai/tap/splash
python3 -m pip install -U "huggingface_hub[cli]"

mkdir -p models/unsloth-qwen4-35b-a3b-gguf models/dflash2-radixark
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-Q4_K_XL/*" \
  --local-dir models/unsloth-qwen4-35b-a3b-gguf
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/dflash2-radixark
```

ModelScope mirrors are usually faster in mainland China, but as of 2026-12-29 the mirror does not have Dynamic v3.5 `UD-Q4_K_XL` yet; download the new model from Hugging Face and verify the SHA-256 above. The second shard is the same IQ4_NL engram table, so an existing copy can be reused if the filename and split number match.

## 3. Launch

```bash
SPLASH_API_KEY='change-me' ./scripts/start-plan-a.sh 128K
```

The launcher defaults to `SPLASH_PROFILE=m4air` (Splash-fast 1.1.5: 1.1.4 / upstream Splash 1.9.3 + PM1 copy drafting + PR #1633, ANE off; default `--activations auto` still runs BF16 prefill on this M4); fall back to `1.1.4` with `SPLASH_PROFILE=m4air114`, `1.1.3` with `SPLASH_PROFILE=m4air113`, `1.1.2` with `SPLASH_PROFILE=m4air112`, `1.1.1` with `SPLASH_PROFILE=m4air111`, `1.0.1` with `m4air101`, `1.0.0` with `m4air100`, or official Homebrew 1.8.2 with `SPLASH_PROFILE=stock`. Turn on the ANE prefill with `ANE=p3` (on 1.1.1, 8K/32K cold TTFT about −12% / −20%; on 1.1.2-rc.1, 8K cold TTFT 17.68 → 14.51 s, resident KV down to about 114,688 tokens; see [ANE prefill port design](ane-prefill-design.md) and [Splash-fast notes](splash-fast-m4-air.md)). Optional runtime LoRA uses `SPLASH_LORA=omp` (off by default, separate cache directory; see [alternatives section 9.1](alternatives.md)). Note that `1.0.1` moves to persistent cache format v3, so the old v2 cache in `cache/splash` is not reused; upstream 1.9.2 (`1.1.2`) empties every persistent cache once, so the first long session needs a rebuild.

Equivalent core command:

```bash
splash serve \
  --model local/qwen4-unsloth-ud-q4-k-xl \
  --model-dir "$PWD/models/unsloth-qwen4-35b-a3b-gguf/UD-Q4_K_XL" \
  --draft-model "$PWD/models/dflash2-radixark" \
  --language-only --offline \
  --host 0.0.0.0 --port 18800 \
  --max-memory 24G --max-context 128K \
  --kv-format nvfp4 --cached-states exact \
  --persistent-cache --cache-dir cache/splash --max-cache-disk 24G \
  --served-model-name qwen4 --announce-served-name
```

Why these flags:

- `--max-memory 24G`: higher values are clamped on a 32 GB Mac; 24G leaves macOS enough room.
- `--kv-format nvfp4`: clearly faster than int8 at 8K on this machine (table below).
- `--cached-states exact`: bf16 state was tested and hurt draft acceptance at 16K; see tuning.
- `--persistent-cache`: keeps prefixes across restarts; hot TTFT 0.1–0.3 s.
- `--language-only`: frees memory for experts; this machine only serves text.
- Other flags (`--expert-file-cache`, `--verify-rows`, `--ple-memory`, `--ple-file-cache`, `--state-format`, `--max-concurrent-requests`) are not passed; engine defaults apply. None gave a stable gain on this machine (section 6). The launcher exposes same-named optional environment variables for A/B runs and diagnostics only.

Note: when `bench-daily.sh` constructs a 128K input, its actual prompt is about 131,651 tokens, above the 128K-context input cap of 131,071 tokens. Testing 128K input requires `./scripts/start-plan-a.sh 256K` (still the same Splash-fast 1.1.2 engine).

## 4. Results (512 output, temperature 0)

### 1.1.5: Unsloth UD-Q4_K_XL + Splash-fast 1.1.5 (2027-01-01, ABBA)

Configuration: Splash-fast 1.1.5 (1.1.4 + PR #1633 chained MoE, PM1 copy drafting on by default, ANE off), `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (Dynamic v3.5), RadixArk DFlash2, `--max-memory 24G`, `--kv-format nvfp4`, `--cached-states exact`, `--language-only --offline`, 128K context, 512 output, `temperature=0`. ABBA order `1.1.4 → 1.1.5 → 1.1.5 → 1.1.4`, fresh server/cache per pass.

| Input | Cold decode 1.1.4 → 1.1.5 | Cold change | Hot decode 1.1.4 → 1.1.5 | Hot change |
|---:|---:|---:|---:|---:|
| 8K | 42.20 → 50.50 tok/s | **+19.7%** | 52.35 → 55.70 tok/s | +6.4% |
| 32K | 43.40 → 47.10 tok/s | **+8.5%** | 44.85 → 38.40 tok/s | −14.4% |
| 64K | 47.50 → 50.30 tok/s | **+5.9%** | 39.40 → 48.90 tok/s | +24.1% |

Cold TTFT means: 8K 20.13 → 20.39 s, 32K 82.03 → 84.77 s, 64K 169.43 → 176.62 s (inside thermal drift; needs a rerun); `--verify-rows all` output is identical to 1.1.4. Raw data: `results/plan-a-fast114-vs-pr1633-abba.tsv`.

### 1.1.4 single-round baseline: Unsloth UD-Q4_K_XL + Splash-fast 1.1.4 (2027-01-01, single round)

Configuration: Splash-fast 1.1.4 (PM1 copy drafting on by default, ANE off), `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (Dynamic v3.5, updated 2026-12-28), RadixArk DFlash2, `--max-memory 24G`, `--kv-format nvfp4`, `--cached-states exact`, `--language-only --offline`, 128K context, 512 output, `temperature=0`. The old `UD-Q4_K_M` was removed.

| Input | Actual prompt tokens | Cold TTFT | Cold prefill | Cold decode | Cold acceptance | Hot TTFT | Hot decode | Hot acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 19.95 s | 417 tok/s | 49.5 tok/s | 0.584 | 0.10 s | 46.3 tok/s | 0.475 |
| 32K | 32,994 | 86.80 s | 380 tok/s | 36.1 tok/s | 0.386 | 0.24 s | 38.0 tok/s | 0.421 |

Raw data: `results/plan-a-fast114-q4kxl-8-32k-1r.tsv`. Startup log: resident routed experts **8,807 / 10,240 (86%)** at 128K context, PLE `per_layer_token_embd.weight` 10,986 MiB streams from local storage, `memory_governor.headroom` about 648–874 MiB, `system_pressure=normal`, swap about 201.69 MB; prefill expert read hit rate about 86.7%.

This is a **single-round** cold/hot smoke, not a three-round baseline; pressure after the run was about 11–13%. Against the old `UD-Q4_K_M` (1.1.2 three-round 8K/32K cold TTFT 18.15/76.48 s, cold decode 55.2/48.7 tok/s), the new model is currently slower in this single round; the visible difference is the larger Q4_K_XL file (36.62 GB vs 35.18 GB), with resident experts dropping from about 9,460 to 8,807. Unsloth's v3.5 claim is quality/reasoning length (Terminal Bench 4.1 etc.); this machine has not run a full Coding/Agent quality regression, so that claim is not a local measurement.

- `ANE=p3` 8K single round: cold TTFT **16.90 s**, Prefill **493 tok/s**, cold Decode **48.2 tok/s**, accept **0.536**; hot TTFT 0.13 s, hot Decode **54.6 tok/s**, accept 0.567; `/status` `ane_gdn.state=on`, pipelined true, 2 commands, 120 evaluations, 0 reruns. Raw data: `results/plan-a-fast114-ane-p3-8k-1r.tsv`.
- The 1.1.3 single-round smoke (8K/32K cold TTFT 21.64/81.77 s, cold Decode 49.6/40.1 tok/s) is kept in `results/plan-a-fast113-q4kxl-8-32k-1r.tsv`; 1.1.4 adds upstream 1.9.3 fixes, and single-round numbers are not evidence of a stable version gain.

### 1.1.2 baseline: Unsloth UD-Q4_K_M + Splash-fast 1.1.2 (2026-12-27, 3 rounds)

> The daily engine is now **1.1.5** (1.1.4 + PR #1633) (1.1.2 + Sparrow PM1 copy drafting); on the pure rename coding task, PM1 measured mean decode **+18.0%** with **6/6 identical** final output — see [Splash-fast section 3.12](splash-fast-m4-air.md). The table below keeps the 1.1.2 8K–128K long-context baseline.

Configuration: Splash-fast `1.1.2-rc.1` (same engine code as the final `1.1.2`), `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`, RadixArk DFlash2, `--max-memory 24G`, `--kv-format nvfp4`, `--cached-states exact`, `--language-only --offline`, 512 output, `temperature=0`. 8K/32K/64K used the default 128K context; the 128K input (131,651 tokens) used 256K context. Three cold requests (unique nonce) and an immediately replayed hot request per round; TTFT, decode and acceptance are medians; prefill is the three-round mean.

| Input | Actual prompt tokens | Cold TTFT | Cold prefill | Cold decode | Cold acceptance | Hot TTFT | Hot decode | Hot acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 18.15 s | 459 tok/s | 55.2 tok/s | 0.574 | 0.11 s | 57.4 tok/s | 0.598 |
| 32K | 32,994 | 76.48 s | 431 tok/s | 48.7 tok/s | 0.473 | 0.23 s | 49.5 tok/s | 0.462 |
| 64K | 65,912 | 159.70 s | 409 tok/s | 49.8 tok/s | 0.577 | 0.20 s | 55.4 tok/s | 0.573 |
| 128K | 131,651 | 358.37 s | 375 tok/s | 44.7 tok/s | 0.533 | 0.28 s | 44.8 tok/s | 0.547 |

Three-round cold ranges: 8K TTFT 17.81–18.45 s / decode 49.1–66.2 tok/s / acceptance 0.425–0.618; 32K 75.73–77.29 s / 47.8–56.2 / 0.442–0.581; 64K 158.39–166.08 s / 49.8–53.2 / 0.511–0.600; 128K 332.78–362.82 s / 43.2–48.0 / 0.482–0.613.

Process: 8K/32K/64K ran three rounds at 128K context; when 128K input was included in that same pass, all three requests were rejected by the default 128K context limit (`prompt exceeds the context window: 131651 tokens > 131071 maximum input tokens`). Those invalid rows were dropped from `plan-a-fast112-unsloth-ud-q4-km-8-32-64k-3r.tsv`, and 128K was rerun separately with `256K` context. Thermal state: 8K/32K stayed `nominal`, 64K crossed `nominal → fair`, and 128K was `fair` from the start; the historical 1.0.1 run was `fair` from 8K onward, so differences against 1.0.1 include thermal state and are not a version-only comparison. Matched-thermal ABBA against `1.1.1` (8K/32K, order `1.1.1 → 1.1.2-rc.1 → rc.1 → 1.1.1`, fresh cache per pass): 8K cold TTFT 19.53 / 22.32 s vs 21.76 / 21.55 s (symmetric mean 20.93 vs 21.66 s); 32K 90.34 / 93.55 s vs 91.23 / 89.67 s (91.95 vs 90.45 s); prefill 400 vs 385 / 359 vs 365 tok/s — all inside fanless thermal drift and acceptance variation, **no stable version difference** (see [Splash-fast section 3.11](splash-fast-m4-air.md)); upstream 1.9.2 gives no measurable single-request speed gain on this M4 with BF16 prefill. Launch logs: resident routed experts **9,460 / 10,240** (92%) at 128K context and **9,407 / 10,240** (91%) at 256K context; PLE 10,986 MiB streamed from SSD; request pressure ~14–18%, swap ~215 MiB, `system_pressure` normal. `--activations auto` still logs `bf16 throughout for this model on this GPU`. ANE quick check on `1.1.2-rc.1` (one 8K cold request per mode): off 17.68 s → P1 16.42 s → P3 14.51 s; P3 `/status` `ane_gdn` is `state: on`, `pipelined: true`, all commands pipelined, 0 reruns; off by default. Quality/Coding regression was not run in this pass.

Raw data: `results/plan-a-fast112-unsloth-ud-q4-km-8-32-64k-3r.tsv`, `results/plan-a-fast112-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`, `results/plan-a-fast112-ane-8k-1r.tsv`, `results/plan-a-fast112-vs-111-abba.tsv`.

### Current model: Unsloth UD-Q4_K_M + Splash-fast 1.0.1 (2026-12-23, 3 rounds)

Configuration: Splash-fast 1.0.1, `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`, RadixArk DFlash2, `--max-memory 24G`, `--kv-format nvfp4`, `--cached-states exact`, `--language-only --offline`, 512 output, `temperature=0`. 8K/32K/64K used the default 128K context; 128K input used 256K context (same 1.0.1 engine). Three cold requests (unique nonce) and an immediately replayed hot request per round; TTFT, decode and acceptance are medians; prefill is the mean of three rounds.

| Input | Actual prompt tokens | Cold TTFT | Cold prefill | Cold decode | Cold acceptance | Hot TTFT | Hot decode | Hot acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 21.23 s | 390 tok/s | 55.8 tok/s | 0.556 | 0.10 s | 54.2 tok/s | 0.596 |
| 32K | 32,994 | 107.11 s | 320 tok/s | 41.6 tok/s | 0.437 | 0.28 s | 41.9 tok/s | 0.520 |
| 64K | 65,912 | 194.47 s | 341 tok/s | 49.6 tok/s | 0.568 | 0.20 s | 47.4 tok/s | 0.539 |
| 128K | 131,651 | 394.89 s | 337 tok/s | 45.3 tok/s | 0.570 | 0.30 s | 35.1 tok/s | 0.400 |

Cold three-round ranges: 8K TTFT 21.23–21.60 s / decode 47.8–58.4 tok/s / acceptance 0.447–0.616; 32K 94.69–108.85 s / 31.4–47.1 / 0.336–0.619; 64K 188.57–196.63 s / 41.9–50.4 / 0.486–0.596; 128K 381.32–396.11 s / 34.3–47.6 / 0.483–0.627.

Retry note: the first 128K attempt at the default 128K context returned `400 context_length_exceeded` (`prompt exceeds the context window: 131651 tokens > 131071 maximum input tokens`); 128K was then rerun with `start-plan-a.sh 256K` and completed three rounds. That failed request is excluded from the results. Thermal state started at `nominal`, moved to `fair` at the end of 8K round 2, stayed `fair` through 32K/64K/128K, and ended `fair`. Initial 128K-context `/status`: resident routed experts **9,292 / 10,240** (90.7%), PLE **10,986 MiB** streamed from SSD, `memory_governor.headroom_bytes` about **877 MiB**; after the 256K-context 128K test, headroom was about **168 MiB**, `system_pressure=normal`, and swap about **418–426 MiB**. Quality/Coding regression was not run in this round.

Raw data: `results/plan-a-fast101-unsloth-ud-q4-km-8-32-64-128k-3r.tsv` (merged 8K/32K/64K/128K) and `results/plan-a-fast101-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv` (128K at 256K context).

### Historical baseline: QAT 5.2-bit MLX (model removed, reference only)

Medians from `results/plan-a-daily.tsv`, three rounds per size; 128K/256K are single long-context samples with 320 output tokens. These rows were measured on **Splash 1.8.0**; the 1.8.1 and latest 1.8.2 retests follow. The QAT 5.2-bit results below are historical reference and are not directly comparable to the Unsloth `UD-Q4_K_M` run above.

| Input | Cold TTFT | Cold prefill | Cold decode | Hot TTFT | Hot decode | Accept cold/hot |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 5.7 s | 384 tok/s | 47.4 tok/s | 0.10 s | 43.9 tok/s | 0.47 / 0.40 |
| 4K | 11.3 s | 374 tok/s | 47.9 tok/s | 0.11 s | 42.7 tok/s | 0.49 / 0.40 |
| 8K | 25.4 s | 327 tok/s | 46.4 tok/s | 0.11 s | 45.6 tok/s | 0.52 / 0.51 |
| 16K | 52.3 s | 316 tok/s | 41.5 tok/s | 0.21 s | 45.2 tok/s | 0.46 / 0.49 |
| 32K | 108.9 s | 303 tok/s | 37.2 tok/s | 0.31 s | 38.9 tok/s | 0.41 / 0.41 |
| 64K | 224.5 s | 294 tok/s | 42.8 tok/s | 0.21 s | 45.6 tok/s | 0.48 / 0.51 |
| 128K | 418.2 s | 315 tok/s | 27.8 tok/s | — | — | — |
| 256K | 981.1 s | 264 tok/s | 30.5 tok/s | — | — | — |

Cold prefill is the bottleneck, not decode: 50K takes ~2.5 minutes, 128K ~7 minutes, 256K ~16 minutes. Prefill speed is roughly flat (264–384 tok/s), so TTFT grows almost linearly with the actual prompt length.

### Splash 1.8.1 retest (4-bit PLE)

Homebrew now installs 1.8.1. Same model, flags and 128K context; two rounds per size, 512 output.

| Input | Cold TTFT | Cold prefill | Cold decode | Hot TTFT | Hot decode |
|---|---:|---:|---:|---:|---:|
| 8K | 22.4 s | 371 tok/s | 39.8 tok/s | 0.12 s | 38.2 tok/s |
| 16K | 48.9 s | 338 tok/s | 37.3 tok/s | 0.24 s | 39.1 tok/s |
| 32K | 105.2 s | 314 tok/s | 34.8 tok/s | 0.28 s | 42.2 tok/s |

1.8.1 works normally with the 4-bit PLE and stays in the same range as 1.8.0. The lower 8K numbers than the 46.4/45.6 above are session/thermal variance, not an engine regression; run-to-run spread on this fanless Air is ±20–40%. The BF16 PLE experiment (which needs 1.8.1) is [here](bf16-ple-experiment.md); it found no measurable speed or quality gain, so 4-bit PLE remains daily.

### Splash 1.8.2 retest (256K manual mode, 3 rounds)

The server used the 24G budget, default concurrency and 256K manual context; three rounds per size for 8K/16K/32K/64K with 512 output. TTFT and decode are medians; prefill and acceptance are averages:

| Input | Cold TTFT | Cold prefill | Cold decode | Hot TTFT | Hot decode | Acceptance cold/hot |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 22.29 s | 373 tok/s | 49.6 tok/s | 0.10 s | 51.3 tok/s | 0.525 / 0.532 |
| 16K | 53.38 s | 318 tok/s | 45.7 tok/s | 0.19 s | 48.5 tok/s | 0.515 / 0.520 |
| 32K | 121.69 s | 269 tok/s | 34.7 tok/s | 0.32 s | 34.1 tok/s | 0.399 / 0.426 |
| 64K | 259.94 s | 254 tok/s | 36.7 tok/s | 0.25 s | 31.2 tok/s | 0.475 / 0.402 |

The server started with `memory_pressure=normal` and `thermal_state=nominal`; the first 8K cold request measured 21.60 s TTFT / 385 tok/s prefill / 47.6 tok/s decode. `thermal_state` moved to `fair` at 22:22:47, 16K–64K all ran under `fair`, and it returned to `nominal` at the end while `memory_pressure` became `warning` (about 689 MB headroom); 64K cold decode ranged 29.1–40.5 tok/s. The 32K/64K cold TTFT is about 12–16% slower than the historical 128K nominal baseline, mainly reflecting sustained-run thermal state rather than a 1.8.2 regression. No extra tuning flags were retained; this table is the default launch configuration. Raw rows: `results/plan-a-1.8.2-256k.tsv`.

### splash-fast 1.8.2-m4air.1 (PR #1233, 2026-12-18)

Plan A now defaults to this Splash-fast release; its only performance difference from official 1.8.2 is the Qwen4 QSA sparse-prefill optimization in PR #1233. Both arms used QAT 5.2-bit, 128K, 24G, NVFP4, RadixArk DFlash2 and 512 output, ABBA order, two cold/hot rounds per arm:

| Input | Official 1.8.2 cold TTFT | PR #1233 cold TTFT | Cold prefill: baseline → candidate | Cold TTFT change |
|---|---:|---:|---:|---:|
| 32K | 96.94 s (88.26 / 105.63) | 91.94 s (89.69 / 94.20) | 343 → 359 tok/s (+4.7%) | **−5.2%** |
| 64K | 203.46 s (189.47 / 217.45) | 191.52 s (187.76 / 195.28) | 325.5 → 344.5 tok/s (+5.8%) | **−5.9%** |

Hot TTFT stayed 0.18–0.37 s on both arms. Hot decode differences were dominated by DFlash2 acceptance (0.341–0.679 in this run), not the PR. Memory pressure was normal and swap stayed at 276.31 MB. Limits: only two rounds per arm, noticeable fanless drift, and no full Coding/IAM regression in this run; this is initial evidence for the 5–6% trend, not permanent quality certification.

### splash-fast 1.8.2-m4air.2 (PR #1307/#1245/#1246/#1200/#1257/#1224/#1269/#1215-subset, 2026-12-19)

Built on `1.8.2-m4air.1` (now retained as `SPLASH_PROFILE=m4air2` fallback). ABBA comparison against `1.8.2-m4air.1` (128K, 24G, NVFP4, RadixArk DFlash2, 512 output, identical prompts per round/size, measured on code-identical `1.8.2-m4air.2-rc1`):

| Prompt (tokens) | Kind | `m4air.1` TTFT | `m4air.2` TTFT | TTFT change | `m4air.1` ms/cycle | `m4air.2` ms/cycle | Cycle change |
|---|---|---:|---:|---:|---:|---:|---:|
| 8K (7,468) | cold | 20.87 s | **19.70 s** | **−5.6%** | 79.84 ms | **73.72 ms** | **−7.7%** |
| 8K (7,468) | hot | 0.13 s | **0.11 s** | **−15.4%** | 70.54 ms | **65.32 ms** | **−7.4%** |
| 32K (30,233) | cold | 88.50 s | **84.46 s** | **−4.6%** | 73.53 ms | **71.24 ms** | **−3.1%** |
| 32K (30,233) | hot | 0.18 s | 0.18 s | 0.0% | 71.78 ms | **69.06 ms** | **−3.8%** |
| 64K (60,470) | cold | 182.40 s | **178.44 s** | **−2.2%** | 73.73 ms | **72.41 ms** | **−1.8%** |
| 64K (60,470) | hot | 0.17 s | 0.17 s | +3.0% | 73.56 ms | **72.74 ms** | **−1.1%** |

Across all 12 pairs, mean verify cycle time fell **73.83 → 70.75 ms (−4.18%)** while adding +11 resident routed expert slots (9,142 → 9,153 of 10,240); `MTL_SHADER_VALIDATION=1` Metal tests (`paged-attention-plan`, `gdn-metal`, `target-sampling`) and 4/4 functional smoke checks (`read_file`, `s3_list_objects`, IAM JSON, Go fix) passed.

### splash-fast 1.8.2-m4air.3 (ExpertStore 64-place cap + PR #1308 + inline BufferLists, 2026-12-19)

Built on `1.8.2-m4air.2`; it was the Plan A default until `1.8.2-m4air.4` (since renumbered `1.0.0`). Reclaims 495 MiB from expert staging (660 → 165 MiB) into resident routed experts (**9,153 → 9,417 / 10,240 slots**, 89.4% → 92.0%), adds PR #1308 fused FP32 decode projections and inline `BufferList` bindings. ABBA comparison against `1.8.2-m4air.2` (128K, 24G, NVFP4, RadixArk DFlash2, 512 output, `m4air.2 r1 → m4air.3 r1 → m4air.3 r2 → m4air.2 r2`, measured on code-identical `1.8.2-m4air.3-rc1`):

| Prompt (tokens) | Kind | `m4air.2` ms/cycle | `m4air.3` ms/cycle | Cycle change | Expert SSD reads (`2 → 3`) | Expert read MiB (`2 → 3`) |
|---|---|---:|---:|---:|---:|---:|
| 8K (8,076) | cold | 69.99 ms | **65.44 ms** | **−6.51%** | 817 → **598** | 4,954 → **3,790** |
| 8K (8,076) | hot | 66.36 ms | **63.62 ms** | **−4.13%** | 214 → **98** | 3,089 → **2,548** |
| 32K (31,892) | cold | 68.31 ms | **64.70 ms** | **−5.28%** | 184 → **99** | 3,466 → **2,415** |
| 32K (31,892) | hot | 66.14 ms | **65.05 ms** | **−1.66%** | 112 → **60** | 3,518 → **2,417** |
| 64K (63,707) | cold | 68.89 ms | **68.75 ms** | **−0.22%** | 102 → **57** | 3,313 → **2,625** |
| 64K (63,707) | hot | 68.21 ms | **68.07 ms** | **−0.21%** | 62 → 74 | 3,566 → **2,519** |

All 12 ABBA pairs lowered mean decode cycle time **67.99 → 65.94 ms (−3.01%)** (matched `fair` thermal steady-state r2 vs r2: **75.11 → 69.65 ms, −7.26%**), lifted mean decode **39.88 → 41.16 tok/s (+3.23%)**, and cut expert SSD miss reads by **−33.9%** (−25.5% bytes). `MTL_SHADER_VALIDATION=1` Metal tests (`expert-store`, `linear-plan`, `lora-projection`, `gdn-metal`, `target-sampling`) and 4/4 functional smoke checks passed.

### splash-fast 1.8.2-m4air.4 (PR #1333 QSA slice, 2026-12-20)

Built on `1.8.2-m4air.3`; released under the independent version `1.0.0` (same engine code) and previously the Plan A default, now superseded by `1.0.1`. Adds the long-context part of upstream PR #1333: 64-row block-indexer prefill scoring with multi-step `scoreGroups`, 12-bit two-pass radix top-k (two score-row reads instead of three, `uint32` block IDs through 256K), and streamed PLE scratch reuse. The fine-row decode projections and the 64-lane concurrency stack from the same PR are not included.

An end-to-end 32K/64K/128K ABBA run was dominated by fanless thermal drift (decode cycle time rose 65 → 100 ms in run order on both arms), so the delta was measured with the `attention-sweep` kernel benchmark: Qwen4 `q4` shape, real QSA indexer, NVFP4 KV, one 2048-row prefill chunk per full-attention layer, 8 alternating ABBA passes, median of 5 repeats each.

| History | Layer attention total (`.3 → .4`) | Block indexer (`.3 → .4`) | Output digest |
|---|---:|---:|---|
| 32K | 60.8 → 58.4 ms (−3.9%) | 10.2 → 8.0 ms (−21.4%) | identical |
| 64K | 72.0 → 68.0 ms (−5.6%) | 18.6 → 14.4 ms (−22.5%) | identical |
| 128K | 92.8 → 84.5 ms (−9.0%) | 35.3 → 26.9 ms (−23.8%) | identical |
| 256K | 130.2 → 113.2 ms (−13.1%) | 70.2 → 53.4 ms (−23.9%) | identical |

Only the 10 full-attention layers use QSA, so the estimated end-to-end cold TTFT gain is about −0.4% at 64K, −0.6% at 128K and −1.1% at 256K. Decode verify indexer time drops 2–9%, which is about 1% of a decode cycle, so decode is unchanged within noise. `MTL_SHADER_VALIDATION=1` Metal tests (`qwen4-kernels` including 72-row 4K and 256K / 65,536-block QSA cases, `expert-store`, `linear-plan`, `target-sampling`) and 4/4 functional smoke checks at 256K context passed.

Why Splash-fast is used, prefix-cache practice, the negative `--activations auto` result and retirement criteria are in [Splash-fast: the M4 Air runtime for Plan A](splash-fast-m4-air.md). Raw data: `results/plan-a-pr1233-ab.tsv`, `results/plan-a-m4air2-rc1-abba.tsv`, `results/plan-a-m4air3-rc1-abba.tsv`, `results/plan-a-m4air4-qsa-sweep.tsv`, `results/plan-a-m4air4-rc1-abba.tsv`, `results/plan-a-prefix-cache-practice.tsv`, `results/plan-a-activations-auto.tsv`, `results/plan-a-191-cand-vs-100-abba.tsv`, `results/plan-a-191-official-vs-cand-abba.tsv`, `results/plan-a-191-rc2-128k-3r.tsv`.

### splash-fast 1.0.1 (mapped to upstream Splash 1.9.1, promoted 2026-12-22)

`1.0.1` is an independent version mapped to upstream Splash 1.9.1 (`4250b866`) plus default-off M4 measurement hooks, with PR #1308 removed from rc1. Plan A measurements (QAT 5.2-bit + RadixArk DFlash2 + NVFP4, 24G, 256K manual limit):

- Candidate `1.9.1-m4air.1-rc1` vs `1.0.0`: 8K/32K/64K/128K cold TTFT medians **20.38 / 88.59 / 184.93 / 386.74 s vs 23.39 / 98.68 / 203.09 / 416.69 s (−12.9% / −10.2% / −8.9% / −7.2%)**; cold prefill **410 / 375.5 / 358 / 340.5 vs 357 / 335 / 324.5 / 316 tok/s**. 8K cold decode 42.5 vs 51.7 tok/s (acceptance 0.343 vs 0.491); other sizes were close.
- `rc1` vs official 1.9.1: 8K/32K/64K/128K cold TTFT medians 21.81 / 89.03 / 181.62 / 381.94 s vs 21.59 / 87.23 / 181.22 / 374.83 s (+0.2% to +2.1%); 128K cold decode 37.1 vs 44.8 tok/s, acceptance 0.357 vs 0.456. PR #1308 gave no prefill gain on Plan A and became a decode/acceptance risk, so it was removed.
- `rc2` (official 1.9.1 + M4 hooks only) vs official 1.9.1: 128K balanced three-round ABBA cold TTFT median **400.38 vs 410.69 s (−2.5%)**, cold prefill 329 vs 321 tok/s, cold decode **35.3 vs 36.3 tok/s**, cold acceptance **0.369 vs 0.363** — inside thermal drift/acceptance variation, no independent gain. Swap stayed at 428 MB; resident routed experts 9,300 / 10,240. Promoted as `1.0.1`; `1.0.0` remains available as `SPLASH_PROFILE=m4air100` fallback.
- Costs/limits: persistent cache format v3 requires a rebuild; outputs are not bit-identical to 1.8.2; this round measured speed/acceptance only and **did not rerun the 4 functional smoke checks or output-quality regression**.


## 5. KV format A/B (8K, 512 output)

Historical QAT 5.2-bit baseline only.

| KV | Cold decode | Hot decode | Cold acceptance |
|---|---:|---:|---:|
| `nvfp4` | 50.8 tok/s | 57.9 tok/s | 0.55–0.70 |
| `int8` | 40.3 tok/s | 41.7 tok/s | 0.42–0.49 |

This is why `nvfp4` is the default. Raw rows: `results/plan-a-kv-nvfp4.tsv`, `results/plan-a-kv-int8.tsv`.

## 6. Tuning experiments (negative results)

Historical QAT 5.2-bit baseline only.

All experiments used 256K context and 512 output; each configuration was restarted and benchmarked in the same session.

| Configuration | 8K cold / hot | 16K cold / hot | Verdict |
|---|---|---|---|
| Default | 35.2 / 43.9 | 39.0 / 43.1 | baseline |
| `--ple-file-cache on --ple-memory 512M --max-concurrent-requests 1` | 36.2–48.5 / 34.5–39.4 | 40.9 / 42.8 | noise, no stable gain |
| Above + `--state-format bf16` | 40.9 / 43.4 | **31.8 / 34.0** | ❌ acceptance 0.563 → 0.358 |

`--state-format bf16` halves per-lane state but changes restored states enough to mismatch DFlash2 drafts; it is not used. PLE cache/memory changes only moved expert slots from 9,090 to 9,116, and the 8K/16K differences stayed inside run-to-run noise. Details: `results/plan-a-tuning.tsv`.

Practical implication: **do not add tuning flags to the daily launch**. The model is already close to the bandwidth/quantization ceiling of this fanless M4.

### Splash 1.8.2 retest (Phollama ideas, 8K screen, one round)

Following Phollama's persistent Radix KV, MoE expert cache, file-cache and thread-headroom ideas, we tested the corresponding Splash 1.8.2 options one at a time. Every run restarted the server with an isolated cache directory; the original `cache/splash` was untouched. All rows used 256K context (except the `128K` row), an 8K prompt, 512 output tokens and one round. No candidate beat the baseline in the screen, so 32K/64K multi-round validation was not run.

| Configuration | Cold TTFT / Prefill / Decode | Hot TTFT / Decode | Expert slots | Verdict |
|---|---:|---:|---:|---|
| Default baseline | 21.91 s / 380 tok/s / 50.5 tok/s | 0.10 s / 54.6 tok/s | 9,090 | baseline |
| `--ple-file-cache on` | 22.38 s / 372 / 46.6 | 0.10 s / 48.4 | 9,090 | file cache active (~12.8GB), no gain |
| `--weights auto` | 22.24 s / 374 / 49.1 | 0.10 s / 53.0 | 9,090 | 16-bit projections became Q8_0; no gain and quality risk |
| `--max-context 128K` | 22.28 s / 374 / 46.1 | 0.10 s / 58.4 | 9,142 | +52 expert slots, no cold gain; hot Decode is one-sample noise |
| `--max-cache-disk 0` | 22.46 s / 371 / 44.0 | 0.17 s / 53.7 | 7,886→8,234 | worse; loses persistent cache and fewer expert slots |
| `--expert-memory 19G` | failed to start | — | — | loads all 10,240 experts (19,201 MiB), context capped at 32,753; cannot hold 256K |
| `--expert-memory 18G` | failed to start | — | 9,478 | PLE cache collapses to 16 MiB (1 row), context capped at 90,097; cannot hold 256K |

Notes:

- Splash has no Phollama-style `--threads` option; `--gpu-share` only deliberately throttles the GPU and is not a speed option.
- `--sparse-kv-memory` only affects long-context KV spilled to SSD; daily 100K/128K requests stay in resident KV and were not included in this screen.
- `--cache-history-spacing` changes recomputation after conversation edits/branches, not single-request speed.
- Raw rows: `results/plan-a-tuning-1.8.2-default.tsv`, `-ple-file-cache.tsv`, `-weights-auto.tsv`, `-128k.tsv`, `-no-ssd-cache.tsv`; the earlier 1.8.0 data remains `results/plan-a-tuning.tsv`.
- 2026-12-18 addendum: `--activations auto` on this M4 Air (GPU family 9) logs `bf16 throughout for this model on this GPU`; 8K/32K ABBA runs showed no systematic difference from `bf16`, so it is not adopted. Raw data: `results/plan-a-activations-auto.tsv`; see [Splash-fast](splash-fast-m4-air.md).

### Splash-fast 1.0.1 + current Unsloth model (2026-12-23)

- `--expert-file-cache on`: ABBA (8K/32K, two passes each) shows no cold/hot TTFT or decode difference; the expert decode hit rate is already 99.87%, so there are no SSD reads to save. Not adopted.
- Upstream PR #1417 (Apple9 register tile fuses Hyper-Connection): bit-exact tests pass on this GPU, but GPU time per cycle is 70.77 vs 71.12 ms, no measurable gain. Not adopted.
- Under the default `--verify-rows auto`, greedy output can differ between runs; under `--verify-rows all` it repeats. Use `all` to compare outputs, the default for daily use.
- Details: [Splash-fast section 3.7](splash-fast-m4-air.md); raw data: `results/plan-a-fast101-expert-file-cache-abba.tsv`, `results/plan-a-fast101-vs-pr1417-rc-abba.tsv`, `results/plan-a-fast101-vs-pr1417-rc-greedy-probe.tsv`.

## 7. Real agent use

With 48–86K real prompts, 12 tools and `reasoning_effort` high/xhigh:

- Prefix hit at 48K/49K: TTFT **1.2–2.9 s**, decode **35–57 tok/s**.
- No cache: first token takes minutes at 50K+; keep the system prompt and tool list stable.
- Tool calls: valid JSON arguments and tool-result follow-up pass.
- IAM policy / SCP: valid JSON, `jq`-checkable.
- Code generation: runnable, but one 3-case unittest had one assertion contradicting its own spec. Do not treat self-written tests as proof.
- Thinking: on by default and can consume a small `max_tokens` budget; ≤256 tokens can yield an empty answer or no tool call. Give at least 800–1,000 tokens for tool tasks.

## 8. Limits

The limits below are from the historical QAT baseline; see section 4 for the current Unsloth memory/thermal observations.

- 24 GiB working-set cap: `pressure=warning`, ~0.9 GiB headroom at 128K; browsers or Docker can make requests wait.
- Fanless: sustained runs drop to `thermal_state=fair`.
- Cold long context is not interactive; 256K is a batch mode, not daily use.
- DFlash acceptance varies 0.36–0.65, so decode varies ±20–40% between runs with identical flags.
