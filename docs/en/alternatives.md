# Alternatives tested on this machine

> 中文版：[其他方案](../zh-CN/alternatives.md)

All plans use 512-output-token requests and the same 24 GiB server budget unless noted. “Memory” is server memory. None of the plans below was a better overall fit than Plan A on this M4 Air; the numbers are kept so others do not repeat the same dead ends.

## 1. Legacy Plan B (removed) — mlx-community 4-bit + Splash + DFlash2

- Model: <https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit>
- Engine: Splash 1.8.0, `nvfp4` KV, RadixArk DFlash2, 128K context.
- Server memory: ~21.1 GiB. This model is uniform 4-bit PTQ, has no 6-bit sensitive-layer protection, and its repository removed the MTP head.

| Input | Cold TTFT | Cold prefill | Cold decode | Hot TTFT | Hot decode | Acceptance |
|---|---:|---:|---:|---:|---:|---:|
| 8K (two runs) | 23.4 / 29.1 s | 356 / 286 tok/s | **36.2 / 32.9** | 0.11 s | **38.3 / 30.1** | 0.27–0.32 |
| 16K | 65.2 s | 254 tok/s | **34.3** | 0.2 s | 32.2 | 0.324 |
| 32K (one sample) | 142 s | — | 26.5 | — | — | — |

Verdict: slower at 8K, clearly slower at 16K (decode −17%, prefill −20%, TTFT +25%). DFlash2 acceptance is only 0.27–0.32, versus 0.42–0.65 for Plan A, which cancels the advantage of reading fewer weight bytes. The model was removed after testing.

## 2. Plan C — ISTA IQ3_XXS + llama.cpp Metal + native MTP

- Model and PLE: <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>
- Engine: llama.cpp master with Qwen4 support, Metal, 64K context, `--spec-type draft-mtp --spec-draft-n-max 2`, `ngl 99`.
- Server memory: **17.6 GiB RSS** (Plan A ≈ 23.7 GiB), ~40% system free, swap ~0.8 GB.

| Input | TTFT | Prefill | Decode | MTP acceptance |
|---|---:|---:|---:|---:|
| 8K | 37.4 s | 223 tok/s | **27.5 tok/s** | 0.59 |
| 16K | 87.4 s | 189 tok/s | **24.7 tok/s** | 0.72 |
| Short, thinking off | — | 93–144 tok/s | ~30 tok/s | 0.79–0.80 |

Root cause: llama.cpp logs `Flash Attention over K/V rows not supported`; attention for some layers runs on the CPU (`n_threads=4`) because Qwen Sparse Attention has no Metal kernel in this build. MTP itself works well (up to 0.80 acceptance) but cannot recover the CPU attention cost. Quality: valid IAM JSON and tool calls with thinking off; default smoke failed because thinking consumed the 800-token budget.

Verdict: not a replacement — 55–65% of Plan A decode. Keep as a low-memory observation candidate in case llama.cpp gains a Metal QSA kernel.

## 3. Plan G — Sushi 1.9.3 + Qwen4-35B-A3B-Sushi-STQ-3bpw

- Engine: Sushi 1.9.3 (`--no-vision --kv-quant 8 --qwen-gdn 16`).
- Model: `Qwen4-35B-A3B-Sushi-STQ-3bpw` (~54 GB package); original weight URL was not retained and the files were removed.
- Footprint: ~16 GiB server footprint, 25.6 GiB budget.

| Input | Cold TTFT | Cold decode | Hot TTFT | Hot decode | Plan A cold/hot |
|---|---:|---:|---:|---:|---:|
| 8K (two starts) | 28.6 / 38.6 s | 32.3 / 27.0 | 0.42 / 0.62 s | 31.9 / 24.8 | 46.4 / 45.6 |
| 16K | 90.4 s | 21.2 | 0.69 s | 24.8 | 41.5 / 45.2 |
| 32K | 186.8 s | 25.3 | 0.92 s | 24.9 | 37.2 / 38.9 |

Prefill was 177–291 tok/s (Plan A 294–384). Hot TTFT was 3–6× slower and swap rose to ~1.1 GB. Quality: IAM JSON valid with a 2,000-token budget but 1,537 reasoning tokens and 65 s; tool calls only worked with a 3,000-token budget or `reasoning_effort: none` (the latter: 4 s, 0 reasoning).

Verdict: slower in speed, memory behavior and response time; removed.

## 4. Plan L1 — Swift Qwen4 MLX 4-bit, converted for Splash

- Model: `Swift Qwen4 MLX 4-bit` (~33 GB), affine 4-bit / group 64, but F16 scales/biases; Splash 1.8 requires BF16 for affine parameters.
- The original weight URL was not retained and both converted copies were removed.
- Conversion path (reusable):
  1. Convert only `.scales` / `.biases` from F16 to BF16 with round-to-nearest-even; keep packed U32 4-bit weights untouched. Audit found 894 affine modules, 1,788 F16 tensors, 6 shards.
  2. Reshape 31 `linear_attn.conv1d.weight` headers from `[C,1,K]` to `[C,K,1]`; data order is identical, only the header changes.
  3. Then Splash 1.8 loads the copy (128K, int8 KV, RadixArk draft).
- Speed: 8K cold 41.7 / 37.7, hot 41.0 / 35.4; 16K cold 29.7; 32K cold 29.6. DFlash acceptance only **0.23–0.30**, because the draft distribution does not match this distilled model.

Quality/behavior: with default thinking, a 2,000-token IAM task produced only reasoning and no answer; with `reasoning_effort: none`, it produced valid IAM JSON in 330 tokens at 62.7 tok/s. Tool calls worked.

Verdict: conversion path works, but default behavior and speed are worse than Plan A. If continued, test “thinking off + a matching draft” first.

## 5. Plan A with an Inco DFlash2 draft

- Draft: Inco DFlash2, 753 MiB; ModelScope mirror <https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2>.
- Everything else identical to Plan A (128K, nvfp4, 512 output).

| Draft | 8K cold decode | 8K hot decode | 64K cold decode | Acceptance |
|---|---:|---:|---:|---:|
| RadixArk (default) | **50.8** | **57.9** | **42.8** | 0.55 |
| Inco | 41.9 | 49.4 | 31.4 | 0.39–0.43 |

Verdict: slower at both 8K and 64K. The vendor’s “+16.5%” claim comes from an engine + draft change together, not this draft alone. Draft was removed.

### Splash 1.8.2 retest (2026-12-17)

Retested the same `incoai/Qwen4-35B-A3B-DFlash2` draft against the retained RadixArk draft with installed **Splash 1.8.2**, 128K context, 24G budget, `nvfp4` KV, 512 output, 3 rounds per size, and separate temporary persistent caches. The model file matched HF LFS SHA256 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1` (790,326,328 bytes).

| Draft | 8K cold Decode | 8K hot Decode | 64K cold Decode | 64K hot Decode | Acceptance 8K cold/hot | 64K cold/hot | Cold TTFT 8K / 64K |
|---|---:|---:|---:|---:|---:|---:|---:|
| RadixArk | 57.2 (55.4) | 49.8 (51.2) | 41.5 (40.1) | 35.8 (36.0) | 0.553 / 0.514 | 0.474 / 0.421 | 22.2 / 229.5 s |
| Inco | 40.2 (39.9) | 44.0 (43.9) | 35.4 (34.5) | 37.7 (36.0) | 0.462 / 0.543 | 0.450 / 0.459 | 27.8 / 251.0 s |

Values are medians of 3 rounds with means in parentheses. Raw runs: `results/plan-a-radixark-1.8.2-128k.tsv` and `results/plan-a-inco-dflash2-1.8.2-128k.tsv`.

Verdict under 1.8.2: the gap persists, but smaller than the earlier single-run table. Inco is still about 30% slower at 8K cold and 12% slower at 8K hot, and about 15% slower at 64K cold; 64K hot is equal in mean (36.0 vs 36.0 tok/s). Unlike the older summary, acceptance was not uniformly lower in this sample — Inco had higher mean acceptance for hot 8K and hot 64K — yet decode was still not faster, consistent with draft/prefill overhead as well as thermal/order effects (RadixArk was run first; Inco was run second, both ending at thermal `fair`). Conclusion remains No-Go; temporary Inco draft and caches were removed.

## 6. Strata 0.2.30 — Qwen4 Compact on Mac Metal (tested, No-Go)

- Download: <https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata> (public); Terminal 0.2.29 / Control 0.1.77 / engine **0.1.77 metal** (`strata-q4-lite`).
- The current Strata repo does ship a macOS arm64 Metal engine for the Qwen4 `.strata` shape; earlier this was only a candidate because no auditable Mac runtime was public.
- Install plan on this 32 GB Mac: **Compact**, 23.4 GB download (Compact 11 GB + PLE-Q4 11.5 GB + MTP 0.36 GB), 128K context, pictures off. Balanced is 34.5 GB and warns “may run slower”.
- The model loads in ~15 s; PLE is on, VRAM free 8.9 GB, but Control starts the engine with **`--expert-cache 64` for 10,240 experts**; only 64 experts stay resident.

Measured with MTP off, because MTP-on crashed immediately at 8K:

| Input | Cold prompt | Cold decode | Hot prompt | Hot decode |
|---|---:|---:|---:|---:|
| 2K | 57.0 s / **38.3 tok/s** | **17.6 tok/s** | 0.105 s (2,180 cached) | **17.6 tok/s** |
| 8K | **no valid run** | — | — | — |

- MTP on: 8K request aborts with `SIGABRT` at position 38.
- MTP off: 8K request makes no progress after position 2,694 for 60 s; Strata’s watchdog kills the engine (`reading the prompt, from token 0`, verify window at layer step 1).
- At 2K, Plan A is ~8× faster in prefill and ~2.5× in decode; 8K is not usable at all.

Verdict: **No-Go**. The 64-slot expert cache explains part of the 17.6 tok/s decode, but the 8K stall is in the Qwen4 Metal prompt path and is independent of MTP. The 28 GB model/engine was removed; only Plan A remains. Revisit when Strata fixes the Qwen4 Metal prompt path or exposes a sane expert-cache size.

### 6.1 2026-12-17 re-test — Strata 0.2.33 + Compact v3 + MTP (still No-Go)

- Installed the official latest Strata Terminal **0.2.33** (build 0.1.83) and downloaded the Qwen4 shape engine `components/shapes/q4_lite/engine/0.1.83-macos-arm64-metal/strata` (logged version `0.1.83-metal`).
- Model: Qwen4-35B-A3B **Compact v3** `.strata` (15,262,613,504 bytes) + PLE-Q4 (~11.52 GB) + MTP sidecar (375,226,368 bytes) + Vision (852 MB); the prepared model tree is about 27 GB.
- Launch: `--family qwen4-35b-a3b --model Compact --context 128k --vision off --loop off --effort off --parallel 1 --drafting mtp --access local --port 18811`; engine args: `--pack ... --native ... --native-dense-gguf ... --ple-gguf ... --expert-profile ... --expert-cache 64 --mmap-experts --prefill auto --spec 2 --max-context 131072`.
- The actual startup log says `Drafting: MTP (DFlash2 is for Qwen3.8-Flash-Next only)` and `metrics.engine.drafting = mtp`. In this release, the Qwen4 Mac path **cannot be tested with DFlash2**; only MTP is available.
- Engine log: `kv = fp16`, `expert_slots = 64`, `mmap-experts`, PLE-Q4 streamed; weights loaded in ~17.9 s and the server answered normally.
- Note: Strata's SSE JSON puts a space after the colon, so the repository's stock `"(content|reasoning_content)":"` TTFT regex does not match. TTFT below is from a direct SSE parser (2K) or the engine log (8K); the bad `bench-daily.sh` rows are **not** used.

| Input | Kind | TTFT | Prefill | Decode | Accept | Plan A reference |
|---|---|---:|---:|---:|---:|---|
| 2K | cold | **48.934 s** | 48.0 tok/s | **29.93 tok/s** | 222/291 = 0.763 | Plan A median TTFT 5.69 s / Decode 47.4 tok/s |
| 2K | hot | **0.144 s** | 50.6 tok/s | **30.07 tok/s** | 222/289 = 0.768 | Plan A median 0.10 s / 43.9 tok/s |
| 8K | cold | **200.095 s** (prompt read) | 41.61 tok/s | **28.80 tok/s** | 226/298 = 0.758 | Plan A median TTFT 22.29 s / Decode 49.6 tok/s |
| 8K | hot | **0.110 s** (5-token read) | 45.6 tok/s | **29.10 tok/s** | 225/296 = 0.760 | Plan A median 0.10 s / Decode 51.3 tok/s |

- The old 0.2.30 8K `SIGABRT`/stall no longer occurs: the new build completes the 8K request, but cold prompt read takes ~**200 s** (about 218 s total) and decode is ~28–30 tok/s.
- 2K cold TTFT is ~49 s (~**8.6×** Plan A); 8K cold prompt read is ~200 s (~**9×** Plan A's median 8K TTFT). Hot decode is only ~55–60% of Plan A.
- System memory free ~23%, swap ~1045 MB, `vram_free_mib` 1515 MiB; no old crash, but speed is clearly below Plan A.
- Stopped early after 2K/8K (2K and 8K already establish No-Go); **16K/32K and functional smoke tests were not run**.
- Explanation: the Metal prompt path runs through mmap experts / older expert-attention prompt chain, with only 64 GPU expert slots; prefill is ~41–48 tok/s vs 300+ tok/s for Splash Plan A. MTP acceptance ~0.76 does not overcome ~29–30 tok/s decode.

Verdict: **Still No-Go**. Strata 0.2.32+ fixes the old 8K crash/stall, but 2K/8K cold prefill and decode are clearly slower than Plan A, and Qwen4 on Mac in this build only supports MTP (no DFlash2 test). The test service is stopped, and the Strata install (CLI, engine, configs) plus ~32 GB model files were removed; only Plan A remains. Raw data: `results/strata-0.2.33-compact-mtp-128k.tsv`.

## 7. oMLX 0.8.6rc2 — Qwen4 oQ4e on the native Mac engine (tested, No-Go)

- Release: <https://github.com/jundot/omlx/releases/tag/v0.8.6rc2>; model: <https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp> (35.2 GB download).
- The rc2 app/CLI was run native (not its Splash backend), 25 GB memory ceiling, PLE SSD offload forced, MTP and DFlash2 tested separately.
- oQ4e: full model 34.44 GB, actual load 20.86 GB. oMLX logged: `Qwen4-Exp PLE forced to SSD ... Decode will be roughly 2.5x slower than a resident load.`

| Mode at 8K | Prefill | Decode | TTFT |
|---|---:|---:|---:|
| oQ4e + Lightning MTP | 257 tok/s | **20.5 tok/s** | 32.3 s |
| oQ4e + DFlash2 | — | **16.4 tok/s** (warm prefix) | 4.4 s (8,312 cached) |
| Plan A (QAT 5.2-bit) | **327 tok/s** | **46.4 tok/s** | **25.4 s** |

- DFlash2 was slower than Lightning MTP in this base-M4 run; the rc2 “up to 16%” gain was measured on an M2 Max and does not fix the PLE-SSD bottleneck.
- **oQ3h** is 28.86 GiB total / 16.94 GiB without n-gram, KL 0.092 versus oQ4e's 0.073. It buys about 4 GiB of headroom, but the 11.9 GiB PLE table still cannot stay resident under the 25 GB ceiling, so it would still stream from SSD. Not downloaded after oQ4e failed.

Verdict: **No-Go**. oQ4e was the right quality-first choice, but 20.5 tok/s at 8K is ~44% of Plan A. The 33 GB model and oMLX were removed; only Plan A remains. Revisit if oMLX makes Qwen4 PLE resident on 32 GB or fixes SSD-PLE decode speed.

## 8. Qwegn 0.53.0 — QAT QWP_4 + DFlash2 on Apple Silicon (tested, No-Go)

- Engine: Qwegn 0.53.0 macOS arm64 (<https://github.com/qwegnai/qwegn/releases/tag/v0.53.0>), `qwg serve`.
- Model: <https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP_4> (`20.73 GiB` `model.qwp` + `10.90 GiB` `ngram.bin`, `31.6 GiB` total); DFlash2 draft: <https://huggingface.co/qwegnai/Qwen4-35B-A3B-DFlash2-QWP_4> (`401.73 MiB`).
- Server flags: `--context-tokens 131072 --kv-mode q4 --stream-ngrams --no-load-vision --memory-policy safe --max-concurrent-sessions 1 --warm-cache-limit 1 --ssd-cache-limit 8 --mtp-backend dflash2 --dflash-window 6 --mtp-drafts 7 --temperature 0 --no-thinking`.
- Qwegn reported a `24.96 GB` working-set budget; PLE stayed on SSD streaming, and the context budget was 128K.
- Prefix-cache note: `qwg serve` rejects `--prefix-cache` (`not honoured by qwg serve; qwg run honours it`). With `--warm-cache-limit 1 --ssd-cache-limit 8`, exact replays hit; without them, `cached_tokens` stayed 0 and the replay repeated the full prefill.

| Workload | Cold TTFT | Hot TTFT | Decode | Notes |
|---|---:|---:|---:|---|
| ~50K build log + tool call (49,915 prompt, 25 output) | **250.7 s** | **0.96 s** (49,915 cached) | ~29.8 tok/s | Qwegn log: `dflash2=18/27`, `mean=3.57 tok/rnd` |
| 8K build log (15,767 prompt, 1 output) | **71.3 s** (~221 tok/s prefill) | **0.16 s** (15,767 cached) | — | same request replayed |
| Code generation (99 prompt, 177 output) | 0.84 s | — | **32.2 tok/s** | 3 generated unittest cases passed |
| Tool + IAM/SCP smoke | — | — | — | 4/4 PASS; `get_weather` arguments correct |

Plan A reference: 8K decode 39.8–46.4 tok/s; 50K cold prefill about 2.5 min; 48K/49K prefix hits 1.2–2.9 s, decode 35–57 tok/s. Qwegn's hot cache is faster at 50K, but cold prefill and decode are slower on this M4 Air. Qwegn's M5 Max card results (301–433 tok/s DFlash2) do not carry over to this 10-core M4 Air with 32 GB.

Verdict: **No-Go** for this machine. Qwegn CLI, model, draft and cache were removed; only Plan A remains. Revisit only if Qwegn improves M4/32 GB streaming or a resident-memory path fits.

## 9. Pi-Agent v4.0 LoRA on Plan A — Splash runtime `--lora` (tested, No-Go)

- Adapter: <https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA> — PEFT `adapter_config.json` + `adapter_model.safetensors` (`162 MiB` download; 310 adapted modules, 620 A/B tensors, rank 32, alpha 64). Splash 1.8.1 `serve ... --lora DIR` loaded it into the prepared model (`lora/` directory present), so this was a real runtime-LoRA test against Plan A QAT 5.2-bit MLX, not the GGUF/llama.cpp route. The `108 MiB` GGUF LoRA was not needed.
- Setup: Plan A + RadixArk DFlash2, `--max-memory 24G`, `--max-context 256K`, `nvfp4` KV (the configuration running at test time).
- Method: one round per arm, back-to-back; `bench-daily.sh` at 8K/16K (512 output) and `bench-agent.sh` (50K tool task, code generation, tool/IAM/SCP smoke). Single-round fanless noise is ±20–40%, but the Prefill/Decode regressions below were consistent.

| Test | No LoRA | + Pi-Agent v4.0 LoRA | Change |
|---|---:|---:|---:|
| 8K cold TTFT | 23.51 s | 36.72 s | +56% |
| 8K cold prefill | 354 tok/s | 227 tok/s | −36% |
| 8K cold decode | 47.6 tok/s | 31.2 tok/s | −34% |
| 8K hot decode | 50.0 tok/s | 37.2 tok/s | −26% |
| 16K cold TTFT | 50.82 s | 101.25 s | +99% |
| 16K cold prefill | 325 tok/s | 163 tok/s | −50% |
| 16K cold decode | 35.6 tok/s | 30.2 tok/s | −15% |
| 16K hot decode | 32.0 tok/s | 30.5 tok/s | −5% |
| 50K tool task cold TTFT | 234.36 s | 316.29 s | +35% |
| 50K tool task cold decode | 31.4 tok/s | 20.9 tok/s | −33% |
| 50K tool task hot TTFT | 0.38 s | 0.44 s | +16% |
| Code generation decode | 48.3 tok/s | 46.1 tok/s | −5% |
| DFlash2 acceptance (8K cold / hot) | 0.663 / 0.650 | 0.360 / 0.569 | lower |

- Quality smoke: `get_weather` tool-call arguments were correct in both arms; tool-result fill and SCP JSON passed in both; IAM minimum-privilege JSON failed in both (3/4 PASS each). The code-generation benchmark's built-in check reported FAIL without LoRA and PASS with LoRA in this single sample; that does not establish a general quality gain.
- Memory: pressure 8–11%, swap ~2.0–2.27 GiB, no OOM; the cost was speed.
- Cause: Pi-Agent's 310 adapted modules include `mlp.shared_expert.*`; Splash's LoRA path runs adapted shared experts separately on the GPU, which can add work per token. The adapter loaded successfully; this is inference overhead, not a format failure.
- Verdict: **No-Go** on this 32 GB M4 Air. Adapter, prepared model directory, KV cache and temporary files were removed; Plan A was restored to 256K without LoRA. If Pi-Agent is revisited, use the separate GGUF + llama.cpp route and an independent quality suite, not runtime LoRA on the 256K Plan A configuration.

### 9.1 harness-hub `pi-adapted` / `omp-adapted-xhigh-preview` LoRA (2026-12-19/21; omp-preview is an opt-in switch, default unchanged)

- Adapters: [`harness-hub/Qwen4-35B-A3B-pi-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) and [`harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview). Both are 26.26 MB PEFT adapters: rank 32, alpha 64, F32, touching only `q/k/v/o_proj` of the 10 full-attention layers, not the MoE or shared experts. Upstream trained them with AsyncGRPO inside the pi 1.8.0 harness; its BF16 + vLLM evaluation kept accuracy within noise while cutting output tokens by 9–33%.
- Difference from section 9: Pi-Agent v4.0 adapts 310 modules (shared experts included) and costs a lot per token; these adapters only touch attention and cost much less.
- Runtime: splash-fast `1.8.2-m4air.3`/`.4` loads them directly with `serve --lora DIR`; the model layout hash in `/status` changes with the adapter, confirming it is applied.

**Round 1 (2026-12-19, `m4air.3`, single API requests, `reasoning_effort=xhigh`, temperature 0)**

| Naturally ending task | No LoRA | `pi-adapted` | `omp-preview` |
|---|---:|---:|---:|
| Tool call `list_s3_objects` | 95 tok / 2.9 s | 82 tok / 3.0 s | 95 tok / 3.4 s |
| Go concurrency bug explain + fix | 1,694 tok / 33.1 s | 1,250 tok / 27.7 s | 1,218 tok / 30.3 s |
| Least-privilege IAM JSON | 316 tok / 6.0 s | 267 tok / 5.6 s | 297 tok / 6.5 s |

All three arms answered correctly. With fixed 512 output, the 64K comparison at the same `fair` thermal state showed pi prefill/decode about −11%, and omp-preview decode −34% with accepted tokens per verify cycle down from 3.3 to 2.7; 8K/32K were confounded by thermal throttling, so the exact overhead there could not be separated.

**Round 2 (2026-12-21, `m4air.4`, real omp agent tasks)**

omp 19.8.6 in non-interactive mode (isolated profile, `--thinking xhigh`, tools `read,edit,write,bash,grep`) pointed at a separate port 18821; each task ran in a fresh directory, and success meant the fixture's `unittest` passed with the test file unchanged. Three tasks: fix a pagination off-by-one, implement a TTL+LRU cache from its docstring, and write a read-only S3 IAM policy and self-check it. Order `base → pi → pi → base`, a fresh server and cache for every round; 128K, 24G, nvfp4, RadixArk DFlash2; `thermal_state=nominal` throughout.

| Task (mean per round) | No LoRA wall / output tokens | `pi-adapted` wall / output tokens | Change |
|---|---:|---:|---:|
| Pagination fix | 32.2 s / 615 | 36.9 s / 842 | +15% / +37% |
| TTL+LRU cache | 75.5 s / 3,578 | 95.2 s / 5,009 | +26% / +40% |
| IAM policy | 33.6 s / 1,790 | 22.2 s / 1,021 | −34% / −43% |
| **Total** | **141.3 s / 5,982** | **154.4 s / 6,872** | **+9% / +15%** |

- Success was 6/6 in both arms; no test file was modified.
- Output-weighted decode: 56.0 vs 56.1 tok/s; accepted tokens per verify cycle 3.67 vs 3.71. **On omp's short-context (about 5–10K) agent tasks, the pi LoRA had no measurable speed cost.**
- It did not save tokens either: only the IAM task was shorter. The pi round 2 of the TTL cache produced 6,175 tokens, 60–75% more than the other three rounds (3,497–3,843), the noisiest cell. With 2 rounds per task the per-task direction is unreliable; in total +15% output and +9% wall time.

Verdict for `pi-adapted`: **not replacing the Plan A default**. The upstream "9–33% fewer tokens" came from the pi harness on BF16 weights and did not reproduce on omp tasks with QAT 5.2-bit; the speed cost is negligible at short context, so the adapter is harmless but brings no gain. Both adapters are kept locally in `models/lora/` (outside this repository); raw data: `results/plan-a-lora-harness-hub-ab.tsv`, `results/plan-a-lora-harness-hub-natural.json`, `results/plan-a-lora-pi-omp-ab.tsv`.

**Round 3 (2026-12-21, `m4air.4`, `omp-adapted-xhigh-preview` on real omp tasks)**

Same tasks, omp setup and success criterion as round 2; order `base → omp → omp → base`. The no-LoRA column merges the 2 base rounds from this run and the 2 from round 2 (identical configuration, 4 rounds) to reduce variance. The last two tasks of this run ended at `thermal_state=fair`; the rest were `nominal`.

| Task (mean per round) | No LoRA (4 rounds) wall / output tokens | `omp-preview` (2 rounds) | Change |
|---|---:|---:|---:|
| Pagination fix | 33.9 s / 700 | 32.9 s / 656 | −3% / −6% |
| TTL+LRU cache | 86.4 s / 4,128 | 42.2 s / 2,076 | −51% / −50% |
| IAM policy | 37.0 s / 1,902 | 24.4 s / 1,076 | −34% / −43% |
| **Total** | **157.2 s / 6,730** | **99.5 s / 3,808** | **−37% / −43%** |

- Success 6/6; no test file was modified.
- Output-weighted decode: 54.5 vs 56.5 tok/s; accepted tokens per verify cycle 3.57 vs 3.83. No speed cost at short context.
- Per-task stability: IAM is the clearest — the two omp rounds (1,301 / 850) were both below the smallest of the four base rounds (1,776). TTL cache base rounds spread over 2,991–6,364, omp rounds were 3,004 / 1,149. Pagination showed no difference.
- Against a single base run: −43% wall / −49% tokens versus this run's base, −30% / −36% versus round 2's base; the direction agrees. Upstream claims 54–57% fewer tokens and 36–52% less wall time under omp for the preview; the token saving here is lower than claimed, the wall-time saving falls within the claimed range.

**Round 4 (2026-12-21, `m4air.4`, `omp-preview` at 64K/128K)**

Fixed 512 output, `reasoning_effort=xhigh`, temperature 0, `--max-context 256K`, 24G, nvfp4, RadixArk DFlash2; prompts are 71,555 / 142,876 tokens of generated service logs. Three requests per size: cold (fresh prefix), hot (same request again) and needle (same prefix, a different question asking for two values planted at 25% and 75% depth). Order `base → omp → omp → base`, a fresh server and cache per round; before each cold request the script waited for `thermal_state` to return to `nominal` (up to 7 minutes).

| Scenario | base | omp-preview (mean of 2) | Change |
|---|---:|---:|---:|
| 64K cold TTFT / prefill / decode | 217.9 s / 328 / 38.9 | 211.8 s / 338 / 39.0 | −2.8% / +3% / +0.3% |
| 128K cold TTFT / prefill / decode | 436.5 s / 327 / 42.6 | 433.1 s / 330 / 41.1 | −0.8% / +1% / −3.5% |
| 64K hot decode (starting at `fair`) | 42.4 | 41.8 | −1.4% |
| 128K hot decode (starting at `fair`) | 42.8 | 41.2 | −3.6% |
| Accepted tokens per verify cycle (cold+hot) | 3.27–3.35 | 3.20–3.25 | about the same |

The cold base column uses base round 2; hot rows compare only rounds that started at `fair`.

- Base round 1 ran with the machine at its coolest: no wait before the cold requests, 64K cold 188.8 s / 47.8 tok/s. The other three rounds each waited about 30 s to get back to `nominal` before the cold requests and ended at `fair`. A plain four-round average inflates the decode gap to −8% to −15%; that part comes from thermal state, not the LoRA.
- The −34% omp-preview decode seen at 64K in round 1 was mostly thermal throttling too: in this run base itself dropped from 47.8 to 38.9 tok/s at 64K cold between its two rounds.
- Needle 8/8 correct; the LoRA does not damage long-range retrieval.
- Memory: `memory_pressure=warning` and swap 650.94M in both arms.
- 128K needle TTFT was 414–465 s, i.e. a full cold prefill: the KV prefix matched, but Splash only stores state at request boundaries, so a different question cannot resume from it. Both arms paid this equally.
- Same-thermal comparisons have only 1–2 samples per cell; differences of 1–4% are within noise.

Verdict for `omp-preview`: on real omp tasks it saves about 43% of output tokens and 37% of wall time, the long-context speed cost is within 0–4%, and retrieval is intact. It is offered as an **opt-in switch**, off by default: `SPLASH_LORA=omp ./scripts/start-plan-a.sh`. Reasons it is not the default: only 2 rounds per task with high TTL variance; it is a preview the author may still change; and loading a LoRA changes the model layout hash, so the existing prefix cache cannot be reused. The launcher therefore uses a separate cache directory `cache/splash-lora-<name>` for LoRA runs, leaving the plain cache untouched, but the first long session after enabling it needs a cold prefill (about 7 minutes at 128K). Raw data: `results/plan-a-lora-omp-preview-omp-ab.tsv`, `results/plan-a-lora-omp-preview-long-ab.tsv`.

## 10. OXIL 0.1.7 on Plan A's QAT 5.2-bit + RadixArk DFlash2 (tested, No-Go)

- Engine: official OXIL v0.1.7 arm64 release, running against the existing `models/qat-5.2bit` and `models/dflash2-radixark`; no new model download. The Homebrew tap formula checksum was stale, so the release archive was verified against the GitHub Release API digest and the published `.sha256` before installing.
- Command: `oxil-server --model-dir models/qat-5.2bit --dflash-dir models/dflash2-radixark --port 18801 --host 127.0.0.1 --memory-ceiling-gib 24 --kv-quant tq4 --ple-offload mmap --vision off --no-mtp`.
- Load: recognized `qwen4_moe` and its 786 quantization overrides; `dflash_loaded=true`, `mtp_loaded=false`; advertised 1,048,576 context; startup 12–17 s; idle footprint ~21.9 GiB.
- Method: 512 output, `temperature=0`, `reasoning_effort=high`, fresh generated log text per round (so OXIL's HYPIC suffix/chunk cache cannot reuse a previous cold prompt); one round per size. 16K was not separately run because 8K/32K already showed a large deficit.
- Results (Plan A columns are the 1.8.2 8K–64K medians; 128K is the historical 320-output single sample and is not protocol-identical):

| Input | Cold TTFT | Cold prefill | Cold decode | Hot TTFT / decode | Accept cold/hot | Plan A cold TTFT / decode |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 27.76 s | 300 tok/s | 24.0 tok/s | 0.21 s / 24.2 tok/s | 0.366 / 0.323 | 22.29 s / 49.6 tok/s |
| 32K | 139.71 s | 236 tok/s | 20.7 tok/s | 0.36 s / 22.0 tok/s | 0.281 / 0.399 | 121.69 s / 34.7 tok/s |
| 64K | 335.61 s | 196 tok/s | 19.4 tok/s | 0.48 s / 18.6 tok/s | 0.340 / 0.236 | 259.94 s / 36.7 tok/s |
| 128K | 761.53 s | 173 tok/s | 18.4 tok/s | 1.10 s / 17.5 tok/s | 0.423 / 0.326 | 418.2 s / 27.8 tok/s |

- Memory: OXIL was ~21.9 GiB idle; during the 128K request it reached roughly 24–25 GiB (`phys_footprint`), `/health` became `degraded` with `memory_pressure=hard`, and swap use rose from ~0.8 GiB to 3.36 GiB on the 32 GB machine. The 128K request did finish: TTFT 761.53 s and 18.4 tok/s cold decode.
- Smoke checks passed: `get_weather` tool call with valid JSON arguments, least-privilege S3 read-only IAM JSON, runnable `two_sum` code with three passing assertions, and `17*23=391` with high thinking. No full long-context recall or Agent quality suite was run after the 128K hard-pressure result.
- Controls: default reasoning-off 8K was ~23.9 tok/s; `--no-dflash-q8` lowered acceptance to 0.161 / 21.9 tok/s, and that run reused 4,161 HYPIC suffix tokens, so it is not a clean cold comparison and was not used.
- Verdict: **No-Go** as a Plan A replacement on this 32 GB M4 Air: roughly half of Plan A's decode speed, 15–82% slower cold TTFT, and worse memory pressure at 128K. OXIL, its Homebrew dependencies/tap, caches and temporary results were removed; Plan A weights and cache were not modified. Raw rows: `results/oxil-0.1.7-qat5.2-24g.tsv`.

### 10.1 2026-12-20 retest — OXIL 0.1.10 (Direct Metal decode, still No-Go)

- Engine: official OXIL v0.1.10 arm64 release (SHA-256 `3b09e7282aeb3ba16bcffc5c118ab25f0ac8f88016e345eff6ab19e558791f45`, matching the Release API digest) with Homebrew `mlx 0.33.0`; loaded the existing `models/qat-5.2bit` and `models/dflash2-radixark`; no new model download.
- Config: `oxil-server --model-dir models/qat-5.2bit --dflash-dir models/dflash2-radixark --port 18821 --host 127.0.0.1 --kv-quant tq4 --ple-offload mmap --vision off --no-mtp`; first tested with `--memory-ceiling-gib 24` (matching Plan A's 24G), then with the default auto ceiling (26 GiB on this 32 GiB machine).
- Load: `qwen4_moe`, `dflash_loaded=true`, `mtp_loaded=false`, `decode_backend=direct-metal4`, `direct_qwen4=true`, `direct_dflash=true`; idle `phys_footprint` ~21.9 GiB.
- Method: 512 output, `temperature=0`, `reasoning_effort=high`, fresh random log corpus per round (no HYPIC reuse), one cold/hot round per size; prompt tokens 8,167 / 32,438 / 64,789 / 129,468. Plan A reference columns are the same as section 10 (1.8.2 8K–64K medians; 128K is the historical 320-output single sample).
- Results (default auto 26 GiB ceiling):

| Input | Cold TTFT | Cold prefill | Cold decode (hot decode) | Hot TTFT | Accept / spec_al (cold) | Plan A cold TTFT / decode |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 28.39 s | 288 tok/s | 39.3 (40.0) tok/s | 0.18 s | 0.534 / 3.81 | 22.29 s / 49.6 tok/s |
| 32K | 131.70 s | 246 tok/s | 32.2 (29.2) tok/s | 0.35 s | 0.477 / 3.12 | 121.69 s / 34.7 tok/s |
| 64K | 269.50 s | 240 tok/s | 33.7 (35.6) tok/s | 0.60 s | 0.500 / 3.62 | 259.94 s / 36.7 tok/s |
| 128K | 669.48 s | 193 tok/s | 33.8 (38.3) tok/s | 1.18 s | 0.602 / 4.48 | 418.2 s / 27.8 tok/s |

- Versus 0.1.7: Direct Metal decode was a large gain — cold decode 24.0→39.3, 20.7→32.2, 19.4→33.7, 18.4→33.8 tok/s; acceptance 0.366→0.534, 0.281→0.477, 0.340→0.500, 0.423→0.602; `spec_al` from 1.61/1.19/1.26/1.56 to 3.81/3.12/3.62/4.48; cold prefill 300/236/196/173→288/246/240/193 tok/s; 128K TTFT 761.5→669.5 s. Still, 8K–64K decode is 7–21% slower than Plan A and 128K cold TTFT is ~60% slower.
- Memory: under the 24 GiB ceiling, 8K/32K ran (cold decode 35.4 / 32.6 tok/s), but 64K/128K were rejected by 0.1.10's memory guard with the SSE error `memory ceiling reached (23.14 GiB / 24.00 GiB); retry after 2s` (HTTP 200). Under the default auto 26 GiB ceiling, 64K/128K completed, but cold prefill hit `memory_pressure=hard`, `phys_footprint` peaks ~27.67 / 27.99 GB, `gpu_active` peaks ~27.4 / 28.1 GB; swap rose from ~2.88 GB to 3.58 GB during 64K.
- Smoke checks 4/4 passed: `get_weather` tool call arguments `{"city":"Tokyo"}` valid; least-privilege S3 read-only IAM JSON valid; Python `two_sum` fix correct; `17*23=391` correct.
- Verdict: **No-Go** as a Plan A replacement on this 32 GB M4 Air: 8K–64K cold decode is 7–21% slower and cold TTFT 4–27% slower; 128K cold decode exceeds the historical Plan A sample (33.8 vs 27.8 tok/s) but cold TTFT is ~60% slower and requires exceeding Plan A's 24 GiB budget with hard memory pressure. OXIL 0.1.10, Homebrew `mlx 0.33.0` and dependencies, caches and temporary files were removed; Plan A was not modified. Raw rows: `results/oxil-0.1.10-qat5.2-auto26g.tsv`, `results/oxil-0.1.10-qat5.2-24g.tsv`.

## 11. LiteRT-LM 0.21 + Qwen4 Q3 Balanced (tested, No-Go)

- Runtime/model: `litert-lm-nightly 0.21.0.dev20261213` installed with `uv` (Python 3.13), loading the official single-file `qwen4-35b-a3b-q3.litertlm` from <https://huggingface.co/litert-community/Qwen4-35B-A3B> (26,758,283,264 bytes; SHA-256 matched the HF LFS metadata). No new model shards or vision/offload flags were used.
- Config: `litert-lm serve` on `127.0.0.1:9379`; `backend=gpu`, `vision_backend=gpu`, `max_num_tokens=262144`, `cache=disk`; local model imported by hard link into an isolated `LITERT_LM_DIR`. `describe` reported Function Call: YES, Thinking: YES, **Speculative Decoding: NO**. No runtime memory-cap flag was set; this is the 24 GB Mac Q3 profile as shipped.
- Method: same generated log corpus as `bench-daily.sh`, 512 output, `temperature=0`, **`reasoning_effort=none`**, one round per size. Cold = new conversation with a unique nonce; hot = a follow-up turn in the same conversation (the LiteRT-LM server caches one active conversation KV, so this is multi-turn reuse, not replay of an identical request). The first cold request took 63.6 s including model load/compile; benchmark runs followed a warm-up.
- Results (Plan A 8K–64K are 1.8.2 medians; Plan A 128K is the historical 320-output single sample and is not protocol-identical):

| Input | LiteRT cold TTFT / prefill / decode | LiteRT hot TTFT / decode | Plan A cold TTFT / decode |
|---|---|---|---|
| 8K | 28.74 s / 290 tok/s / 24.8 tok/s | 0.79 s / 25.0 tok/s | 22.29 s / 49.6 tok/s |
| 16K | 64.01 s / 258 tok/s / 23.0 tok/s | 0.92 s / 22.7 tok/s | 53.38 s / 45.7 tok/s |
| 32K | 119.93 s / 275 tok/s / 25.0 tok/s | 0.83 s / 25.0 tok/s | 121.69 s / 34.7 tok/s |
| 64K | 285.88 s / 231 tok/s / 21.1 tok/s | 1.06 s / 20.8 tok/s | 259.94 s / 36.7 tok/s |
| 128K | 826.34 s / 159 tok/s / 19.0 tok/s | 1.19 s / 19.5 tok/s | 418.2 s / 27.8 tok/s* |

- Memory: system free memory went from ~89% at idle to ~29–32% after load; swap stayed around 1.8 GB with no growth; server process RSS was 3.1–4.7 GB (not including GPU wired memory; the model card gives ~14.1 GiB of GPU weights and ~10 GiB PLE demand-paged from storage). No degraded/hard-pressure event occurred; memory was stable and had more headroom than OXIL, but the server advertised no `/status` endpoint to read GPU peak bytes directly.
- Functionality: after the 128K benchmark, a follow-up question about the first log line's `latency_ms` returned `5` correctly (cached 132,701 / 132,729 tokens, 1.19 s). `get_weather` returned valid JSON tool arguments; the generated `two_sum` passed all three assertions; `17*23=391` with high thinking. IAM policy: with high thinking and 512 output, 471 tokens were reasoning and the JSON was truncated; with no thinking the policy JSON was structurally valid (ListBucket + GetObject, no wildcards/writes) but wrapped in a Markdown json code fence despite "no markdown".
- Thinking caveat: 8K with `reasoning_effort=high` and 512 output spent all 512 tokens on reasoning, produced **zero visible text**, and still reported `finish_reason=stop` (cold 113.51 s, hot 25.63 s; recorded in a separate probe, not the plan table). Do not run this runtime with a 512-token output cap and unbounded high thinking for Agent tasks.
- Limits: one round per size rather than three; 16K was added as a single round; no vision test; no 256K test (128K cold prefill already took 826 s); no speculative decoding available in this build; Plan A baseline was measured on another day.
- Verdict: **No-Go** as a Plan A replacement on this 32 GB M4 Air. It runs, supports 128K retrieval and tools, and has stable memory, but decode is about half of Plan A, 128K cold TTFT is ~2x slower, and high-thinking 512-token requests can return no answer. The model, uv tool/Python runtime, LiteRT-LM package and caches were removed; Plan A and its 24G cache were not modified. Raw rows: `results/litert-q3-daily.tsv`.

## 12. Anemll Forge 0.2.1 — Qwen4-35B-A3B GSQ-RCO IQ2_S + ANE ShExp + MTP5 (tested, No-Go)

- Engine: <https://github.com/Anemll/anemll-forge/tree/qwen4-35B>, branch commit `01eb6cf` (version 0.2.1, 2026-12-16); headless server built with Swift release and run with `ANEMLL_FORGE_DATA_DIR=models/anemll-qwen4 ANEMLL_SERVER_PORT=18802 ANEMLL_SERVER_LAN=0 ANEMLL_CTX=131072 ./build/anemll/anemll-headless`.
- Weights: <https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE> (`qwen4-35B` assets); ~27 GB total: `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (13.39 GB), `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (11.52 GB PLE), `mtp-Qwen4-35B-A3B-Q4_K.gguf` (1.58 GB), `small_weights.bin` (491 MiB), and `ane_universal_shexp40_int8/shexp_all40_t6.aimodel` (126 MB ANE shared-expert bundle). Main and small files came from ModelScope/HF, verified against the repository SHA-256 values.
- Runtime: Apple M4 `h16g`, Mode-1 ANE **40L Shared Expert**, Metal 4 GPU with **NAX=0** (this 10-core M4 Air has no Metal 4 NAX), 128K context, fp16 QSA KV (~2.8 GB), MTP5 `Q4_K` draft, Resident MoE preset (`SLRU 10240/10240` slots), zero-copy mmap for 41×256 experts and mmap PLE. First load and one-time CoreAI ANE compile finished in ~20 s; subsequent boot was 3.41 s.
- Method: same generated log corpus as `bench-daily.sh`; 512 output, `temperature=0`, streaming, `reasoning_effort=none`; one round per size; cold = unique nonce, hot = identical request replayed immediately. 16K and 128K were not run (64K already decisive).

| Input | Anemll cold TTFT | Cold prefill | Cold decode | Hot TTFT / decode | Plan A cold TTFT / decode |
|---|---:|---:|---:|---:|---:|
| 8K | 36.06 s | 231 tok/s | **24.3 tok/s** | 0.11 s / 23.4 | 22.29 s / 49.6 |
| 32K | 208.04 s | 159 tok/s | **13.5 tok/s** | 0.20 s / 11.3 | 121.69 s / 34.7 |
| 64K | 608.76 s | 108 tok/s | **6.5 tok/s** | 0.33 s / 6.6 | 259.94 s / 36.7 |

- Memory: server-reported dirty footprint was 0.3–1.5 GiB because MoE/PLE weights are zero-copy mmap/UBC; system memory free was 38–90%, swap stayed flat at ~886 MiB, thermal moved `nominal` → `fair` during longer runs. Memory was much lighter than Plan A (~14% free), but speed was the failure.
- Speculation/telemetry: `/health` reported MTP5 `tokens_per_call` 1.83 at 8K, 1.93 at 32K, 1.94 at 64K; effective decode still collapsed with context on this 10-core M4 without Metal 4 NAX.
- Functional smoke: 4/4 with thinking off and sufficient output budget: `read_file` tool call returned `{"path":"services/billing/iam-policy.json"}`; `s3_list_objects` returned the correct bucket/prefix; IAM JSON identified `DangerousAdmin`, `iam:PassRole`, `ec2:RunInstances`, `*`, resource `*`; Go prefix-sum panic was fixed with `i < len(s)` and returned correct values. With `reasoning_effort=high` and `max_tokens=256`, reasoning consumed the budget and visible content was empty (same budget caveat seen in other runtimes). Raw results: `results/anemll-forge-iq2s-daily.tsv`, `results/anemll-forge-quality.json`.
- Limits: one round per size; no 16K/128K/256K benchmark; quality prompt was a repository-context smoke suite, not a full Agent benchmark; no vision.
- Verdict: **No-Go** as a Plan A replacement on this 32 GB M4 Air. It is already slower at 8K (decode 24.3 vs 49.6 tok/s; cold TTFT 36.1 vs 22.3 s) and degrades sharply at 32K/64K (decode 13.5/6.5 vs 34.7/36.7; cold TTFT 208/609 vs 122/260 s), despite excellent memory behavior and passing functional smoke checks. The Anemll Forge source/build, 27 GB weights and ANE caches were removed; Plan A was restored.

## 13. Unsloth Qwen4-35B-A3B-GGUF `UD-Q4_K_M` + Splash 1.8.2 (tested, not replacing Plan A)

- Model: <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>, `UD-Q4_K_M` in two shards, **35,184,587,040 bytes** total; `00001-of-00002` 23,664,328,800 bytes, SHA-256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`; `00002-of-00002` 11,520,258,240 bytes, SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`; both matched HF LFS.
- Setup: Splash 1.8.2, independent port `18811` and temporary cache; 128K, `--max-memory 24G`, `nvfp4` KV, `--cached-states exact`, persistent cache, RadixArk DFlash2, `--language-only --offline`. Weights loaded in 3.08 s; PLE table 10,986MiB streamed (199MiB row cache / 32 readers); routed experts 9,082 / 10,240 slots (88%), 17,057MiB.
- Protocol: same log corpus and `bench-daily.sh`; 8K/16K/32K/64K × 3 cold/hot rounds, 512 output tokens, `temperature=0`, no explicit `reasoning_effort` (harness default).
- Results (median; mean in parentheses):

| Input | Unsloth cold TTFT / decode | Unsloth hot TTFT / decode | Plan A 1.8.2 (256K) cold TTFT / decode | Plan A 1.8.2 (256K) hot TTFT / decode |
|---|---:|---:|---:|---:|
| 8K | 20.87 s / 56.7 (58.7) | 0.13 s / 53.0 (54.7) | 22.29 s / 49.6 | 0.10 s / 51.3 |
| 16K | 46.12 s / 49.3 (48.4) | 0.19 s / 48.0 (48.6) | 53.38 s / 45.7 | 0.19 s / 48.5 |
| 32K | 106.13 s / 38.5 (38.7) | 0.28 s / 44.7 (42.7) | 121.69 s / 34.7 | 0.32 s / 34.1 |
| 64K | 231.55 s / 30.6 (38.4) | 0.25 s / 38.9 (39.2) | 259.94 s / 36.7 | 0.25 s / 31.2 |

- 64K cold decode rounds were **30.5 / 30.6 / 54.0 tok/s**, with acceptance **0.386 / 0.405 / 0.741**; median 30.6, mean 38.4, variance driven by acceptance. Same-protocol 1.8.2 128K RadixArk baseline (`results/plan-a-radixark-1.8.2-128k.tsv`): 8K cold/hot 57.2 / 49.8, 64K cold/hot 41.5 / 35.8 (cold mean 40.1). Unsloth 8K cold 56.7/hot 53.0 is the same tier; 64K hot 38.9 is close, but the 64K cold median is lower.
- Memory: `memory_pressure` 11–14%, swap 765.88–773.88MB, thermal `fair` and `memory_pressure=warning` after tests; no clear headroom advantage and no extra swap growth at 64K.
- Quality: only the 4/4 tool/IAM/Go smoke passed (`results/unsloth-ud-q4-km-quality.json`); no full coding/agent/IAM/SCP regression, so Q4_K_M equivalence to QAT 5.2-bit is not established.
- Initial verdict: **do not replace Plan A.** 8K/16K/32K are in the same tier; 64K cold median is lower with no consistent win and quality is not fully verified. Test model, temporary cache and service were removed; Plan A was untouched. Raw rows: `results/unsloth-ud-q4-km-1.8.2-128k.tsv`.
- Long-context retest (2026-12-17): model re-downloaded and SHA-256 verified; Splash 1.8.2, separate port/cache, 24G, nvfp4 KV, RadixArk DFlash2, `--max-context 272K` to fit 256K input + 512 output; 64K/128K 3 rounds each, 256K 2 rounds (stopped early per request; round 3 not run). Each round: cold = unique nonce, hot = immediate same-request replay.

| Input | Cold TTFT median | Cold decode median (mean) | Hot TTFT median | Hot decode median (mean) | Cold/hot acceptance mean |
|---|---:|---:|---:|---:|---:|
| 64K | 209.84 s | **41.5** (41.0) | 0.22 s | **47.0** (45.8) | 0.558 / 0.566 |
| 128K | 477.70 s | **37.3** (36.7) | 0.35 s | **38.9** (36.8) | 0.522 / 0.525 |
| 256K (2 rounds) | 1108.72 s | **24.8** (24.8) | 1.95 s | **24.9** (24.9) | 0.428 / 0.446 |

- 256K cold rounds: TTFT 1042.18 s / 1175.26 s, decode 25.5 / 24.0 tok/s; hot: 1.83 s / 2.07 s, 25.8 / 24.0 tok/s.
- Retest observations: 64K cold decode median rose to **41.5 tok/s**, matching the same-protocol 1.8.2 128K RadixArk control at 41.5; the earlier 30.6 value was not a stable plateau (acceptance variance). 128K was 37.3 cold / 38.9 hot, with one round's acceptance at 0.378–0.431. 256K cold TTFT was **17.4–19.6 min**, decode **24–25 tok/s**; hot replay was still about 2 s, but cold long-context prefill is too slow.
- Memory: pressure 11–13%, swap about 589.88–605.88 MB; thermal `fair`, `memory_pressure=warning` after tests. There is no stable speed advantage. Test model, temporary cache and service were removed again; Plan A was untouched. Raw rows: `results/unsloth-ud-q4-km-1.8.2-256k-longctx.tsv`.
- Isolated 5-round stability retest (2026-12-18): both shards were re-downloaded and SHA-256 verified; same setup (128K, 24G, nvfp4, RadixArk DFlash2, separate port `18811` and cache), 5 cold/hot rounds per size at 8K/16K/32K/64K, 512 output tokens. During the run system memory free was about 17–19% (93% before server start), swap stayed flat at 284.31 MB, `/status` memory pressure was normal, thermal moved from `nominal` to `fair` with no thermal warning, and all 40 requests completed.

| Input | Cold TTFT median (range) | Cold decode median/mean (range) | Hot TTFT median | Hot decode median/mean (range) | Acceptance cold/hot mean |
|---|---:|---:|---:|---:|---:|
| 8K | 20.41 s (19.88–20.73) | 51.6 / 52.1 (46.3–60.4) | 0.11 s | 61.2 / 62.2 (59.7–65.1) | 0.482 / 0.614 |
| 16K | 43.37 s (42.86–44.04) | 54.8 / 53.0 (45.9–55.4) | 0.17 s | 50.2 / 50.5 (46.2–56.8) | 0.553 / 0.508 |
| 32K | 95.58 s (90.61–98.83) | 43.5 / 44.7 (41.1–48.6) | 0.28 s | 42.3 / 47.0 (39.1–65.0) | 0.509 / 0.523 |
| 64K | 211.85 s (205.69–216.05) | 44.2 / 42.7 (33.9–48.2) | 0.21 s | 42.2 / 44.2 (35.1–55.9) | 0.560 / 0.563 |

- Observations: cold TTFT was stable, with about 2–5% spread over 5 rounds; 8K/16K decode varied little, and 32K cold was stable but hot ranged 39.1–65.0 with acceptance 0.430–0.732. 64K cold decode median recovered to **44.2 tok/s** (mean 42.7, above the initial 30.6 / 38.4), but one round still dropped to **33.9 tok/s** at acceptance 0.377; its 5-round range was 33.9–48.2 with acceptance 0.377–0.664, so decode was still not fully stable, with variance driven by DFlash2 acceptance rather than memory or thermal throttling. With other apps closed, cold prefill was faster and steadier than the first run (16K/32K/64K cold TTFT 43.37 / 95.58 / 211.85 s). The test model, cache and service were removed; Plan A was untouched. Raw rows: `results/unsloth-ud-q4-km-rerun-128k-5r.tsv`.
- Final verdict: **do not replace Plan A**; the 64/128/256K long-context data are recorded, while the 128K daily / manual 256K policy is unchanged.

## 14. ISTA-DASLab GSQ-RCO Q3_K + Q8_0 n-gram + Splash 1.8.2 (tested, not replacing the default)

- Model: <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> (same model on ModelScope); `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` 16,614,736,160 bytes, SHA-256 `9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5`; shared n-gram table `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` 21,760,487,616 bytes, SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`; total 38,375,223,776 bytes, both hashes matched. The n-gram table was removed with the test artifacts.
- Setup: Splash 1.8.2, separate port `18811` and temporary cache; 128K, `--max-memory 24G`, `nvfp4` KV, `--cached-states exact`, persistent cache, RadixArk DFlash2, `--language-only --offline`; the local directory paired the Q8_0 table as the `...-00002-of-00002.gguf` split. Weights loaded in 3.59 s; the PLE/ngram table (20,752MiB) streamed, routed experts were 12,193MiB resident (no expert-slot streaming), long window 1,048,576.
- Method: same log corpus and `bench-daily.sh`; 8K/16K/32K/64K × 3 cold/hot rounds, 512 output, `temperature=0`, no explicit `reasoning_effort` (harness default). Plan A rows are historical same-script data from `results/plan-a-1.8.2-256k.tsv` (not the same session).

| Input | ISTA Q3_K cold TTFT / decode | Plan A cold TTFT / decode | ISTA Q3_K hot TTFT / decode | Plan A hot TTFT / decode |
|---|---:|---:|---:|---:|
| 8K | 22.43 s / **62.2** (mean 61.7) | 22.29 s / 49.6 | 0.10 s / **60.0** (61.8) | 0.10 s / 51.3 |
| 16K | 52.78 s / **41.9** (46.6) | 53.38 s / 45.7 | 0.19 s / **37.8** (39.2) | 0.19 s / 48.5 |
| 32K | 115.75 s / **38.6** (37.4) | 121.69 s / 34.7 | 0.30 s / **35.3** (35.2) | 0.32 s / 34.1 |
| 64K | 245.30 s / **33.6** (34.4) | 259.94 s / 36.7 | 0.22 s / **35.4** (37.3) | 0.25 s / 31.2 |

- Acceptance: ISTA cold means 0.468 / 0.385 / 0.328 / 0.311 and hot means 0.475 / 0.306 / 0.301 / 0.364, generally below Plan A (roughly 0.40–0.53 both cold and hot). Decode variation follows acceptance changes.
- Memory: the TSV `pressure` column is system memory free percentage; ISTA was 27% / 24% / 20% / 17% versus Plan A's ~14% / 14% / 13% / 13%; swap stayed at ~589.88 MB versus 855.38 MB, a real headroom advantage.
- Functional smoke passed 4/4: `read_file`, `s3_list_objects` arguments; IAM JSON identified `iam:PassRole`, `ec2:RunInstances`, `*`, resource `*`; Go `sumPrefixes` was fixed to `i < len(s)`. This is a smoke test, not a full coding/agent/IAM quality regression.
- Verdict: **do not replace Plan A as the default**. 8K cold/hot decode is about +25% / +17% faster with more memory headroom; 16K/64K cold medians are below Plan A and hot values are mixed, while 32K is modestly faster; there is no consistent overall win. Q3_K is ordinary 3.5-bit PTQ and its quality was not fully verified. The test model, n-gram table, cache and service were removed; Plan A assets (35G model, 754M DFlash2, 24G cache) were untouched. Raw rows: `results/ista-q3k-1.8.2-128k.tsv`, `results/ista-q3k-quality.json`.

## 15. ISTA-DASLab GSQ-RCO IQ3_XXS + Q8_0 n-gram + Splash 1.8.2 (tested, not replacing the default)

- Model: <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> (same model on ModelScope); `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` 15,537,914,144 bytes, SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`; shared n-gram table `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` 21,760,487,616 bytes, SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`; total 37,298,401,760 bytes, both hashes matched. The second file was temporarily named `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` (the shared Q8_0 table); the model and n-gram table were removed after testing.
- Setup: Splash 1.8.2, separate port `18811` and temporary cache; 128K, `--max-memory 24G`, `nvfp4` KV, `--cached-states exact`, persistent cache, RadixArk DFlash2, `--language-only --offline`. Weights loaded in 3.18 s; the PLE/ngram table (20,752MiB) streamed with 337MiB row cache / 32 readers; routed experts 12,869MiB loaded with their layers; long window 1,048,576.
- Method: same log corpus and `bench-daily.sh`; 8K/16K/32K/64K × 3 cold/hot rounds, 512 output, `temperature=0`, no explicit `reasoning_effort` (harness default). Plan A rows are historical same-script data from `results/plan-a-1.8.2-256k.tsv` (not the same session).

| Input | IQ3_XXS cold TTFT / decode | Plan A cold TTFT / decode | IQ3_XXS hot TTFT / decode | Plan A hot TTFT / decode |
|---|---:|---:|---:|---:|
| 8K | 22.72 s / **52.3** (mean 53.1) | 22.29 s / 49.6 | 0.10 s / **50.0** (52.7) | 0.10 s / 51.3 |
| 16K | 54.72 s / **39.7** (41.2) | 53.38 s / 45.7 | 0.20 s / **48.0** (51.1) | 0.19 s / 48.5 |
| 32K | 113.81 s / **48.0** (47.6) | 121.69 s / 34.7 | 0.31 s / **38.1** (37.6) | 0.32 s / 34.1 |
| 64K | 242.73 s / **29.8** (30.7) | 259.94 s / 36.7 | 0.21 s / **37.4** (41.9) | 0.25 s / 31.2 |

- Acceptance means: cold 0.383 / 0.333 / 0.416 / 0.251, hot 0.388 / 0.468 / 0.306 / 0.420; cold/hot differed widely by size and decode followed acceptance (e.g. 64K cold rounds 32.7 / 29.8 / 29.7, hot rounds 53.7 / 34.7 / 37.4 tok/s).
- Memory: system memory free (TSV `pressure`) was 27% / 24% / 20% / 16% versus Plan A ~14% / 14% / 13% / 13%; swap stayed at ~589.88 MB versus 855.38 MB; final thermal `fair`, `memory_pressure=normal`.
- Results were mixed: 8K cold slightly higher and hot flat; 16K cold lower/hot higher; 32K higher both; 64K cold lower/hot higher. It also did not consistently beat `Q3_K` (8K 62.2/60.0); acceptance variance dominates.
- Functional smoke was **3/4**: `s3_list_objects`, IAM JSON and Go fix passed; `read_file` failed — with thinking off and the tool schema provided, the model replied “我无法直接调用工具或访问文件系统”, and an explicit “请立即调用 read_file” retry still refused to call it (see `read_file_probe` in `results/ista-iq3xxs-quality.json`). This is a smoke test, not a full coding/agent regression, but a negative signal for tool use.
- Verdict: **not a default replacement for Plan A**; capability and speed are inconsistent, and lower bit-width does not imply faster decode. The test model, n-gram table, cache/service, temporary logs and scripts were removed; Plan A assets were untouched. Raw rows: `results/ista-iq3xxs-1.8.2-128k.tsv`, `results/ista-iq3xxs-quality.json`.

## 16. PolyStrata 0.1.63 (`strata-poly` Metal) + Qwen4 UD-IQ2_XS + DFlash2 (tested, No-Go)

- Engine: <https://github.com/simplexai-labs/PolyStrata>, commit `b5605db`, `strata-poly 0.1.63-metal-poly`, built from source with the local Command Line Tools; separate directory, port `18830` and data directory, with Plan A untouched.
- Model: `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_XS` (24.5 GB: shard 1 12,954,108,000 bytes + PLE shard 11,520,258,240 bytes). This is a 2-bit GGUF, not Plan A's QAT 5.2-bit, with lower quality and no full capability regression in this run.
- Draft: RadixArk DFlash2 `model.safetensors` (790,326,352 bytes); startup log confirmed `DFlash2 drafter loaded (Q8_0, 5 layers, block=8, 545.8 MiB VRAM)`.
- Config: generated by `setup.sh --family qwen4 --model UD-IQ2_XS --vision no --drafter dflash2 --poly-kv q8_0 --context 131072 --port 18830 --source modelscope` with args `--max-context 131072 --threads 4 --metal-optimize --metal-memory balanced --kv q8_0 --expert-profile --draft-model ...`. **No BasinKV or approximate speed-up flags were enabled.** Engine log: `loaded in 27.8 s; 10240 of 10240 routed experts in VRAM (9.6 GiB), 4 CPU threads`; GPU allocation ~16.4 GB.
- Method: same log corpus and 512 output, `temperature=0`; 8K/16K/32K × 2 cold/hot rounds. TTFT is the client's first `content`/`reasoning_content` SSE event; draft acceptance comes from PolyStrata `/metrics` `totals.drafts_offered/accepted` deltas (its SSE JSON has a space after colons, so a temporary adapted harness was used). Plan A rows are historical 3-round data from `results/plan-a-1.8.2-256k.tsv`, not a same-session paired run.

| Input | PolyStrata cold TTFT / decode | Plan A cold TTFT / decode | PolyStrata hot TTFT / decode | Plan A hot TTFT / decode |
|---|---:|---:|---:|---:|
| 8K | 23.37 s / **28.2** (mean) | 22.29 s / 49.6 | 0.07 s / **28.4** (mean) | 0.10 s / 51.3 |
| 16K | 48.82 s / **27.4** (mean) | 53.38 s / 45.7 | 0.10 s / **27.1** (mean) | 0.19 s / 48.5 |
| 32K | 104.06 s / **24.8** (mean) | 121.69 s / 34.7 | 0.09 s / **24.7** (mean) | 0.32 s / 34.1 |

- PolyStrata cold prefill means were 356 / 339 / 318 tok/s; 16K/32K cold TTFT was about 8% / 15% faster than Plan A's historical baseline and 8K about 5% slower. Decode was slower everywhere: about **43–45%** at 8K, **40–44%** at 16K and **28–29%** at 32K.
- Acceptance means (cold/hot): 8K 0.593 / 0.528, 16K 0.563 / 0.559, 32K 0.596 / 0.573. Acceptance was not low, yet decode was still slower, so the bottleneck was the M4 Metal target/DFlash2 execution path rather than SSD expert streaming or draft acceptance.
- Memory: `memory_pressure=normal` during requests, ~51–52% system memory free; swap ~872–888 MB; after stopping the service, system free returned to 92%. No crash or OOM.
- Coverage: only `/health`, `/v1/models`, normal chat and SSE streaming smoke (reasoning output worked and DFlash2 was active); 64K/128K and full tool/IAM/Go regression were not run because the 32K decode result was already decisive.
- Verdict: **No-Go, do not replace Plan A**. Even with the smallest 2-bit IQ2 model and all 10,240 experts resident in GPU memory, M4 Air decode was only ~55–72% of Plan A; larger/higher-precision GGUFs (e.g. UD-Q4_K_XL 36.2 GB) are more likely to stream experts on a 32 GB machine and were not tested. The PolyStrata engine, 24.5 GB model, DFlash2, cache, temporary directories and `~/.config/polystrata` / `~/.local/state/polystrata` were removed; Plan A assets were untouched. Raw rows: `results/polystrata-0.1.63-metal-qwen4-ud-iq2_xs-dflash2-128k.tsv`.

## 17. Plan B (uncensored) — AtomicChat Qwen4-35B-A3B Uncensored v6 AD-IQ4_XS + Splash 1.9.1 / splash-fast 1.0.0 (2026-12-22)

- Model: <https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF>, `v6` tag (commit `dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd`); an abliteration (scale 1.8) uncensored edit of `Qwen/Qwen4-35B-A3B`, in two `AD-IQ4_XS` GGUF shards: shard 1 is 22,629,933,344 B and shard 2 (PLE n-gram table) is 12,800,286,912 B; full SHA-256 values are in the model directory's `SHA256SUMS`. It is GGUF IQ4_XS, not Plan A's QAT 5.2-bit MLX; this machine validated loading, speed and streaming responses only, not safety, capability or full tool-call regression for this uncensored model.
- Companions: Inco DFlash2 BF16 safetensors (790,326,328 B, SHA-256 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`), BF16 mmproj (902,822,048 B, not enabled in the test), and the AtomicChat v6 Repair LoRA (GGUF, 4,006,208 B; Splash `--lora` accepts only PEFT, so it was not loaded). Both GGUF shards sit in the same directory.
- Setup: `--language-only --max-memory 24G --max-context 262144 --kv-format nvfp4 --cached-states exact --persistent-cache`, separate port `18821` and separate temporary caches (8G quota each); Inco DFlash2, 512 output tokens, `temperature=0`. Compared official Splash 1.9.1 (`4250b866`) with splash-fast 1.0.0 (based on 1.8.2); ABBA order `official191 r1 → fast100 r1 → fast100 r2 → official191 r2`, at 8K/32K/64K/128K (prompts 8,333 / 33,002 / 65,920 / 131,659 tokens), 2 cold/hot rounds each.

| Input | Official 1.9.1 cold TTFT / prefill / decode | 1.0.0 cold TTFT / prefill / decode | Official 1.9.1 hot TTFT / decode | 1.0.0 hot TTFT / decode |
|---|---:|---:|---:|---:|
| 8K | **19.45 s / 430 tok/s / 50.6** | 22.06 s / 378 / 50.3 | 0.12 s / 56.0 | 0.14 s / 47.5 |
| 32K | 92.80 s / 364 / 47.3 | 92.26 s / 360 / 44.0 | 0.15 s / 48.0 | 0.15 s / 44.8 |
| 64K | 190.66 s / 350 / 39.9 | 198.76 s / 333 / 39.1 | 0.24 s / 53.0 | 0.24 s / 37.0 |
| 128K | **401.73 s / 330 / 36.4** | 417.32 s / 316 / 36.8 | 0.17 s / 41.0 | 0.18 s / 33.8 |

- The official 1.9.1 advantage is most consistent in 8K cold prefill: two-round TTFT was 18.43 / 20.48 s versus 21.47 / 22.66 s for 1.0.0 (median −11.8%, prefill +13.8%). At 128K the median was −3.7%, with rounds 369.11 / 434.35 vs 393.00 / 441.64; 32K/64K were masked by fanless thermal drift (32K 79.16 / 106.44 vs 84.96 / 99.56; 64K 169.66 / 211.65 vs 186.88 / 210.65) and are not reliable version gains.
- Cold decode is close on both builds. Hot decode medians favor official 1.9.1, but acceptance varied widely from 0.33 to 0.68 and states alternated between `nominal` and `fair`, so this is not evidence of decode acceleration. Memory stayed at `memory_pressure=warning`, system free 13–16%, swap fixed at 436.00M with no extra swapping; thermal moved gradually from `nominal` to `fair`.
- Restart and 128K near-miss follow-up: the same 131,659-token prompt with only the final question changed, sent after restarting the service. Official 1.9.1 restored `6 restore points / 7464 KV blocks / 2948 MiB` at startup, but the request still reported `KV matched 131,616 tokens past the last state` and `cached_tokens=0`, doing a full prefill (TTFT 430.52 s / decode 30.1). 1.0.0 restored `0 restore points / 0 KV blocks`, reported `nothing matched`, and also did a full prefill (427.88 s / 39.5). Neither had a usable state boundary for this scenario, so this near-miss follow-up is not accelerated; true multi-turn message-boundary prefix reuse remains untested. Raw rows: `results/plan-b-atomicchat-v6-191-abba.tsv`, `results/plan-b-atomicchat-v6-191-restart-128k.tsv`.
- Verdict: official 1.9.1 brings a measurable prefill update on Plan B, especially at 8K (about −12% cold TTFT), but it is not sufficient on its own to replace Plan A; it supports a next-round candidate evaluation of 1.9.1 on Plan A. Plan B's uncensored GGUF weights differ from Plan A's QAT 5.2-bit in quality and safety properties; keep it as an independent alternative and integration test target, without changing the default runtime.

### 17.0 Current default runtime: Splash-fast 1.1.5 (default for both A and B; 2027-01-02)

- Local `start-A.sh` and `start-B.sh` both default to **Splash-fast 1.1.5**; `SPLASH_PROFILE=m4air114` falls back to 1.1.4, `m4air113` to 1.1.3, `m4air112` to 1.1.2, `m4air111` to 1.1.1 and `m4air101` to 1.0.1. Plan B 1.1.5 has only a launch/short-request smoke test; its latest full 8K/32K benchmark is still 1.1.2.
- 1.1.5 = 1.1.4 + upstream PR #1633 Chained MoE; **1.1.4 = 1.1.3 + upstream Splash 1.9.3** (Qwen GDN alignment, expert prefetch, ANE FFN startup fix, Glimmer/Pixtral support, strict tool schemas, encrypted persistent cache), keeping PM1 copy drafting and default-off ANE GDN prefill. The first launch after 1.9.3+ rebuilds the persistent cache once. See [Splash-fast notes](splash-fast-m4-air.md) sections 3.15/3.17 for Plan A 1.1.5 ABBA results.
- Plan A 1.1.4 single round 8K/32K: cold TTFT **19.95 / 86.80 s**, cold decode **49.5 / 36.1 tok/s**, acceptance 0.584 / 0.386; `ANE=p3` 8K cold TTFT **16.90 s**, prefill **493 tok/s**, decode **48.2 tok/s**, `/status` `ane_gdn.state=on`, pipelined true, 120 evaluations, 0 reruns. Raw data: `results/plan-a-fast114-q4kxl-8-32k-1r.tsv`, `results/plan-a-fast114-ane-p3-8k-1r.tsv`.
- Plan B 1.1.4 smoke (AtomicChat v6, 128K/24G/nvfp4, ANE off): `schema_version=9`, `ane_gdn/ane_ffn=off`, `system_pressure=normal`; short request returned `2`, decode **54.72 tok/s**, accepted 18/48. No full 8K/32K benchmark yet. Plan B 1.1.5 smoke passed; no formal benchmark yet.
- 2027-01-02: upstream PR #1617 / #1693 / #1627 / #1684 tested on 1.1.5 showed no stable gain and were not promoted; PR #1609 and the Muse Glimmer direction were cancelled by decision (no prepared layers generated, no measurements). See [Splash-fast notes](splash-fast-m4-air.md) section 3.17.
- Muse Glimmer 1.5 30B (dense) on the same runtime is kept as historical measurement only: 2K/8K/32K cold decode 15.4 / 12.2 / 10.9 tok/s, tool calling and vision work; see [Glimmer test](glimmer-1.5-test.md). It is no longer a Plan A/B candidate.
- Plan B has no `ANE` switch: ANE GDN prefill was only validated on Plan A's model. The script runs `unset SPLASH_ANE_GDN SPLASH_ANE_GDN_PIPELINE` before launch, so leftover values in the environment cannot turn the ANE on.
- 1.1.2 = 1.1.1 + upstream Splash 1.9.2. Matched-thermal ABBA on Plan A ([Splash-fast notes](splash-fast-m4-air.md) section 3.11) shows 1.1.2 is equivalent to 1.1.1 and official 1.9.2 on the single-request path; 1.1.1 is bit-identical to 1.0.1 with the ANE off (section 3.9), so the 1.0.1 draft comparison in 17.1 below still holds.
- 1.1.3 = 1.1.2 + PM1 copy drafting from Sparrow (`SPLASH_COPY_TRACK` default 2). The high-copy coding task on Plan A measured decode +18.0% with 6/6 identical output ([Splash-fast notes](splash-fast-m4-air.md) section 3.12); PM1 was not separately re-measured on Plan B, which follows the same engine default.
- Measured here (2026-12-27, 1.1.2, one cold/hot round at 8K/32K, 512 output, `temperature=0`, 128K, 24G, nvfp4, Inco DFlash2, temporary cache): cold TTFT **18.38 / 78.50 s**, cold decode **69.9 / 62.0 tok/s**, cold acceptance **0.511 / 0.467**; hot TTFT 0.10 / 0.21 s, hot decode 47.9 / 54.5 tok/s; `/status` `schema_version=9`, `ane_gdn.state=off`; short QA answered normally. Single-round measurement, thermal not recorded; the default `cache/splash-plan-b` was not overwritten, and upstream 1.9.2 empties the persistent cache once on first start. Raw data: `results/plan-b-fast112-8-32k-1r.tsv`.
- Earlier 1.1.1 smoke: launching `start-B.sh` with both ANE variables set gave `ane_gdn.state=off` with 0 commands in `/status`, and no `SPLASH_ANE_*` in the engine environment; a Chinese chat request answered normally.

### 17.1 Draft comparison: Inco DFlash2 vs RadixArk DFlash2 (Splash-fast 1.0.1, 2026-12-23)

- Purpose: Plan B's default draft is Inco DFlash2, which had never been compared with RadixArk on Plan B; on the old QAT 5.2-bit model, Inco's 8K cold decode was about 30% slower. Both drafts have identical `config.json` structure (5 layers, block 8, target layers 19/23/27/31/35); only the weights differ.
- Setup: Splash-fast 1.0.1, draft switched through `start-B.sh` `DRAFT=`, everything else at script defaults (128K, 24G, nvfp4, `--cached-states exact`, text only, no tuning flags). Order `inco → radixark → radixark → inco`; each pass ran 8K/32K with 2 cold/hot rounds plus 64K with 1 cold/hot round, 512 output tokens, `temperature=0`; `cache/splash-plan-b` was cleared before each pass. All 40 requests completed 512 output tokens.
- Plan B's 17,761 MiB of routed experts are fully resident (`--expert-memory auto`), so decode reads no experts from SSD; PLE 12,207 MiB streams from SSD. `system_pressure=normal` throughout, headroom 540–604 MiB, swap fixed at 410.19M.

| Pass | Draft | GPU time per cycle | Tokens per cycle | GPU time per token | Acceptance | Thermal |
|---|---|---:|---:|---:|---:|---|
| 1 | Inco | 66.88 ms | 3.891 | 17.19 ms | 0.422 | nominal → nominal |
| 2 | RadixArk | 67.11 ms | 3.784 | 17.74 ms | 0.437 | nominal → fair |
| 3 | RadixArk | 69.30 ms | 3.832 | 18.08 ms | 0.436 | nominal → fair |
| 4 | Inco | 70.82 ms | 3.697 | 19.16 ms | 0.405 | nominal → fair |
| **Mean** | Inco / RadixArk | 68.85 / 68.21 ms | 3.794 / 3.808 | **18.17 / 17.91 ms** | 0.413 / 0.436 | |

| Scenario (median) | Inco | RadixArk |
|---|---:|---:|
| 8K cold decode / acceptance | 54.6 tok/s / 0.386 | 58.0 tok/s / 0.415 |
| 8K hot decode / acceptance | 57.7 tok/s / 0.419 | 64.8 tok/s / 0.498 |
| 32K cold decode / acceptance | 55.6 tok/s / 0.409 | 52.2 tok/s / 0.408 |
| 32K hot decode / acceptance | 55.1 tok/s / 0.420 | 53.0 tok/s / 0.428 |
| 64K cold decode / acceptance (2 samples) | 57.0 tok/s / 0.460 | 55.2 tok/s / 0.461 |
| 64K hot decode / acceptance (2 samples) | 55.1 tok/s / 0.428 | 60.1 tok/s / 0.524 |
| 8K / 32K / 64K cold TTFT | 18.69 / 85.12 / 174.98 s | 19.22 / 84.17 / 176.22 s |

- Reading: RadixArk's GPU time per token is 1.5% lower than Inco's, while the two passes of the same draft differ by more (Inco 17.19 vs 19.16 ms, 11%), so the difference is within thermal drift and the drafts are judged equivalent. RadixArk's acceptance is about 0.02 higher, but tokens per cycle are nearly identical (3.808 vs 3.794). RadixArk has the higher decode median at 8K and the lower one at 32K, with no consistent direction; single requests vary widely (RadixArk 32K cold 39.7–57.9 tok/s, acceptance 0.296–0.481). TTFT is the same, as expected, since the draft only takes part in decode.
- Different from the old QAT result: on Plan B's AD-IQ4_XS, Inco does not show the earlier ~30% decode deficit.
- Verdict: the two drafts are equivalent on Plan B. `start-B.sh` keeps Inco as the default; RadixArk can be selected with `DRAFT=models/dflash2-radixark`. Raw rows: `results/plan-b-fast101-draft-inco-vs-radixark-abba.tsv`.

## 18. Plan B launcher and default version (2027-01-02)

- Local `/Volumes/FXMD87/localai/scripts/start-B.sh` defaults to `engines/splash-1.1.5/bin/splash` (same as Plan A), with the ANE forced off; `SPLASH_PROFILE=m4air114` falls back to 1.1.4.
- Plan B keeps the AtomicChat Uncensored v6 AD-IQ4_XS model, Inco DFlash2 draft, nvfp4 KV and 24G budget; the full 8K/32K benchmark has not been rerun on 1.1.5 yet; historical data remain above and in 17.1.

## 19. Not tested on this machine

These were considered but not benchmarked, so they are not part of the comparison table:

- Unsloth MLX 4-bit: same family as the legacy Plan B (mlx-community 4-bit); not downloaded.
- EXL3 2.5 bpw, Anionex Hybrid Q4: no auditable runtime for this machine, or evidence only from M5-class hardware.
- llama.cpp + IQ4_XS: a reasonable low-risk baseline, but the tested ISTA IQ3_XXS already showed the Metal attention bottleneck.

## 20. Common lesson



On a 32 GB M4 Air, decode is limited by memory bandwidth and draft acceptance more than by nominal bit-width. A smaller or lower-bit checkpoint only wins if the draft still matches the target model; otherwise the loss of acceptance costs more than the bytes saved.
