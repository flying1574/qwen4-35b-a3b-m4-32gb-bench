# Alternatives tested on this machine

> 中文版：[其他方案](../zh-CN/alternatives.md)

All plans use 512-output-token requests and the same 24 GiB server budget unless noted. “Memory” is server memory. Every plan below was slower than Plan A on this M4 Air; the numbers are kept so others do not repeat the same dead ends.

## 1. Plan B — mlx-community 4-bit + Splash + DFlash2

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

## 6. Not tested on this machine

These were considered but not benchmarked, so they are not part of the comparison table:

- Unsloth MLX 4-bit: same family as Plan B; not downloaded.
- oMLX 0.8.6 + oQ4e: reported native DFlash2 gain of only ~1.7%, and QSA KV not settled; blocked on upstream fixes.
- EXL3 2.5 bpw, Strata-Metal, Qwegn, Anionex Hybrid Q4: no auditable runtime for this machine, or evidence only from M5-class hardware.
- llama.cpp + IQ4_XS: a reasonable low-risk baseline, but the tested ISTA IQ3_XXS already showed the Metal attention bottleneck.

## 7. Common lesson

On a 32 GB M4 Air, decode is limited by memory bandwidth and draft acceptance more than by nominal bit-width. A smaller or lower-bit checkpoint only wins if the draft still matches the target model; otherwise the loss of acceptance costs more than the bytes saved.
