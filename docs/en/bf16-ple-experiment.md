# BF16 PLE experiment (quality-first, not adopted)

> 中文版：[BF16 PLE 实验](../zh-CN/bf16-ple-experiment.md)

**Question:** Plan A’s 20.5B N-gram PLE is stored as affine 4-bit (g32, BF16 scales/biases). Does dequantizing it to BF16 improve quality, and what does it cost in speed?

**Answer:** BF16 PLE runs only on Splash **1.8.1+**, not 1.8.0. Under 1.8.1 it is quality-neutral on the probes we ran, speed-neutral within noise, and costs 26 GiB more model data plus 0.4 GiB more PLE cache. It is not used for daily Plan A; the copy was removed.

## 1. What was converted

The QAT checkpoint’s PLE table:

```text
language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.N.weight  U32  [1250028, 16]
...scales  BF16 [1250028, 4]
...biases  BF16 [1250028, 4]
```

- 128 shards, **160,003,584 rows**, 128 values per row.
- Affine 4-bit, group size 32: 64 B codes + 8 B scales + 8 B biases = **80 B/row**.
- Stored table: **11.92 GiB**.
- Dequantized `value = code * scale + bias`, BF16 output: **256 B/row**, table **38.15 GiB**.
- Converted model copy grew from 35 GiB to **60.69 GiB**.

## 2. Engine compatibility

- **Splash 1.8.0** refuses the converted model:

```text
...ngram_embedding.shards.0 is unquantized; Splash loads quantized projections
```

- **Splash 1.8.1** loads it and serves it normally. Homebrew’s tap now provides 1.8.1. This is the only reason the experiment could run; Plan A with 4-bit PLE works on both versions.

## 3. Speed under the same engine (Splash 1.8.1)

128K context, `nvfp4` KV, 512 output tokens, temperature 0. Medians of 3 rounds for 8K/16K; 2 rounds for 32K. Both models used the same draft, budget and machine.

| Input | 4-bit PLE cold / hot decode | BF16 PLE cold / hot decode | 4-bit cold TTFT / prefill | BF16 cold TTFT / prefill |
|---|---:|---:|---:|---:|
| 8K | 39.8 / 38.2 tok/s | 39.0 / 44.7 tok/s | 22.4 s / 371 tok/s | 23.4 s / 356 tok/s |
| 16K | 37.3 / 39.1 tok/s | 36.5 / 38.6 tok/s | 48.9 s / 338 tok/s | 53.6 s / 308 tok/s |
| 32K | 34.8 / 42.2 tok/s | not measured | 105.2 s / 314 tok/s | not measured |

- Cold decode is flat (4-bit +2% at 8K/16K).
- BF16’s 8K hot median is higher, but its three runs were **44.7 / 38.3 / 53.1**; the median is dominated by one fast sample.
- Cold TTFT/prefill did **not** improve in this run; earlier BF16 runs showed 9–15% faster cold prefill, so the effect is within thermal/session noise.
- There is no stable speed argument for BF16.

## 4. Runtime cost

| Item | 4-bit PLE | BF16 PLE |
|---|---:|---:|
| PLE table | 11.92 GiB | **38.15 GiB** |
| Model copy | 35 GiB | **60.69 GiB** |
| PLE row cache (auto) | ~216 MiB | **~596 MiB** (2M rows) |
| Expert slots | 9,090–9,142 | **8,929** |
| Decode expert hit | ~99.1% | ~98.2% |
| PLE stage p50 | ~1.0 ms | ~1.0 ms |

The PLE row cache is not persisted across restarts; hit rates depend on the current conversation. In the benchmark session BF16 reached 93.4% prefill / 68.4% decode PLE hits; after a restart and a short quiz it fell to 57.9% / 42.7%. Do not compare single hit-rate samples.

## 5. Quality probes

| Probe | 4-bit PLE | BF16 PLE |
|---|---|---|
| OpenAI tool call + result follow-up | pass | pass |
| IAM least-privilege JSON | pass (4/4 in the final 1.8.1 run) | pass |
| SCP JSON | pass | pass |
| 10-question AWS/Terraform/Git/Python quiz | 10/10 effectively | 10/10 effectively |

The quiz answers were identical in substance; the single “FAIL” in both runs was a strict grading regex that rejected the correct `ss -tlnp` answer. Earlier, one 4-bit IAM smoke returned an empty answer (thinking budget), then passed on retest; that is not evidence of a PLE quality difference.

**Conclusion on quality:** BF16 PLE is numerically more faithful by construction, but these probes cannot show a quality gain. A meaningful decision needs a larger knowledge/recall benchmark (rare entities, long-tail facts, multi-turn recall), not a 10-question smoke test.

## 6. Decision

- Daily Plan A keeps **4-bit PLE**: smaller model, more expert slots, no measured quality loss, no speed loss.
- Splash stays at **1.8.2**; this experiment was run on 1.8.1, which supports BF16 PLE if the experiment is repeated.
- The 60.69 GiB BF16 copy and its caches were deleted after the test; only Plan A artifacts remain.

## 7. If you repeat it

1. Convert every PLE shard; keep packed 4-bit weights untouched for a separate control.
2. Update the safetensors index: remove `.scales`/`.biases` for PLE shards and keep `.weight` entries.
3. Remove the per-shard `quantization` entries for PLE from `config.json`; keep the rest of the model config.
4. Serve on a second port and load the copy with Splash 1.8.1; 1.8.0 will reject it.
5. Run a real knowledge/recall set before changing the daily model. A 10-question smoke test cannot distinguish 4-bit from BF16 PLE.
