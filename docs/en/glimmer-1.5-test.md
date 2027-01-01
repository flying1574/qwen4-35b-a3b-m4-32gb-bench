# Muse Glimmer 1.5 30B on M4 Air 32GB (Splash-fast 1.1.4)

> 中文：[Glimmer 1.5 实测](../zh-CN/glimmer-1.5-test.md)

Tested on 2027-01-01 on the M4 MacBook Air 32GB with **Splash-fast 1.1.4**. `Muse-Glimmer-1.5-30B` is a **30B dense** model, not Qwen4's MoE; it is much slower than Plan A, but tool calling and vision both work.

> **Later decision (2027-01-02):** the Muse Glimmer direction was stopped; evaluation of PR #1609 (`--ane-layers`) was cancelled with no prepared layers generated and no measurements. This page keeps the historical 1.1.4 measurements only; Muse Glimmer is not a Plan A/B candidate.

## 1. Configuration

- Engine: Splash-fast `1.1.4` (upstream Splash 1.9.3, ANE GDN prefill off by default)
- Main model: `unsloth/Muse-Glimmer-1.5-30B-GGUF` → `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (~15.7 GB, SHA-256 `638b1439d64b9c1e1eebc0d04d492f6dc7d23ee42342f1182dc9b97c1c0d5f80`)
- Vision tower: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.06 GB, SHA-256 `a1e36d07f41636476e8330be0e78b2c49e69c5e870ed48ef67b62b31c980dc35`)
- Draft: `meta-models/Muse-Glimmer-1.5-30B-assistant` (BF16 `model.safetensors`, 5.54 GB, SHA-256 `472893c30f8df89d50cd91d641357e98966ba8ba5da94a2a8ed0655ca1ca5152`)
- Do **not** use `dflash-*.gguf` from the Unsloth repo with Splash: Splash 1.9.3's Glimmer draft expects `meta-models/...-assistant` (BF16/INT4 directory)
- Flags: `--max-memory 26G` (clamped to 24 GiB), `--max-context 128K`, `--kv-format int8`, `--max-concurrent-requests 1`, `--mmproj .../mmproj-Q8_0.gguf`, `--draft-model .../assistant`, `--default-reasoning-effort high`
- Local model directory: `models/muse-glimmer-1.5-30b/`

Runtime status: weights loaded in ~6.96 s; ANE FFN split engaged automatically (`ane_ffn.state=split`, share 0.974, calibration 134.6 s, 72.8 ms per 1024 rows vs 269.5 ms GPU alone); first full start ~3 min. `/status`: charged ~20.7 GB, headroom ~3.2 GB, `system_pressure=normal`, swap 193.69 MB, `vision=true`.

## 2. Speed (512 output, 1 round, default high reasoning)

Raw data: `results/glimmer-1.5-fast114-2-8-32k-1r.tsv`.

| Input | Actual prompt | Cold TTFT | Cold Prefill | Cold Decode | Cold accept | Hot TTFT | Hot Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2K | 1,763 | 8.92 s | 198 tok/s | 15.4 tok/s | 0.405 | 0.59 s | 15.2 tok/s |
| 8K | 6,341 | 45.75 s | 139 tok/s | 12.2 tok/s | 0.403 | 0.64 s | 11.9 tok/s |
| 32K | 24,821 | 213.67 s | 116 tok/s | 10.9 tok/s | 0.389 | 1.24 s | 11.2 tok/s |

For comparison, Plan A (Qwen4-35B-A3B UD-Q4_K_XL, 1.1.4, 8K/32K single round): 8K cold TTFT 19.95 s / Prefill 417 tok/s / Decode 49.5 tok/s; 32K cold 86.80 s / 380 tok/s / 36.1 tok/s. Glimmer's Prefill is ~1/3 and Decode ~1/4 because the 30B dense model reads its full weights every token, while Qwen4 activates ~3B parameters per token. Hot-cache recovery is fast (0.59–1.24 s).

## 3. Functional checks

- **Chinese basic Q&A (`reasoning_effort=low`)**: 176 prompt / 508 completion, 13.23 tok/s, 41.3 s; correct IAM least-privilege explanation and a valid minimal S3 policy.
- **High reasoning budget caveat**: with `reasoning_effort=high` and `max_tokens=512`, 509 tokens went to reasoning and final `content` was empty; raise `max_tokens` or use `low/medium`. Model default is `xhigh`.
- **Coding (low)**: 186 prompt / 238 completion, 17.85 tok/s, 16.57 s; generated recursive `strip_strings` passed local assertion tests.
- **Tool call (low)**: 678 prompt / 75 completion, 20.71 tok/s, 8.63 s; correctly returned `get_weather({"city":"上海"})` with `finish_reason=tool_calls`.
- **Vision**: generated PNG containing `HELLO MUSE 42`; model recognized exactly `HELLO MUSE 42`; 284 prompt / 51 completion, 20.97 tok/s, 8.19 s. `mmproj-Q8_0` + Pixtral/Glimmer vision path works.

## 4. Verdict

- Glimmer is useful as a **quality / tool-call / vision comparison model**, not as a replacement for Plan A on the M4 Air.
- For quick Q&A use `reasoning_effort=low/medium` with enough `max_tokens`; use `high/xhigh` only for hard tasks.
- Model stays on the external drive under `models/muse-glimmer-1.5-30b/`; Plan A/B defaults are unchanged.
