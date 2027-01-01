# Hardware, budget and measurement method

> 中文版：[硬件与测评方法](../zh-CN/hardware-and-methodology.md)

## 1. Machine

| Item | Value |
|---|---|
| Model | MacBook Air (M4, 13-inch), identifier Mac16,12 |
| CPU | Apple M4, 10 cores: 4 performance + 6 efficiency |
| GPU | 10-core Apple M4 GPU, Metal 4 |
| Neural Engine | 16 cores |
| Unified memory | **32 GB** |
| Memory bandwidth | 120 GB/s (Apple spec, theoretical) |
| Cooling | Fanless |
| OS | macOS 27.2.1, arm64 |

Not recorded on purpose: serial number, hardware UUID, hostname, network addresses, user names and API keys.

## 2. Inference budget

Splash is started with `--max-memory 24G` on this 32 GB machine. The remaining memory serves macOS, the browser and the terminal. The historical QAT 5.2-bit baseline used about 23.7 GiB with 128K context: 9,090–9,142 of 10,240 routed-expert slots resident, the 12.2 GiB PLE table streaming from local storage, and a 216 MiB PLE row cache; 256K forced part of the KV cache to local storage and left roughly 1 GiB headroom (`memory_pressure: warning`).

The 2026-12-23 historical Unsloth `UD-Q4_K_M` run initially had 9,292 / 10,240 resident routed experts (90.7%), a 10,986 MiB PLE stream, and about 877 MiB `memory_governor.headroom` at 128K context; after the 128K-input test at 256K context, headroom was about 168 MiB, `system_pressure=normal`, and swap about 418–426 MiB.

The 2026-12-29 current Unsloth Dynamic v3.5 `UD-Q4_K_XL` run had **8,807 / 10,240 resident routed experts (86%)** at 128K context, the same 10,986 MiB PLE stream, about 648–874 MiB `memory_governor.headroom`, `system_pressure=normal`, swap about 201.69 MiB, and a prefill expert-read hit rate of about 86.7%.

Metal’s practical working-set ceiling on this machine is about 24 GiB; passing 28G is clamped to 24 GiB. Raising the system wired limit was not used.

## 3. Software

| Component | Version |
|---|---|
| Engine | Splash-fast `1.1.5` (independent version based on 1.1.4 / upstream Splash 1.9.3 + PR #1633 chained MoE; keeps PM1 copy drafting and default-off ANE GDN prefill, adds Glimmer/Pixtral support; `1.1.4` fallback via `SPLASH_PROFILE=m4air114`, `1.1.3` via `SPLASH_PROFILE=m4air113`, `1.1.2` via `m4air112`, plus legacy `m4air111`/`m4air101`/`m4air100`/`m4air3`/`m4air2`/`m4air1`/`stock`) |
| Current Plan A model (2026-12-29) | Unsloth Dynamic v3.5 `UD-Q4_K_XL`, two GGUF shards totaling 36,616,810,784 bytes (~36.62 GB); old `UD-Q4_K_M` removed; historical QAT 5.2-bit MLX (34.5 GiB) removed |
| Draft | RadixArk DFlash2, 753 MiB |
| KV cache | `nvfp4` (the 4-bit KV Qwen4 was trained with) |
| Cached states | `exact` |
| CLI | `hf` (huggingface_hub) |

## 4. Benchmark protocol

All numbers in this repository use the same protocol unless a document says otherwise.

- **Output length:** 512 completion tokens. Tool-call samples with ~43 tokens are not used for decode comparisons; the decode denominator is too small.
- **Sampling:** `temperature=0`, streaming with `stream_options.include_usage`.
- **Prompt:** a generated AWS-style log corpus, sized to approximately 2K/4K/8K/16K/32K/64K input tokens. Each cold request prepends a unique session nonce so it cannot match a prefix; the hot request reuses the exact same body immediately after.
- **Rounds:** three rounds per size where available; tables report the median. The 2026-12-23 current Unsloth run used three rounds at 8K/32K/64K/128K with 512 output; 128K input ran at 256K context. Historical QAT 1.8.x 128K/256K rows are single samples with 320 output tokens.
- **Metrics:**
  - `TTFT` = first content/reasoning token, measured from the request.
  - `prefill_tps` = prompt_tokens / TTFT.
  - `decode_tps` = (completion_tokens − 1) / (total − TTFT).
  - `accept_rate` = accepted draft tokens / drafted tokens, read from Splash `/status` deltas.
  - `pressure` / `swap` sampled before each request.
- **Thermal:** the Air moves between `nominal` and `fair`; sustained runs lose 10–20%. A/B runs are interleaved by restarting the server, but noise remains ±20–40%.
- **Version comparisons:** per-request tok/s is noisy; since 2026-12-23 ABBA runs also record per-pass `/status` deltas (decode cycles, `model_timing.decode.total_gpu_ms`, output tokens) and judge kernel changes by GPU time per cycle.
- **Output identity:** the default `--verify-rows auto` picks rows per cycle from measured cost when experts stream, so two greedy runs of the same build can differ. Comparing two builds' outputs requires `--verify-rows all`, one request at a time, cold cache.

## 5. Reproduce

```bash
export SPLASH_API_KEY='change-me'
BASE=http://127.0.0.1:18800 MODEL=qwen4 \
SIZES="8 16 32" ROUNDS=3 TSV=results/my-run.tsv \
  ./scripts/bench-daily.sh
```

`bench-daily.sh` needs macOS (`memory_pressure`, `sysctl vm.swapusage`) and `jq`. Every row is appended to the TSV, including the cold/hot pair, token counts, draft acceptance and pressure.

## 6. What these numbers mean

- Decode tok/s measures steady-state generation after TTFT; it is not “time to answer”.
- A 128K context window setting does not mean the measured prompt filled it. Every table states the actual `prompt_tokens`.
- Prefix cache makes hot TTFT 0.1–0.3 s; it does not make cold prefill faster. Cold 256K is still ~16 minutes.
- Plan comparisons use the same 512-token output and the same server budget; differences in quantization, MTP/DFlash2 and engine kernels are described per plan.
