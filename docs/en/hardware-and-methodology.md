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

Splash is started with `--max-memory 24G` on this 32 GB machine. The remaining memory serves macOS, the browser and the terminal. With 128K context the resident set is about 23.7 GiB: 9,090–9,142 of 10,240 routed-expert slots stay in memory, the 12.2 GiB PLE table streams from local storage, and Splash keeps a 216 MiB PLE row cache. 256K forces part of the KV cache to local storage and leaves roughly 1 GiB of headroom (`memory_pressure: warning`).

Metal’s practical working-set ceiling on this machine is about 24 GiB; passing 28G is clamped to 24 GiB. Raising the system wired limit was not used.

## 3. Software

| Component | Version |
|---|---|
| Engine | Splash-fast `1.0.0` (independent release; same engine code as legacy `1.8.2-m4air.4`: Splash 1.8.2 + PR #1333 QSA slice: 64-row block-indexer scoring, 12-bit two-pass top-k, PLE scratch reuse; legacy `m4air3`/`m4air2`/`m4air1`/`stock` via `SPLASH_PROFILE`) |
| Plan A model | QAT 5.2-bit MLX, 34.5 GiB of weights |
| Draft | RadixArk DFlash2, 753 MiB |
| KV cache | `nvfp4` (the 4-bit KV Qwen4 was trained with) |
| Cached states | `exact` |
| CLI | `hf` (huggingface_hub) |

## 4. Benchmark protocol

All numbers in this repository use the same protocol unless a document says otherwise.

- **Output length:** 512 completion tokens. Tool-call samples with ~43 tokens are not used for decode comparisons; the decode denominator is too small.
- **Sampling:** `temperature=0`, streaming with `stream_options.include_usage`.
- **Prompt:** a generated AWS-style log corpus, sized to approximately 2K/4K/8K/16K/32K/64K input tokens. Each cold request prepends a unique session nonce so it cannot match a prefix; the hot request reuses the exact same body immediately after.
- **Rounds:** three rounds per size where available; tables report the median. 128K/256K rows are single samples with 320 output tokens and are labelled as such.
- **Metrics:**
  - `TTFT` = first content/reasoning token, measured from the request.
  - `prefill_tps` = prompt_tokens / TTFT.
  - `decode_tps` = (completion_tokens − 1) / (total − TTFT).
  - `accept_rate` = accepted draft tokens / drafted tokens, read from Splash `/status` deltas.
  - `pressure` / `swap` sampled before each request.
- **Thermal:** the Air moves between `nominal` and `fair`; sustained runs lose 10–20%. A/B runs are interleaved by restarting the server, but noise remains ±20–40%.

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
