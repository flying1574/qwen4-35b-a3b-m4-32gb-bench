# Splash-fast: the M4 Air engine fork for Plan A

> 中文版：[Splash-fast：方案 A 的 M4 Air 引擎分支](../zh-CN/splash-fast-m4-air.md)

## 1. What it is

**Splash-fast** is an unofficial fork of [incoai/splash](https://github.com/incoai/splash):

- Repository: <https://github.com/flying1574/splash-fast>
- Long-lived branch: `m4-air-qwen4`
- Current release: `1.8.2-m4air.1` (prerelease, not an upstream official build)
- Release page: <https://github.com/flying1574/splash-fast/releases/tag/1.8.2-m4air.1>
- Archive: `splash-1.8.2-m4air.1-arm64-macos26.tar.gz`
- SHA-256: `608d7e622fbb1b0c5374b77f1aa2eb5d05685e108f5ec8be5574d902cd93e1ff`

It contains:

1. Upstream **Splash 1.8.2**;
2. Open upstream PR [#1233](https://github.com/incoai/splash/pull/1233) (per-part block lists for Qwen4 QSA sparse prefill, commit `aabfb326`);
3. Fork-local M4 Air profiling and A/B switches and measurements. They default off and do not change daily inference behavior.

The archive is an arm64 macOS 26 runtime bundle (embedded Python, launcher, engine and Metal libraries), **not model weights**, and not a Homebrew bottle.

## 2. Why Plan A uses it

| Reason | Evidence |
|---|---|
| Directly targets the bottleneck | With QAT 5.2-bit + NVFP4 KV + RadixArk DFlash2, PR #1233 cuts 32K/64K cold prefill TTFT by about 5–6% on this M4 Air |
| No model, KV or draft change | Only the Splash engine changes; QAT 5.2-bit, DFlash2, 128K, 24G and NVFP4 flags stay the same |
| Easy rollback | Official Homebrew 1.8.2 stays installed; `SPLASH_PROFILE=stock` switches back immediately |
| Upstream PR still open | The fork pins a validated patch so daily use does not depend on an unreleased upstream merge |
| Not a permanent replacement | When upstream merges PR #1233 or ships 1.8.3, compare both builds; switch back to official if it matches or beats the fork |

## 3. M4 Air result: PR #1233 A/B

Baseline was official Splash 1.8.2; candidate was the PR #1233 core in `1.8.2-m4air.1`. Both used Plan A settings (QAT 5.2-bit, 128K, 24G, NVFP4, RadixArk DFlash2, 512 output), ABBA order, two cold/hot rounds per arm:

| Input | Official 1.8.2 cold TTFT (two rounds) | PR #1233 cold TTFT (two rounds) | Cold prefill: baseline → candidate | Cold TTFT change |
|---|---:|---:|---:|---:|
| 32K | 96.94 s (88.26 / 105.63) | 91.94 s (89.69 / 94.20) | 343 → 359 tok/s (+4.7%) | **−5.2%** |
| 64K | 203.46 s (189.47 / 217.45) | 191.52 s (187.76 / 195.28) | 325.5 → 344.5 tok/s (+5.8%) | **−5.9%** |

- Hot TTFT stayed at about 0.18–0.37 s on both arms.
- Hot decode means: 32K 46.65 → 51.65 tok/s, 64K 41.85 → 42.55 tok/s. Acceptance ranged 0.341–0.679 in this run; decode differences are driven by that noise, not attributed to the PR.
- Both arms had the same `loaded_model_layout_sha256`; memory pressure was normal, swap stayed at 276.31 MB, thermal state moved `nominal → fair`.
- **Limits:** only two rounds per arm on a fanless Air with significant cold-prefill drift. The PR changes a small amount of BF16 rounding; upstream scalar reference/oracle checks pass, but this run did not include a full Coding/IAM/tool-call regression. Treat it as initial evidence for the 5–6% trend, not a permanent quality certification.

Raw data: `results/plan-a-pr1233-ab.tsv`

## 4. Prefix-cache practice

Splash already has `--persistent-cache` and `--cached-states exact`; no code change is needed. With a ~35.8K prompt, a fixed prefix and different suffixes, using an isolated cache:

| Case | Prompt | Cached | TTFT |
|---|---:|---:|---:|
| Cold unique request | 35,804 | 0 | 119.73 s |
| Same prefix + new suffix B | 35,800 | 32,768 | 10.89 s |
| Same prefix + new suffix C | 35,797 | 35,744 | 0.67 s |
| Change first character, same suffix | 35,800 | 0 | 119.79 s |
| Exact repeat of first request | 35,804 | 35,776 | 0.29 s |

Takeaways:

- The prefix must match from the first token; changing the beginning makes cache hits drop to zero.
- The first reuse may hit only a checkpoint near 32K; after the next request warms the state, it hits 35.7K and TTFT falls below one second.
- For daily agents, keep the System Prompt, tool definitions, project rules and history first; put the current task, timestamps and session IDs last.

Raw data: `results/plan-a-prefix-cache-practice.tsv`

## 5. Negative result: `--activations auto`

Upstream [issue #1249](https://github.com/incoai/splash/issues/1249) reports a 15–24% cold-prefill gain from `--activations auto` on M5 Pro. On this M4 Air (GPU family 9, 10 cores) it has no effect; the startup log states:

```text
activations auto, bf16 throughout for this model on this GPU
```

ABBA tests (8K/32K, two cold/hot rounds each) showed no systematic difference from `--activations bf16`; variation was within fanless run noise. The INT8 prefill path of `auto` targets M5-and-later (Apple10/11) matrix units, so M4 falls back to BF16. **The daily launcher does not set this flag and stays on BF16.**

Raw data: `results/plan-a-activations-auto.tsv`

## 6. Daily use and fallback

In the local `localai` directory:

```bash
# Default candidate: 1.8.2-m4air.1 (PR #1233 + M4 fork build)
./start-A.sh

# Fallback to official Homebrew 1.8.2 (install with brew first if needed)
SPLASH_PROFILE=stock ./start-A.sh

# Inspect resolved config
./start-A.sh --print-config
```

The public repository's `scripts/start-plan-a.sh` supports the same profiles. Download and extract the release into `engines/splash-1.8.2-m4air.1/` first:

```bash
DL=splash-1.8.2-m4air.1-arm64-macos26.tar.gz
mkdir -p engines/splash-1.8.2-m4air.1
curl -fL -o "/tmp/$DL" "https://github.com/flying1574/splash-fast/releases/download/1.8.2-m4air.1/$DL"
curl -fL -o "/tmp/$DL.sha256" "https://github.com/flying1574/splash-fast/releases/download/1.8.2-m4air.1/$DL.sha256"
(cd /tmp && shasum -a 256 -c "$DL.sha256")
tar -xzf "/tmp/$DL" -C engines/splash-1.8.2-m4air.1 --strip-components=1
```

## 7. Promotion / retirement criteria

Keep the fork only while:

- 32K/64K cold TTFT stays at least ~3–5% faster than official;
- decode, acceptance, memory pressure and stability do not regress;
- tool calls, IAM JSON, Go fixes and real coding tasks pass regression;
- no new crash or long-context reliability issue appears.

After upstream merges PR #1233 or releases 1.8.3, compare with `SPLASH_PROFILE=stock`; if official matches or beats the fork, switch back and delete `engines/splash-1.8.2-m4air.1/` rather than stacking more local patches.
