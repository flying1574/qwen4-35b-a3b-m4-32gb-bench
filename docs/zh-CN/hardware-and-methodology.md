# 硬件、预算与测评方法

> English: [Hardware & methodology](../en/hardware-and-methodology.md)

## 1. 机器

| 项 | 值 |
|---|---|
| 型号 | MacBook Air（M4，13 英寸），机型标识 Mac16,12 |
| CPU | Apple M4，10 核：4 性能核 + 6 能效核 |
| GPU | 10 核 Apple M4 GPU，Metal 4 |
| Neural Engine | 16 核 |
| 统一内存 | **32 GB** |
| 内存带宽 | 120 GB/s（Apple 标称理论值） |
| 散热 | 无风扇 |
| 系统 | macOS 27.2.1，arm64 |

刻意不记录：存储型号/容量/可用空间、序列号、硬件 UUID、机器名、地址地址、user名和 API key。

## 2. 推理内存预算

这台 32 GB 机器上 Splash 使用 `--max-memory 24G`，其余留给 macOS、浏览器和终端。历史 QAT 5.2-bit 基线在 128K 上下文时实际占用约 23.7 GiB：10,240 个路由专家槽常驻 9,090–9,142 个，12.2 GiB 的 PLE 表从本地存储流式读取，Splash 保留 216 MiB 的 PLE 行缓存；256K 会把部分 KV 缓存推到本地存储，余量约 1 GiB（`memory_pressure: warning`）。

2026-12-23 历史 Unsloth `UD-Q4_K_M` 测试：初始 128K 上下文常驻路由专家 9,292 / 10,240（90.7%）、PLE 10,986 MiB SSD streaming、`memory_governor.headroom` 约 877 MiB；128K 输入在 256K 上下文测试后余量约 168 MiB，`system_pressure=normal`，swap 约 418–426 MiB。

2026-12-29 当前 Unsloth Dynamic v3.5 `UD-Q4_K_XL` 测试：128K 上下文常驻路由专家 **8,807 / 10,240（86%）**，PLE 仍为 10,986 MiB SSD streaming，`memory_governor.headroom` 约 648–874 MiB，`system_pressure=normal`，swap 约 201.69 MiB；Prefill 专家读取命中率约 86.7%。

本机 Metal 实际可用工作集上限约 24 GiB；传 28G 会被压回 24 GiB。没有通过修改系统 wired limit 来突破。

## 3. 软件

| 组件 | 版本 |
|---|---|
| 引擎 | Splash-fast `1.1.5`（独立版本号，基于 1.1.4 / 上游 Splash 1.9.3 + PR #1633 Chained MoE；保留 PM1 Copy Drafting、默认关闭的 ANE GDN Prefill，并整合 Glimmer/Pixtral 支持；`1.1.4` 通过 `SPLASH_PROFILE=m4air114` 回退，`1.1.3` 通过 `SPLASH_PROFILE=m4air113` 回退，`1.1.2` 通过 `m4air112` 回退，旧版 `m4air111`/`m4air101`/`m4air100`/`m4air3`/`m4air2`/`m4air1`/`stock` 也可回退） |
| 当前方案 A 模型（2026-12-29） | Unsloth Dynamic v3.5 `UD-Q4_K_XL`，2 个 GGUF 分片共 36,616,810,784 bytes（约 36.62 GB）；旧 `UD-Q4_K_M` 已删除；历史 QAT 5.2-bit MLX（34.5 GiB）已删除 |
| 草稿 | RadixArk DFlash2，753 MiB |
| KV 缓存 | `nvfp4`（Qwen4 训练时使用的 4-bit KV） |
| 缓存状态 | `exact` |
| 命令行 | `hf`（huggingface_hub） |

## 4. 基准口径

除文档特别说明外，本仓库所有数字使用同一口径。

- **输出长度：** 512 completion tokens。工具调用样本只有约 43 个输出 token，Decode 分母太小，不用于对比。
- **采样：** `temperature=0`，流式并带 `stream_options.include_usage`。
- **Prompt：** 生成的 AWS 风格日志语料，按目标 2K/4K/8K/16K/32K/64K 输入 token 构造。冷请求带唯一会话 nonce，无法命中前缀；热请求紧接着重放完全相同的请求体。
- **轮次：** 有条件的尺寸跑 3 轮，表中取中位。2026-12-23 当前 Unsloth 测试 8K/32K/64K/128K 各 3 轮、512 输出；128K 输入在 256K 上下文测试。历史 QAT 1.8.x 的 128K/256K 是 320 输出 token 的单次样本。
- **指标：**
  - `TTFT`：首 content/reasoning token 的时间，从发送请求算起。
  - `prefill_tps` = prompt_tokens / TTFT。
  - `decode_tps` = (completion_tokens − 1) / (总耗时 − TTFT)。
  - `accept_rate` = accepted draft tokens / drafted tokens，取 Splash `/status` 前后差值。
  - 每个请求前采样 `pressure` / `swap`。
- **热降频：** Air 会在 `nominal` 与 `fair` 之间切换，持续跑掉 10–20%。A/B 通过重启服务交叉进行，但仍有 ±20–40% 噪声。
- **版本对比：** 单请求 tok/s 波动大，2026-12-23 起 ABBA 额外记录每遍 `/status` 差值（Decode 周期数、`model_timing.decode.total_gpu_ms`、输出 token），用每周期 GPU 时间判断 kernel 改动。
- **输出一致性：** 默认 `--verify-rows auto` 在专家流式读取时按实测耗时选验证行数，同一版本两次 greedy 输出也可能不同。比较两版输出必须用 `--verify-rows all`、单请求、冷缓存。

## 5. 复现

```bash
export SPLASH_API_KEY='change-me'
BASE=http://127.0.0.1:18800 MODEL=qwen4 \
SIZES="8 16 32" ROUNDS=3 TSV=results/my-run.tsv \
  ./scripts/bench-daily.sh
```

`bench-daily.sh` 依赖 macOS（`memory_pressure`、`sysctl vm.swapusage`）和 `jq`。每行都会写入 TSV，包含冷/热、token 数、草稿接受率和内存压力。

## 6. 数字怎么读

- Decode tok/s 是首字之后的稳定生成速度，不等于“多久能给出答案”。
- 设置 128K 上下文不等于实测输入填满了 128K；每张表都写实际 `prompt_tokens`。
- 前缀缓存能把热 TTFT 降到 0.1–0.3 s，但不会让冷 prefill 变快；256K 冷启动仍约 16 分钟。
- 方案对比使用相同的 512 输出和服务预算；量化、MTP/DFlash2 和引擎 kernel 差异在各方案文档里单独说明。
