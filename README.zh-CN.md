# Qwen4-35B-A3B：MacBook Air M4 32GB 本地部署与实测

一台无风扇 **MacBook Air（M4，13 英寸，32 GB 统一内存，10 核 CPU/GPU）** 跑 35B-A3B MoE。这个仓库记录本机**真实跑过的配置、完整启动参数和 512-token 冷/热基准**，以及另外几条实测路线的结果。**不包含任何模型权重或缓存文件**，模型只给原始链接；已删除的会明确说明。

> English: [README.md](README.md)
>
> **当前状态（2027-01-01）：** 方案 A 主模型为 **Unsloth Dynamic v3.5 `UD-Q4_K_XL`**，日常引擎升级为 **Splash-fast 1.1.5**（1.1.4 / 上游 Splash 1.9.3 + PM1 Copy Drafting + 上游 PR #1633 Chained MoE；ANE GDN Prefill 默认关闭）。1.1.5 ABBA 冷 Decode 8K/32K/64K **42.20→50.50 / 43.40→47.10 / 47.50→50.30 tok/s（+19.7% / +8.5% / +5.9%）**；1.1.4 单轮 8K/32K 冷 TTFT **19.95 / 86.80 s**、冷 Decode **49.5 / 36.1 tok/s** 保留为上一版基线；`ANE=p3` 8K 冷 Decode **48.2 tok/s**。128K 上下文常驻路由专家 **8,807 / 10,240（86%）**；旧 Q4_K_M 与 1.1.2/1.1.3/1.1.4 结果保留作历史。

**结论：方案 A 胜出。** Splash 1.8.x + QAT 5.2-bit MLX + RadixArk DFlash2 + nvfp4 KV。1.8.0/1.8.1/1.8.2 多轮结果：**8K 冷 Decode 39.8–51.1 tok/s，16K 37.3–47.4 tok/s**（512 输出）。最新 Splash 1.8.2 三轮复测（256K 手动模式，从 16K 起处于 thermal `fair`）：8K 冷 **22.3 s TTFT / 49.6 tok/s**、16K **53.4 s / 45.7 tok/s**、32K **121.7 s / 34.7 tok/s**、64K **259.9 s / 36.7 tok/s**。本机实测过的其他路线都更慢。

**日常引擎是 Splash-fast 1.1.5（2027-01-01）。** [`1.1.5`](https://github.com/flying1574/splash-fast/releases/tag/1.1.5) = `1.1.4` + 上游 PR [#1633](https://github.com/incoai/splash/pull/1633) Streamed MoE Chained Execution；不改变模型、草稿、KV 或缓存格式。冷 Decode 均值 8K/32K/64K：42.20→50.50、43.40→47.10、47.50→50.30 tok/s；冷 TTFT 略慢（热漂移内，需复测），`--verify-rows all` 输出逐字一致。

**方案 A 与方案 B 本地启动脚本当前都默认 Splash-fast 1.1.5（2027-01-02）。** 方案 B 的 1.1.5 只做了启动/短请求烟测，最近完整 8K/32K 基准仍是 1.1.2；模型、草稿、KV 和 24G 预算未变。1.1.5 上继续测试的上游 PR #1617 / #1693 / #1627 / #1684 均无稳定收益，未转正；PR #1609 与 Muse Glimmer 方向已取消（未生成 prepared layers、无测试数据）。详见 [Splash-fast 第 3.17 节](docs/zh-CN/splash-fast-m4-air.md)。

**上一版日常引擎是 Splash-fast 1.1.4（2027-01-01）。** [`1.1.4`](https://github.com/flying1574/splash-fast/releases/tag/1.1.4) = `1.1.3`（上游 Splash 1.9.2 + PM1）合入 **上游 Splash 1.9.3**，保留 Sparrow PM1 Copy Drafting、默认关闭的 ANE GDN Prefill，并整合 Muse Glimmer / Pixtral 支持；首次启动会重建一次加密持久缓存。本机 1.1.4 单轮（Unsloth `UD-Q4_K_XL`，128K/24G/nvfp4）：8K/32K 冷 TTFT **19.95/86.80 s**、冷 Decode **49.5/36.1 tok/s**、冷接受率 0.584/0.386；`ANE=p3` 8K 冷 TTFT **16.90 s**、冷 Decode **48.2 tok/s**。`1.1.3` 用 `SPLASH_PROFILE=m4air113` 回退。

**上一版日常引擎是 Splash-fast 1.1.3（2026-12-27）。** [`1.1.3`](https://github.com/flying1574/splash-fast/releases/tag/1.1.3) = `1.1.2`（上游 Splash 1.9.2）+ 从 [Sparrow](https://github.com/YanTianlong-01/sparrow) 移植的 **PM1 Copy Drafting**（`SPLASH_COPY_TRACK=0/1/2`，默认 2；引用与技术要点见 splash-fast README）。纯重命名编码任务（2980 字符，6 遍独立启动/缓存）：Decode **91.37 → 107.80 tok/s（+18.0%，中位数 +14.7%）**，接受率 **77.3% → 85.7%**，最终输出 **6/6 完全一致**；较早 4 遍同类任务 +20.7%、4/4 一致。通用 8K 单轮对照：56.6→56.9 冷 / 60.5→61.5 热 tok/s，无回归（冷 TTFT 19.15→20.16 s 是单轮热漂移，Prefill 代码未改）。回退：`m4air112`→1.1.2、`m4air111`→1.1.1、`m4air101`→1.0.1。详见 [Splash-fast 第 3.12 节](docs/zh-CN/splash-fast-m4-air.md)；原始 TSV 为 `results/plan-a-fast113-*`。

**上一版日常引擎：Splash-fast 1.1.2（2026-12-27）。** [`1.1.2`](https://github.com/flying1574/splash-fast/releases/tag/1.1.2) 在 `1.1.1` 的引擎（上游 Splash 1.9.1 + 默认关闭的 ANE GDN Prefill）之上合并上游 Splash **1.9.2**。本机 Unsloth `UD-Q4_K_M` 三轮复测：8K/32K/64K/128K 冷 TTFT 中位数 **18.15 / 76.48 / 159.70 / 358.37 s**，冷 Decode **55.2 / 48.7 / 49.8 / 44.7 tok/s**；与 1.1.1、官方 1.9.2 的同热态 ABBA 见 [Splash-fast 第 3.11 节](docs/zh-CN/splash-fast-m4-air.md)。`ANE=p3` 在该版本上已验证有效（8K 冷 TTFT 17.68 → 14.51 s，`ane_gdn` 流水线生效、0 次重算），默认仍关闭；`SPLASH_PROFILE=m4air111` 回退 1.1.1，`m4air101` 回退 1.0.1。注意上游 1.9.2 会先清空一次持久缓存，首次长会话需要重建；`--activations auto` 在本机仍走 BF16 Prefill。

以下是 1.1.1 与 1.0.1 的记录：

**日常引擎曾是独立维护的 Splash-fast 1.0.1。** 方案 A 默认使用 [`flying1574/splash-fast`](https://github.com/flying1574/splash-fast) 发布版 `1.0.1`，它是独立版本号，对应上游 Splash 1.9.1（`4250b866`）+ 默认关闭的 M4 测量钩子（PR #1308 已移除）。相对 `1.0.0`，上游 1.9.1 的 Prefill/prefix 改动让方案 A 的 8K/32K/64K/128K 冷 TTFT 中位数约降 **12.9% / 10.2% / 8.9% / 7.2%**；但相对官方 1.9.1 在 128K 三轮同热态 ABBA 下基本等价（冷 TTFT 400.38 vs 410.69 s、冷 Decode 35.3 vs 36.3 tok/s、冷接受率 0.369 vs 0.363），没有独立增益。代价：持久缓存格式 v3 需重建、输出不与 1.8.2 逐位一致、常驻路由专家 9,300 vs 9,368 / 10,240；本轮只测速度，未重跑 4 项功能烟测与输出质量回归。`SPLASH_PROFILE=m4air100` 回退 `1.0.0`，`m4air3/.2/.1` 和官方 Homebrew 1.8.2（`stock`）继续保留。详情：[Splash-fast 说明](docs/zh-CN/splash-fast-m4-air.md)。版本映射：[VERSIONS.zh-CN.md](https://github.com/flying1574/splash-fast/blob/main/VERSIONS.zh-CN.md)。

**方案 B（无审查 GGUF）** 也已建立并测量：AtomicChat Uncensored v6 AD-IQ4_XS + Inco DFlash2。2026-12-22 在 256K、24G、nvfp4 下对照官方 Splash 1.9.1 与 splash-fast 1.0.0（8K/32K/64K/128K，ABBA 各 2 轮，512 输出）：官方 1.9.1 冷 TTFT 中位数为 **19.45 / 92.80 / 190.66 / 401.73 s**，冷 Decode 为 **50.6 / 47.3 / 39.9 / 36.4 tok/s**；相对 1.0.0，8K 冷 TTFT 低约 11.8%、128K 低 3.7%，32K/64K 在无风扇热漂移内。重启后的 128K 近失追问两边都仍做完整 Prefill。它是无审查 GGUF 备选，权重质量和安全属性与方案 A 的 QAT 5.2-bit 不同，**不改变方案 A 默认**。2026-12-23 在 Splash-fast 1.0.1 上对照 Inco 与 RadixArk 草稿（ABBA 4 遍，8K/32K/64K）：每 token GPU 时间 18.17 vs 17.91 ms，在热漂移范围内，判定等价，默认保持 Inco。2026-12-27 起 `start-B.sh` 默认引擎切到 Splash-fast 1.1.3，与方案 A 一致，ANE 固定关闭；`SPLASH_PROFILE=m4air112` 回退 1.1.2，`m4air111` 回退 1.1.1，`m4air101` 回退 1.0.1。1.1.2 上 8K/32K 单轮冷 TTFT **18.38 / 78.50 s**，冷 Decode **69.9 / 62.0 tok/s**。详情：[方案 B（其他方案第 17 节）](docs/zh-CN/alternatives.md)。

**方案 A 1.1.2 基线（2026-12-27）：Unsloth UD-Q4_K_M + Splash-fast 1.1.2（日常引擎现已升级为 1.1.5）。** 主模型为 `unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-Q4_K_M` 两个 GGUF 分片，草稿 RadixArk DFlash2，KV nvfp4，24G 预算，ANE 默认关闭；引擎为 Splash-fast `1.1.2-rc.1`（与正式 `1.1.2` 引擎代码相同，对应上游 Splash 1.9.2）。8K/32K/64K 使用默认 128K 上下文，128K 输入使用 256K 上下文；每档 3 轮冷/热、512 输出、`temperature=0`：

| 输入 | 实际 prompt tokens | 冷 TTFT | 冷 Prefill | 冷 Decode | 冷接受率 | 热 TTFT | 热 Decode | 热接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 18.15 s | 459 tok/s | 55.2 tok/s | 0.574 | 0.11 s | 57.4 tok/s | 0.598 |
| 32K | 32,994 | 76.48 s | 431 tok/s | 48.7 tok/s | 0.473 | 0.23 s | 49.5 tok/s | 0.462 |
| 64K | 65,912 | 159.70 s | 409 tok/s | 49.8 tok/s | 0.577 | 0.20 s | 55.4 tok/s | 0.573 |
| 128K | 131,651 | 358.37 s | 375 tok/s | 44.7 tok/s | 0.533 | 0.28 s | 44.8 tok/s | 0.547 |

热状态：8K/32K 全程 `nominal`，64K 中段 `nominal → fair`，128K 从开始即 `fair`；历史 1.0.1 数据从 8K 起是 `fair`，因此与 1.0.1 的对比含热状态差异。与 `1.1.1` 的同热态 ABBA（8K/32K，每遍清缓存）：冷 TTFT 对称均值 20.93 vs 21.66 s（8K）、91.95 vs 90.45 s（32K），Prefill 400 vs 385 / 359 vs 365 tok/s，无稳定差异——**上游 1.9.2 在本机 BF16 Prefill 下没有可测的单请求提速**；升级价值是上游修复/功能与保留 ANE，详见 [Splash-fast 第 3.11 节](docs/zh-CN/splash-fast-m4-air.md)。内存：128K 上下文常驻路由专家 9,460 / 10,240（92%），256K 上下文 9,407 / 10,240（91%），PLE 10,986 MiB 走 SSD，`system_pressure` normal，swap 约 215 MiB。ANE 快速验证：8K 冷 TTFT 17.68 → 16.42（P1）→ 14.51 s（P3），P3 命令全部走流水线、0 次重算；默认仍关闭。质量回归本轮未跑。原始数据：`results/plan-a-fast112-unsloth-ud-q4-km-8-32-64k-3r.tsv`、`results/plan-a-fast112-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`、`results/plan-a-fast112-ane-8k-1r.tsv`、`results/plan-a-fast112-vs-111-abba.tsv`。详见 [方案 A](docs/zh-CN/plan-a-qat-splash.md)。

**当前方案 A（2026-12-23）：Unsloth UD-Q4_K_M + Splash-fast 1.0.1。** 主模型已从 QAT 5.2-bit MLX（模型已删除）切换为 `unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-Q4_K_M` 两个 GGUF 分片；引擎仍为 Splash-fast 1.0.1，草稿 RadixArk DFlash2，KV nvfp4，24G 预算。8K/32K/64K 使用默认 128K 上下文，128K 输入使用 256K 上下文（同一 1.0.1 引擎）；每档 3 轮冷/热、512 输出、`temperature=0`：

| 输入 | 实际 prompt tokens | 冷 TTFT | 冷 Prefill | 冷 Decode | 冷接受率 | 热 TTFT | 热 Decode | 热接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 21.23 s | 390 tok/s | 55.8 tok/s | 0.556 | 0.10 s | 54.2 tok/s | 0.596 |
| 32K | 32,994 | 107.11 s | 320 tok/s | 41.6 tok/s | 0.437 | 0.28 s | 41.9 tok/s | 0.520 |
| 64K | 65,912 | 194.47 s | 341 tok/s | 49.6 tok/s | 0.568 | 0.20 s | 47.4 tok/s | 0.539 |
| 128K | 131,651 | 394.89 s | 337 tok/s | 45.3 tok/s | 0.570 | 0.30 s | 35.1 tok/s | 0.400 |

首次以默认 128K 上下文跑 128K 输入被 `400 context_length_exceeded` 拒绝（131,651 > 131,071 tokens），随后改用 256K 上下文重跑三轮成功；失败请求不计入结果。初始 `thermal_state=nominal`，8K 第 2 轮末进入 `fair`；32K/64K/128K 全程 `fair`。初始 128K 上下文常驻专家 9,292 / 10,240、PLE 10,986 MiB、余量约 877 MiB；256K 测试后余量约 168 MiB，`system_pressure=normal`，swap 约 418–426 MiB。质量回归本轮未跑。原始数据：`results/plan-a-fast101-unsloth-ud-q4-km-8-32-64-128k-3r.tsv` 和 `results/plan-a-fast101-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`。下方 QAT 5.2-bit 结论与数据是历史基线，不能和当前 Unsloth 模型直接比较。

**2026-12-23 调优复核：** 在当前配置上又测了两项，均无收益：`--expert-file-cache on`（专家 Decode 命中率已是 99.87%）和上游 PR #1417（本机 GPU 逐位测试通过，但每周期 GPU 时间 70.77 vs 71.12 ms）。日常启动保持上面的参数，不加其他调优参数。另发现默认 `--verify-rows auto` 下同一版本两次 greedy 输出也可能不同，比对版本输出要用 `--verify-rows all`。详见 [Splash-fast 第 3.7 节](docs/zh-CN/splash-fast-m4-air.md)。

**2026-12-23 Prefill 拆分：** 在 1.0.1 上按矩阵形状拆了 8K/32K 冷 Prefill 的 GPU 时间。注意力输入投影（GDN + QSA）占实际时间约 26–27%，路由专家 GEMM 加专家加载约 52%。前者是交给 Neural Engine 的候选部分。详见 [Splash-fast 第 3.8 节](docs/zh-CN/splash-fast-m4-air.md)。在本机实测：ANE 算 GDN 输入投影比 GPU 快 2.3 倍，服务端内存约 130 MiB，ANE 满载时 GPU 慢 11–13%；移植按三个阶段做，第一阶段预计 8K 冷 TTFT −9%，见 [ANE Prefill 移植设计](docs/zh-CN/ane-prefill-design.md)。

**2026-12-23 ANE 第三阶段（P3）实测：** splash-fast 实验分支 `m4-air-ane-p3` 让同一层的多个 chunk 交错执行 GDN 投影，把 ANE 的计算时间藏在 GPU 工作后面（在 `SPLASH_ANE_GDN=1` 之外再设 `SPLASH_ANE_GDN_PIPELINE=1`）。同一二进制对比 P1：8K 冷 TTFT 中位数再快 9.8%，32K 和 124K 持平，贪心输出和 P1 逐位相同。仍是实验分支，方案 A 默认引擎不变。详见 [ANE Prefill 移植设计第 10 节](docs/zh-CN/ane-prefill-design.md)。

**2026-12-24 干净环境三方对照：** 关掉 Chrome 后，同一二进制在 ANE 关、P1、P3 三种模式下对称交替跑。冷 TTFT 相对 ANE 关：8K P1 −9.7%，P1+P3 **−12.2%**（19.95 → 17.51 s）；32K P1 −13.0%，P1+P3 **−20.1%**（94.48 → 75.52 s）。替代之前推算的 8K −19%。详见 [ANE Prefill 移植设计第 11 节](docs/zh-CN/ane-prefill-design.md)。

**2026-12-24 ANE P3 30 分钟 Agent 稳定性测试：** 外置盘 40 Gb/s，P3 跑满 30 分钟，232 个 Agent 任务全部通过，没有请求出错；只有 17% 的 ANE 命令走了流水线。详见 [ANE Prefill 移植设计第 12 节](docs/zh-CN/ane-prefill-design.md)。

**2026-12-24 ANE P3 读盘压力测试：** 外置盘 40 Gb/s，后台读盘把外置盘压满（约 3,000 MiB/s），每轮新增约 3.9K tokens，72% 的 ANE 命令走了流水线。P3 跑满 30 分钟 86/87 通过，ANE 关闭 75/75。没有出现方括号短答；P3 唯一的失败是一次工具调用格式错误，重放 6 次没有复现。P3 仍不进方案 A 默认配置。详见 [ANE Prefill 移植设计第 13 节](docs/zh-CN/ane-prefill-design.md)。

**2026-12-24 Decode 拆分（1.1.1，ANE 关闭）：** 按矩阵形状拆了 8K/32K/64K 每个验证周期的 GPU 时间。目标模型的稠密 Q8_0 投影约占 42–51%，有效带宽约 85 GB/s；路由专家 GEMM 在 8K/32K 占 29–34%，85–100 GB/s。最大的矩阵（输出头）约 104 GB/s，所有稠密投影都达到这个水平也只能省约 7% 的周期时间，所以不移植 inferrax 的 `quant_simt_q512`。详见 [Splash-fast 第 3.10 节](docs/zh-CN/splash-fast-m4-air.md)。

**2026-12-23 ANE 第一阶段（P1）实测：** splash-fast 实验分支 `m4-air-ane-p1` 把 30 个 GDN 输入投影交给 Neural Engine（`SPLASH_ANE_GDN=1` 才启用）。同一二进制开关对照：8K 冷 TTFT 中位数 −9.8%，32K −6.6%，128K −15.3%（400.04 → 338.71 s），Decode 不变；代价是常驻 KV 从 159,744 降到 114,688 tokens。过了 5% 门槛，但仍是实验分支，方案 A 默认引擎不变。详见 [ANE Prefill 移植设计第 9 节](docs/zh-CN/ane-prefill-design.md)。

### 从哪里开始
- **直接部署推荐方案：** [方案 A](docs/zh-CN/plan-a-qat-splash.md)
- **看为什么日常引擎用 Splash-fast：** [Splash-fast 1.1.5（1.1.4 / 上游 1.9.3 + PR #1633 + PM1 Copy Drafting；默认关闭的 ANE Prefill；Glimmer/Pixtral 支持；1.1.4 通过 `m4air114`，1.1.3 / 1.1.2 / 1.1.1 / 1.0.1 为回退）](docs/zh-CN/splash-fast-m4-air.md)
- **先看为什么是它：** [一眼对比](#一眼对比) 和 [为什么是 A](#为什么是-a)
- **看已经排除的路线：** [其他方案](docs/zh-CN/alternatives.md)
- **看 Strata（Mac Metal）实测：** [能加载，但 8K 卡死 — No-Go](docs/zh-CN/alternatives.md)
- **看 oMLX 0.8.6rc2 实测：** [oQ4e，8K 只有 20.5 tok/s — No-Go](docs/zh-CN/alternatives.md)
- **看 Qwegn 0.53.0 实测：** [50K 冷 TTFT 250.7s，代码 32.2 tok/s — No-Go](docs/zh-CN/alternatives.md)
- **看 Pi-Agent v4.0 LoRA 实测：** [Splash `--lora`：16K 冷 TTFT 50.8→101.3s — No-Go](docs/zh-CN/alternatives.md)
- **看 OXIL 实测（0.1.7 / 0.1.10）：** [0.1.10 Direct Metal Decode 8K–128K 39.3/32.2/33.7/33.8 tok/s，8K–64K 仍落后方案 A；24G 预算下 64K+ 被拒绝 — No-Go](docs/zh-CN/alternatives.md)
- **看 LiteRT-LM Q3 实测：** [能跑 128K 和事实检索，但 Decode 19–25 tok/s vs 方案 A 28–50 — No-Go](docs/zh-CN/alternatives.md)
- **看 Anemll Forge 0.2.1 实测：** [8K→64K Decode 24.3→6.5 tok/s，工具/IAM/Go 4/4 — No-Go](docs/zh-CN/alternatives.md)
- **看 PolyStrata 0.1.63 实测：** [Qwen4 UD-IQ2_XS + DFlash2，8K Decode 28.2 vs 49.6 tok/s — No-Go](docs/zh-CN/alternatives.md)
- **看 Muse Glimmer 1.5 实测：** [30B Dense，8K Decode 12.2 tok/s、工具/视觉正常 — 不作日常主模型](docs/zh-CN/glimmer-1.5-test.md)
- **复现数字：** [测评方法](docs/zh-CN/hardware-and-methodology.md) 和 [`results/`](results/)
- **看 BF16 PLE 实验：** [BF16 PLE 实验](docs/zh-CN/bf16-ple-experiment.md)（没有测到质量/速度收益，未采用）

## 一眼对比

| 方案 | 组合 | 8K 冷 / 热 Decode | 16K 冷 / 热 Decode | 运行内存 | 结论 |
|---|---|---|---:|---:|---|
| **A（当前，2027-01-01）** | Unsloth Dynamic v3.5 UD-Q4_K_XL（GGUF）+ Splash-fast 1.1.5（1.1.4 / 上游 Splash 1.9.3 + PR #1633 + PM1；ANE 默认关闭；Glimmer/Pixtral 支持）+ RadixArk DFlash2 | **50.5 / 55.7**（1.1.5 ABBA 均值；1.1.4 单轮 49.5/46.3；ANE p3 8K 48.2） | 未测（32K 冷 47.1；见上） | 24G 预算 | ✅ 当前使用（旧 Q4_K_M 已删除；1.1.5 为单轮 ABBA，未跑完整质量回归） |
| A（历史 QAT 5.2-bit，已删除） | QAT 5.2-bit MLX + Splash 1.9.1 / splash-fast 1.0.1 + RadixArk DFlash2 | **39.8–51.1 / 38.2–57.4** | **37.3–47.4 / 39.1–53.7** | 23.7 GiB | 历史对照 |
| 旧 B | mlx-community 4-bit + Splash + DFlash2 | 36.2–32.9 / 38.3–30.1 | 34.3 / 32.2 | 21.1 GiB | ❌ 更慢，已删除 |
| **B（无审查版）** | AtomicChat Uncensored v6 AD-IQ4_XS（GGUF）+ 官方 Splash 1.9.1 / splash-fast 1.0.0 + Inco DFlash2 | **50.6 / 56.0**（官方 1.9.1） | —（未测） | 22.7 GiB 固定运行时（24G 预算） | ⚠️ 8K 冷 Prefill 有收益；无审查 GGUF，仅作备选，未做质量/安全回归 |
| C | ISTA IQ3_XXS + llama.cpp Metal + 原生 MTP | 27.5 / — | 24.7 / — | 17.6 GiB | ⚠️ 很省内存，但只有 A 的 55–65% |
| G | Sushi 1.9.3 + STQ 3 bpw | 32.3–27.0 / 31.9–24.8 | 21.2 / 24.8 | ~16 GiB footprint | ❌ 更慢，已删除 |
| L1 | Swift MLX 4-bit（转换 scales/biases 后） | 41.7–37.7 / 41.0–35.4 | 29.7 / — | — | ❌ 更慢，已删除 |
| — | 方案 A 换 Inco DFlash2 草稿 | 40.2 / 44.0 | — | — | ❌ 仅换草稿，更慢（1.8.2 复测；64K 冷/热 35.4/37.7） |
| — | OXIL 0.1.10 + 现有 QAT 5.2-bit + RadixArk DFlash2 | 39.3 / 40.0 | — | 21.9 GiB 空闲；64–128K 峰值 27.7–28.0 GB | ❌ 8K–64K 更慢；24G 下 64K+ 被拒，已删除 |
| — | LiteRT-LM 0.21 Qwen4 Q3 Balanced（单文件 `.litertlm`） | 24.8 / 25.0 | 23.0 / 22.7 | 14.1 GiB GPU + PLE SSD | ❌ 更慢，已删除 |
| — | Anemll Forge 0.2.1 + GSQ-RCO IQ2_S + ANE ShExp + MTP5 | 24.3 / 23.4 | — | 0.3–1.5 GiB dirty（mmap/UBC） | ❌ 更慢，已删除 |
| — | PolyStrata 0.1.63 + Qwen4 UD-IQ2_XS + DFlash2 | 28.2 / 28.4 | 27.4 / 27.1 | ~16.4 GiB GPU alloc / 24G RAM used | ❌ Decode 更慢，已删除 |

A 的区间包含原始 1.8.0 基准、1.8.1 复测和 1.8.2 三轮复测；这台无风扇机器会话间波动 ±20–40%，不要拿单次样本跨版本比较。1.8.2 复测使用 256K 手动模式、24G 预算和默认并发；原始行在 `results/plan-a-1.8.2-256k.tsv`。口径：512 输出 token、`temperature=0`。“冷/热”是首次请求 vs 立刻用相同前缀缓存重放（LiteRT 的热数据是同一会话追加一轮，即多轮 KV 复用）。完整分尺寸表、TTFT、prefill、接受率和注意事项在详细文档里。这台无风扇机器单次波动 ±20–40%，单条样本只看趋势，不当分数。


**Strata 0.2.30（Qwen4 Compact，Mac Metal）** 在此表之后实测：能加载，但 2K 只有 17.6 tok/s Decode，8K 卡死 Qwen4 Metal prompt 路径，不构成候选。详情：[其他方案](docs/zh-CN/alternatives.md)。

**Strata 0.2.33 复测（2026-12-17）**：最新 Terminal 0.2.33 / Metal 引擎 0.1.83 + Compact v3 + MTP 已能完成 8K（不再卡死/SIGABRT），但 2K 冷 TTFT **48.9 s** / Decode **29.9 tok/s**（方案 A 5.69 s / 47.4），8K 冷 Prompt 读入 **200.1 s** / Decode **28.8 tok/s**（方案 A 中位 TTFT 22.29 s / 49.6）；热 Decode 约 29–30 tok/s。当前 Qwen4 Mac 实际只走 MTP，启动日志明确 `DFlash2 is for Qwen3.8-Flash-Next only`；2K/8K 已足够判定 **仍为 No-Go**，未测 16K/32K。Strata 安装与模型已删除，只保留方案 A。

**oMLX 0.8.6rc2（Mac 原生引擎，oQ4e）** 也测了：8K 下 Lightning MTP 只有 20.5 tok/s，DFlash2 16.4 tok/s，因为 34.4GB 模型迫使 PLE 走 SSD；方案 A 是 46.4。oQ3h 只多约 4GB 余量，也解决不了 PLE 瓶颈。详情：[其他方案](docs/zh-CN/alternatives.md)。

**Qwegn 0.53.0（QAT QWP_4 + DFlash2，Apple Silicon 原生）** 也测了 128K：50K 工具任务冷 TTFT **250.7s**，热重放 **0.96s**；8K 冷 **71.3s**，热 **0.16s**；177-token 代码生成 **32.2 tok/s**。工具/IAM/SCP 烟测 4/4 通过，生成的 unittest 也通过，但冷 Prefill 和 Decode 仍慢于方案 A。Qwegn 的 M5 Max 数据不能套到这台 10 核 M4 Air。详情：[其他方案](docs/zh-CN/alternatives.md)。

**方案 A 通过 Splash 1.8.1 `--lora` 加载 Pi-Agent v4.0 LoRA** 也测了 256K：PEFT 适配器能载入 QAT 5.2-bit 运行时模型，但 8K 冷 TTFT 从 **23.51s 升到 36.72s**，8K 冷 Decode 从 **47.6 降到 31.2 tok/s**，16K 冷 TTFT 从 **50.82s 升到 101.25s**，50K 工具冷 TTFT 从 **234.36s 升到 316.29s**。工具/IAM/SCP 烟测两边都是 3/4（IAM JSON 两边均失败）；一个代码生成内置检查从 FAIL 变成 PASS。结论：**No-Go**；适配器已删除，方案 A 恢复。详情：[其他方案](docs/zh-CN/alternatives.md)。

**harness-hub LoRA**（只改 attention，26 MB）在真实 omp agent 任务上测了两个（修分页、实现 TTL+LRU 缓存、写 IAM 策略；128K，`m4air.4`，ABBA）。`pi-adapted` 没有省 token：总输出 **+15%**、墙钟 **+9%**。`omp-adapted-xhigh-preview` 总输出 **−43%**、墙钟 **−37%**，6/6 通过；64K/128K 长上下文在同热态下冷 TTFT −3% ~ −1%、Decode −4% ~ 0%，needle 检索 8/8 正确。结论：**omp-preview 作为可选开关 `SPLASH_LORA=omp`，默认仍关闭**（每任务只有 2 轮、预览版、开启后需要用独立缓存冷 Prefill 一次）。详情：[其他方案 9.1 节](docs/zh-CN/alternatives.md)。

**OXIL 0.1.7 加载方案 A 现有 QAT 5.2-bit + RadixArk DFlash2**：权重能载入（`qwen4_moe`，DFlash2 开启、MTP 关闭），基础烟测通过；但按 24 GiB 上限运行时，8K–128K 冷 Decode 只有 **24.0 / 20.7 / 19.4 / 18.4 tok/s**，128K 冷 TTFT 为 **761.5s**，触发 `memory_pressure=hard`。2026-12-20 用 **OXIL 0.1.10**（Direct Metal Decode）复测：冷 Decode 提升到 **39.3 / 32.2 / 33.7 / 33.8 tok/s**，128K 冷 TTFT 降到 **669.5s**；但 8K–64K 仍比方案 A 慢 7–21%，128K TTFT 仍慢约 60%，且 24 GiB ceiling 下 64K/128K 被守卫拒绝（`memory ceiling reached (23.14 GiB / 24.00 GiB)`）；默认 26 GiB ceiling 下峰值内存 27.7–28.0 GB 并触发 `memory_pressure=hard`。结论：在这台 32GB M4 Air 上 **No-Go**；OXIL、Homebrew `mlx 0.33.0` 依赖及缓存已清理，方案 A 恢复。详情：[其他方案](docs/zh-CN/alternatives.md)。

**LiteRT-LM 0.21 + Qwen4 Q3 Balanced** 通过原生 Metal 成功加载，128K 会话缓存检索、工具调用和代码生成通过，内存也稳定（加载后系统空闲约 30%，swap 不增长）；但即使关闭思考（`reasoning_effort=none`）仍全面慢于方案 A：8K 冷 Decode **24.8 vs 49.6 tok/s**，16K **23.0 vs 45.7**，64K **21.1 vs 36.7**，128K **19.0 vs 27.8**（冷 TTFT **826.3s vs 418.2s**）。当前模型没有投机解码。结论：在这台 32GB M4 Air 上作为方案 A 替代品 **No-Go**；模型和运行时已清理。详情：[其他方案](docs/zh-CN/alternatives.md)。

**Anemll Forge 0.2.1（Qwen4-35B-A3B GSQ-RCO IQ2_S + ANE ShExp + MTP5）** 加载 26.99GB 权重约 20 秒（含一次性 ANE 编译），通过 zero-copy mmap/UBC 保持较低 dirty 占用（0.3–1.5GiB，swap 稳定约 886MiB，系统空闲 38–90%）；关闭思考时工具/IAM/Go 烟测 4/4 通过。但在这台 10 核 M4 Air（Metal 4 NAX=0）上 Decode 从 **8K 24.3 tok/s 降到 32K 13.5、64K 6.5**（方案 A：49.6 / 34.7 / 36.7），冷 TTFT 为 **36.1 / 208.0 / 608.8 秒**（方案 A：22.3 / 121.7 / 259.9 秒）。64K 结果已经足够判定，128K 未再测。结论：**No-Go**；引擎和 27GB 模型已删除。详情：[其他方案](docs/zh-CN/alternatives.md)。

**Unsloth Qwen4-35B-A3B-GGUF `UD-Q4_K_M` + Splash 1.8.2** 也在 128K 下测了（24G、nvfp4、RadixArk DFlash2）。首次 3 轮中位数为 8K/16K/32K 冷 Decode **56.7 / 49.3 / 38.5 tok/s**，64K 冷 **30.6**（范围 30.5–54.0，接受率主导）。关闭其他进程后的 5 轮复测中，8K/16K/32K/64K 冷 TTFT 为 **20.4 / 43.4 / 95.6 / 211.9 s**，冷 Decode 为 **51.6 / 54.8 / 43.5 / 44.2 tok/s**；冷 TTFT 5 轮波动约 2–5%，swap 稳定在 284 MB，40/40 请求完成，但 64K 冷 Decode 仍在 **33.9–48.2** 波动（接受率 0.377–0.664），速度没有完全稳定。长上下文复测（272K 临时上限）：64K/128K 冷 **41.5 / 37.3 tok/s**，256K 2 轮 **24.8 tok/s**（冷 TTFT 17.4–19.6 分钟，热 1.95 s）。工具/IAM/Go 烟测 4/4，但没有完整能力回归；结论：**不替换方案 A**，测试模型与缓存已删除。详情：[其他方案](docs/zh-CN/alternatives.md)。

**ISTA-DASLab GSQ-RCO `Q3_K` + Q8_0 n-gram + Splash 1.8.2** 也测了（128K、24G、nvfp4、RadixArk DFlash2、独立缓存）：8K 冷/热 Decode **62.2 / 60.0 tok/s**（方案 A 49.6 / 51.3，约 **+25% / +17%**）；但 16K/64K 冷中位数 41.9 / 33.6 低于 A 的 45.7 / 36.7，32K 38.6 略高，接受率整体低于 A。TSV `pressure`（系统空闲内存）17–28% vs 方案 A 约 13–14%，swap 589.88MB vs 855.38MB，内存余量更好。工具/IAM/Go 烟测 4/4，但 Q3_K 质量没有完整回归；结论：**不替换方案 A**，8K 更快、内存更宽裕，16K/64K 无稳定优势。模型、n-gram 表、缓存和服务已删除。详情：[其他方案](docs/zh-CN/alternatives.md)。

**ISTA-DASLab GSQ-RCO `IQ3_XXS` + Q8_0 n-gram + Splash 1.8.2** 也测了（128K、24G、nvfp4、RadixArk DFlash2）：8K 冷/热中位数 **52.3 / 50.0 tok/s**（方案 A 49.6 / 51.3），16K **39.7 / 48.0**（A 45.7 / 48.5），32K **48.0 / 38.1**（A 34.7 / 34.1），64K **29.8 / 37.4**（A 36.7 / 31.2）；冷热混合，接受率波动大。系统空闲内存 16–27% vs A 约 13–14%，swap 589.88MB vs 855.38MB。功能烟测 **3/4**：`s3_list_objects`、IAM JSON、Go 修复通过，但 `read_file` 两次拒绝调用工具（回答“我无法直接调用工具”）。结论：**不作为方案 A 默认替代**；测试模型、服务与临时缓存已清理。详情：[其他方案](docs/zh-CN/alternatives.md)。

**PolyStrata 0.1.63（`strata-poly` Metal）+ Qwen4 `UD-IQ2_XS` + DFlash2** 在这台 M4 Air 上做了 128K 测试（源码构建 commit `b5605db`，8K/16K/32K 各 2 轮冷热、512 输出）。即使全部 10,240 个路由专家都常驻 GPU 内存（9.6 GiB）且 DFlash2 已生效（Q8_0、5 层），冷 Decode 仍只有 **28.2 / 27.4 / 24.8 tok/s**，方案 A 为 **49.6 / 45.7 / 34.7**（慢约 28–45%）；热 Decode 为 28.4 / 27.1 / 24.7。冷 TTFT 为 23.37 / 48.82 / 104.06 s，方案 A 为 22.29 / 53.38 / 121.69 s（8K 更慢，16K/32K 更快）；接受率 0.53–0.60，内存压力 `normal`。所测 `UD-IQ2_XS` 是 2-bit，质量低于 QAT 5.2-bit；32K Decode 已足够判定，因此未测 64K/128K，也未跑工具/IAM/Go 回归。结论：**No-Go**；测试引擎、模型和缓存全部删除，方案 A 未改动。详情：[其他方案](docs/zh-CN/alternatives.md)。原始行：`results/polystrata-0.1.63-metal-qwen4-ud-iq2_xs-dflash2-128k.tsv`。

## 为什么是 A

以下理由只适用于历史 QAT 5.2-bit 基线；当前 Unsloth `UD-Q4_K_XL`（v3.5）尚未做完整质量回归，不能直接套用 QAT 结论。

1. **草稿接受率更高。** QAT 5.2-bit + RadixArk DFlash2 的接受率是 0.42–0.65；4-bit 社区模型只有 0.27–0.32，把它权重更小的优势全部抵消。
2. **敏感层保留更高精度。** QAT 使用 6-bit 专家层，不是全层统一 PTQ，并且保留了 MTP head。
3. **Splash 的流式卸载更有效。** 24 GiB 预算下 10,240 个专家槽常驻 9,090–9,142 个（约 89%），Decode 专家命中率约 99%，12.2 GiB 的 PLE 表从本地存储流式读取；128K 是日常容量，256K 仅手动临时用。

## 快速开始（方案 A）

```bash
git clone https://github.com/YOUR_GITHUB_NAME/qwen4-35b-a3b-m4-32gb-bench.git
cd qwen4-35b-a3b-m4-32gb-bench

# 方案 A 默认运行时：splash-fast 1.1.5（1.1.4 / 上游 Splash 1.9.3 + PR #1633 + PM1 Copy Drafting，默认关闭的 ANE GDN Prefill；包含 Glimmer/Pixtral 支持）
VER=1.1.5
DL=splash-$VER-arm64-macos26.tar.gz
mkdir -p engines/splash-$VER
curl -fL -o "/tmp/$DL" "https://github.com/flying1574/splash-fast/releases/download/$VER/$DL"
curl -fL -o "/tmp/$DL.sha256" "https://github.com/flying1574/splash-fast/releases/download/$VER/$DL.sha256"
test "$(tr -d '[:space:]' < "/tmp/$DL.sha256")" = "$(shasum -a 256 "/tmp/$DL" | awk '{print $1}')"
tar -xzf "/tmp/$DL" -C engines/splash-$VER --strip-components=1
# 可选官方回退：brew install incoai/tap/splash
python3 -m pip install -U "huggingface_hub[cli]"

mkdir -p models/unsloth-qwen4-35b-a3b-gguf/UD-Q4_K_XL
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-Q4_K_XL/*" \
  --local-dir models/unsloth-qwen4-35b-a3b-gguf
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/dflash2-radixark

SPLASH_API_KEY='change-me' ./scripts/start-plan-a.sh 128K
```

任何 OpenAI 兼容客户端指向 `http://127.0.0.1:18800/v1`，模型名 `qwen4`。

- 日常 128K：`./scripts/start-plan-a.sh`；默认 `SPLASH_PROFILE=m4air`（splash-fast 1.1.5，ANE 关闭；1.1.4 用 `SPLASH_PROFILE=m4air114` 回退，1.1.3 用 `SPLASH_PROFILE=m4air113` 回退），`1.1.2` 回退用 `SPLASH_PROFILE=m4air112`，`1.1.1` 回退用 `SPLASH_PROFILE=m4air111`，`1.0.1` 用 `m4air101`，`1.0.0` 用 `m4air100`，官方 Homebrew 1.8.2 用 `SPLASH_PROFILE=stock`。1.9.3 起持久缓存格式升级并加密，1.1.4 首次启动会重建一次持久缓存
- 打开 ANE Prefill：`ANE=p3 ./scripts/start-plan-a.sh`（1.1.1 上 8K/32K 冷 TTFT 约 −12% / −20%；1.1.2-rc.1 上 8K 17.68 → 14.51 s；常驻 KV 降到约 114,688 tokens；`/status` 的 `ane_gdn.state` 为 `on` 才表示已启用）。见 [ANE Prefill 移植设计](docs/zh-CN/ane-prefill-design.md)
- 大上下文临时模式：`./scripts/start-plan-a.sh 256K`；256K 冷 prefill 约 16 分钟，必须依赖前缀缓存。
- 可选 LoRA：`SPLASH_LORA=omp ./scripts/start-plan-a.sh`（默认关闭；适配器放在 `models/lora/`，启用后使用独立缓存 `cache/splash-lora-*`，见 [其他方案 9.1 节](docs/zh-CN/alternatives.md)）。
- 停止：`./scripts/start-plan-a.sh stop`

### 跑基准

```bash
export SPLASH_API_KEY='change-me'
BASE=http://127.0.0.1:18800 MODEL=qwen4 SIZES="8 16 32" ROUNDS=3 \
  ./scripts/bench-daily.sh
```

输出 TSV：prompt/cached/completion tokens、TTFT、prefill tok/s、decode tok/s、总耗时、drafted/accepted、接受率、内存压力和 swap。口径见[硬件与测评方法](docs/zh-CN/hardware-and-methodology.md)。

## 仓库结构

```
README.md / README.zh-CN.md       英文 / 中文总览
docs/en/, docs/zh-CN/             硬件与口径、方案 A、Splash-fast 运行时、其他方案
results/                          512-token 基准原始 TSV
scripts/start-plan-a.sh       可复现的方案 A 启动器
scripts/bench-daily.sh        冷/热基准脚本
```

- [硬件与测评方法](docs/zh-CN/hardware-and-methodology.md) · [Hardware & methodology](docs/en/hardware-and-methodology.md)
- [方案 A 部署与结果](docs/zh-CN/plan-a-qat-splash.md) · [Plan A deployment & results](docs/en/plan-a-qat-splash.md)
- [Splash-fast：方案 A 的 M4 Air 运行时](docs/zh-CN/splash-fast-m4-air.md) · [Splash-fast: the M4 Air runtime for Plan A](docs/en/splash-fast-m4-air.md)
- [其他方案：B/C/G/L1、草稿、其他引擎与运行时 LoRA](docs/zh-CN/alternatives.md) · [Alternatives](docs/en/alternatives.md)
- [Splash 优化调查记录：profile、逐 kernel 归因、接受率波动与已排除试验](docs/zh-CN/splash-optimization-investigation.md) · [Splash optimization investigation](docs/en/splash-optimization-investigation.md)

## 模型与引擎

| 项目 | 原始链接 |
|---|---|
| 当前方案 A 主模型（2026-12-23） | <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF> |
| DFlash2 草稿（RadixArk） | <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2> |
| Splash（上游） | <https://github.com/incoai/splash> |
| Splash-fast（方案 A 默认运行时） | <https://github.com/flying1574/splash-fast> · <https://github.com/flying1574/splash-fast/releases/tag/1.1.5> |
| PolyStrata 引擎（已测替代方案） | <https://github.com/simplexai-labs/PolyStrata> |
| 方案 B（无审查版）模型 | <https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF> |
| 旧方案 B 模型（已删除） | <https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit> |
| 历史方案 A 主模型（QAT 5.2-bit，已删除） | <https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX> |
| ISTA Qwen4 GSQ-RCO Q3_K / IQ3_XXS / Q8_0 n-gram | <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> |
| 方案 C 模型 / PLE | <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> |
| Inco DFlash2 草稿 | <https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2> |
| Qwegn 模型 | <https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP_4> |
| Qwegn DFlash2 草稿 | <https://huggingface.co/qwegnai/Qwen4-35B-A3B-DFlash2-QWP_4> |
| Qwegn 引擎 | <https://github.com/qwegnai/qwegn/releases/tag/v0.53.0> |
| Pi-Agent v4.0 LoRA | <https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA> |
| harness-hub pi-adapted / omp-preview LoRA | <https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted> · <https://huggingface.co/harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview> |
| OXIL 引擎 | <https://github.com/zach0028/oxil/releases/tag/v0.1.10> |
| LiteRT-LM Qwen4 Q3 Balanced | <https://huggingface.co/litert-community/Qwen4-35B-A3B> |
| Anemll Forge 引擎（qwen4-35B 分支） | <https://github.com/Anemll/anemll-forge/tree/qwen4-35B> |
| Anemll Forge Qwen4 权重 | <https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE> |

Sushi、Swift、Qwegn、Pi-Agent、OXIL、LiteRT、Anemll、ISTA Q3_K、ISTA IQ3_XXS 和 PolyStrata 的测试产物在测试后已删除；Sushi 和 Swift 的原始链接没有保留，其余链接保留在上表中；测得的配置与结果仍记录在[其他方案](docs/zh-CN/alternatives.md)里。当前方案 A 的 Unsloth Dynamic v3.5 `UD-Q4_K_XL` 模型保留在本机（旧 `UD-Q4_K_M` 已删除）。Splash-fast 发布版保留在 GitHub 作为方案 A 运行时；本机只在 `engines/` 下保存其运行时归档，不包含模型权重。



## 测评范围

- 机器：MacBook Air（M4，13 英寸），32 GB 统一内存，10 核 CPU / 10 核 GPU，无风扇，macOS 27.2.1。
- 服务预算：`--max-memory 24G`；日常上下文 128K。
- 512 输出 token，`temperature=0`，流式；Decode 不含 TTFT。
- 冷缓存：用唯一 nonce 打断前缀匹配；热缓存：同一请求立刻重放。
- 2026-12-23 当前 Unsloth 测试：8K/32K/64K/128K 各 3 轮、512 输出；128K 输入在 256K 上下文测试。历史 QAT 1.8.x 表中的 128K/256K 为 320 输出 token 的单次长上下文样本。
- 不记录存储、序列号、机器名、局域网地址、user名或 API key。

## 注意事项

- 这是单台无风扇笔记本；`thermal_state` 会在 `nominal` 和 `fair` 之间变化，持续跑会掉 10–20%。
- DFlash 接受率在 0.36–0.65 波动，配置不变 Decode 也能差 ±20–40%。
- 长上下文冷 prefill 才是瓶颈：50K 约 2.5 分钟，128K 约 7 分钟，256K 约 16 分钟。
- Thinking 会吃 `max_tokens`；预算 ≤256 时可能出现空回答或没有 tool_calls，这是预算问题，不是模型能力问题。

模型与引擎遵循各自许可证；本仓库只包含笔记、脚本和实测数字，可自由参考。
