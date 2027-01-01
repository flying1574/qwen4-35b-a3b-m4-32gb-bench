# Splash-fast：方案 A 的 M4 Air 运行时

> English: [Splash-fast M4 Air runtime](../en/splash-fast-m4-air.md)

## 1. 它是什么

**Splash-fast** 是独立版本化维护的运行时（不是上游官方构建）：

- 仓库：<https://github.com/flying1574/splash-fast>
- 长期分支：`main` / `m4-air-qwen4`（`m4-air-qwen4-1.9.2` 保留 1.9.2 / 1.1.2 构建；`1.1.3` 在 `main` 上基于 1.1.2 加入 PM1；`1.1.4` 在 `main` 上合并上游 1.9.3；`1.1.5` 在 `main` 上加入 PR #1633；`m4-air-qwen4-1.9.1` 保留 1.9.1 候选构建）
- 当前发布：`1.1.5`（基于 `1.1.4` / 上游 Splash 1.9.3 + PR #1633 Chained MoE；保留 PM1 Copy Drafting、M4 Air 调优、默认关闭的 ANE GDN Prefill、Glimmer/Pixtral 支持；`1.1.4` / `1.1.3` / `1.1.2` / `1.1.1` / `1.0.1` 保留作回退）
- 发布页：<https://github.com/flying1574/splash-fast/releases/tag/1.1.5>
- 归档：`splash-1.1.5-arm64-macos26.tar.gz`
- SHA-256：`dc9b2de08936c9da08a5d33e201489199c2f93ac51f361638c2e1a314206f623`
- Commit：`398b12f8`
- 上一版 `1.1.4`：SHA-256 `9e15f83d8c25174d5a66255de231dd0eba7487707db76b1e7151bd5039a8bf70`，Commit `126659a7`
- 上一版 `1.1.3`：SHA-256 `316fafa132795b3c2fdcc152a201ecbf7c4a6ebb57cd795a2d5104abad83c2ec`，Commit `36199691469023460a37e29ff62ce2baaab288e9`
- 上一版 `1.1.2`：SHA-256 `17215736c65d27a3e1d53ff831e52145b0745a44287cd89728640ffaa496a06c`，Commit `5046e746c664ef0f4cae9133ae08be2e7f052ed1`
- `1.1.1`：SHA-256 `e468d7cd0779426be9ce3e4a0d023b17a8ea7e0dba5b240b3c9774fa59429be6`，Commit `99bfc29285bac68624ab14d31dc36ece25be942b`
- 再前一版 `1.0.1`：SHA-256 `5887d23d7d061583cb567b552cd66d9d8e90ab449ddf8b6646b34016981ee3de`，Commit `c4bfd343885eae8706440aeaa1c071005ab63e1d`
- 版本映射：<https://github.com/flying1574/splash-fast/blob/main/VERSIONS.zh-CN.md>

以下改动曾以旧标签 `1.8.2-m4air.1`–`.4` 发布，全部包含在 `1.0.0` 中（引擎代码未变）：

1. 上游 **Splash 1.8.2**（`dc47951c`）；
2. `1.8.2-m4air.1` 已有内容：上游开放 PR [#1233](https://github.com/incoai/splash/pull/1233)（Qwen4 QSA Sparse Prefill 的 per-part block list 优化，提交 `aabfb326`）+ M4 Air profiling / A/B 钩子（默认关闭）；
3. `1.8.2-m4air.2` 新增的 8 项上游开放优化 PR：
   - [#1307](https://github.com/incoai/splash/pull/1307)（已 rebase 到 `#1233`）：稀疏注意力预计算 block 基址指针 + NVFP4 向量展开 + GQA-8 步进 8 blocks（32 tokens）；
   - [#1245](https://github.com/incoai/splash/pull/1245)：单 split 注意力 reduce 快路径 + threadgroup 暂存 split sums；
   - [#1246](https://github.com/incoai/splash/pull/1246)：GDN prefill scan 每 lane 2 状态行（共享内存减半）；
   - [#1200](https://github.com/incoai/splash/pull/1200)：greedy `argmax_shard` 16 字节 `float4` 向量化；
   - [#1257](https://github.com/incoai/splash/pull/1257)：Prefill PLE `pread` 移出引擎主循环，防止长 prompt 看门狗误杀；
   - [#1224](https://github.com/incoai/splash/pull/1224)：Prefill 阶段复用 target 临时显存给 draft context（32GB 本机额外多出 11 个常驻路由专家槽：9,142 → 9,153 / 10,240）；
   - [#1269](https://github.com/incoai/splash/pull/1269)：SSD reader 小批量任务按 8 块批量领取；
   - [#1215](https://github.com/incoai/splash/pull/1215) 低风险子集（`b2ce379a` / `ee9d386b` / `e6015928`）：保持 `uint32` 打包 token、长恢复并行建索引与减少扫描；
4. `1.8.2-m4air.3` 新增的 3 项 Decode 专项上游改动：
   - `ceb56d0e`：将流式 `ExpertStore` 的 staging 上限压至 64 槽（原 `32 * experts_per_tok = 256`）并加入 `retireAhead()` 安全回收，在 32GB M4 Air 上立即释放 **495 MiB**（660 → 165 MiB）直接转为常驻路由专家槽（**9,153 → 9,417 / 10,240**，常驻率 89.4% → 92.0%）；
   - [#1308](https://github.com/incoai/splash/pull/1308)：为融合 GGUF Decode 算子实例化 `_f32` 版本（`gguf_decode_sg_fused_l*_f32`、`gguf_column_fused_f32`、`gguf_matrix_fused_m*_f32`），将 DFlash2 draft LM head 等多段 FP32 投影合并为单次 dispatch；
   - `c9ada268`：`LinearGguf` 内联 `BufferList` 绑定，消除每层构建 dispatch 时的堆分配。
5. `1.8.2-m4air.4` 新增的上游 PR [#1333](https://github.com/incoai/splash/pull/1333) 长上下文 QSA 切片：
   - 64 行 block-indexer Prefill 评分：每个 staged block key 服务 64 个 query（原来 8 个），Prefill 与 verify-tree 评分都加入多步 `scoreGroups`；
   - 12-bit 两遍 Radix Top-K：每行评分只读 2 遍（原来 3 遍），block ID 全程 `uint32`，支持 256K（65,536 blocks）；
   - 流式 PLE Scratch 复用（`carried=false`）与 M4 10 核 staged K-split 保护。
   - 未合入：同一 PR 的 Fine-Row（17–192 行）staged Decode 投影和 64-lane 并发改动（`#1331/#1332/#1334/#1335`）；单请求 DFlash2 Decode 最多验证 8 行，不走这些路径。

归档是 arm64 macOS 26 运行时包（含内嵌 Python、启动器、引擎与 Metal 库），**不含模型权重**。解压后它是一个自包含的运行时目录，不是 Homebrew bottle。

## 2. 为什么方案 A 默认用它

| 原因 | 证据 |
|---|---|
| 直接针对当前瓶颈 | 方案 A 在 QAT 5.2-bit + NVFP4 KV + RadixArk DFlash2 下，PR #1233 在 32K/64K 冷 Prefill 上实测下降约 5–6% TTFT |
| 不换模型、KV 或草稿 | 只替换 Splash 引擎；模型、DFlash2、128K、24G、NVFP4 KV 与启动参数都不变 |
| 可回退 | 官方 Homebrew 1.8.2 保持不动，`SPLASH_PROFILE=stock` 可立即切回 |
| 上游仍在审核 | PR #1233 尚未合并；Splash-fast 把已验证的补丁固定下来，方便日常使用和继续做 A/B |
| 不是永久替代 | 上游已发布 1.9.0（含 PR #1233）。M4 Air 同热态下官方与 Splash-fast 没有可测差异（第 3.4 节）；Splash-fast 暂留只是为了不重建 23G 缓存，下一个 1.9.x 发布后再对比 |

## 3. M4 Air 实测：PR #1233 A/B

基线是官方 Splash 1.8.2，实验版是 `1.8.2-m4air.1` 的 PR #1233 核心；两边都用方案 A 配置（QAT 5.2-bit、128K、24G、NVFP4、RadixArk DFlash2、512 输出），ABBA 顺序，每边 2 轮冷/热：

| 输入 | 官方 1.8.2 冷 TTFT（两轮） | PR #1233 冷 TTFT（两轮） | 冷 Prefill：基线 → 候选 | 冷 TTFT 变化 |
|---|---:|---:|---:|---:|
| 32K | 96.94 s（88.26 / 105.63） | 91.94 s（89.69 / 94.20） | 343 → 359 tok/s（+4.7%） | **−5.2%** |
| 64K | 203.46 s（189.47 / 217.45） | 191.52 s（187.76 / 195.28） | 325.5 → 344.5 tok/s（+5.8%） | **−5.9%** |

- 热请求 TTFT 两边均约 0.18–0.37 s，没有变化。
- 热 Decode：32K 均值 46.65 → 51.65 tok/s，64K 41.85 → 42.55 tok/s；接受率本次在 0.341–0.679 波动，差异主要来自草稿接受率，不能归因于 PR。
- 两边 `loaded_model_layout_sha256` 一致；内存压力正常，swap 稳定在 276.31 MB，热状态 `nominal → fair`。
- **限制：** 每边只有 2 轮，无风扇 Air 的冷 Prefill 本身会漂移；PR 会改变少量 BF16 舍入，上游标量参考/oracle 通过，但本轮没有跑完整 Coding/IAM/工具调用回归。它是对 5–6% 趋势的初步验证，不是永久默认的完整质量认证。

原始数据：`results/plan-a-pr1233-ab.tsv`

### 3.1 M4 Air 实测：`1.8.2-m4air.2` vs `1.8.2-m4air.1`（2026-12-19）

在 `1.8.2-m4air.1` 基础上叠加上述 8 项 PR，使用相同方案 A 配置（128K、24G、NVFP4、RadixArk DFlash2、512 输出、同轮同尺寸 prompt 一致），按 `m4air.1 r1 → m4air.2 r1 → m4air.2 r2 → m4air.1 r2` 顺序实测（测于代码等价构建 `1.8.2-m4air.2-rc1`）：

| 输入（真实 token） | 类型 | `m4air.1` TTFT | `m4air.2` TTFT | TTFT 变化 | `m4air.1` ms/cycle | `m4air.2` ms/cycle | cycle 变化 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8K (7,468) | 冷 | 20.87 s | **19.70 s** | **−5.6%** | 79.84 ms | **73.72 ms** | **−7.7%** |
| 8K (7,468) | 热 | 0.13 s | **0.11 s** | **−15.4%** | 70.54 ms | **65.32 ms** | **−7.4%** |
| 32K (30,233) | 冷 | 88.50 s | **84.46 s** | **−4.6%** | 73.53 ms | **71.24 ms** | **−3.1%** |
| 32K (30,233) | 热 | 0.18 s | 0.18 s | 0.0% | 71.78 ms | **69.06 ms** | **−3.8%** |
| 64K (60,470) | 冷 | 182.40 s | **178.44 s** | **−2.2%** | 73.73 ms | **72.41 ms** | **−1.8%** |
| 64K (60,470) | 热 | 0.17 s | 0.17 s | +3.0% | 73.56 ms | **72.74 ms** | **−1.1%** |

- 全部 12 组对比中单轮 Decode verify cycle 均值从 **73.83 降到 70.75 ms（−4.18%）**，且 `m4air.2` 全程处于 `fair` 热态而 `m4air.1` 第一轮为冷机 `nominal`。
- 内存压力全程 15–17% 空闲，swap 恒定 471.62 MiB；常驻路由专家从 9,142 增至 9,153（/10,240）。
- 校验通过：`check_architecture.py`（36,500/36,500）、CPU 单测 `model-execution-plans`/`ssd-readers`、本机 M4 GPU `MTL_SHADER_VALIDATION=1` 单测（`paged-attention-plan`、`gdn-metal`、`target-sampling`）以及 4/4 功能烟测（`read_file`、`s3_list_objects`、IAM JSON、Go 并发修复）。

原始数据：`results/plan-a-m4air2-rc1-abba.tsv`

### 3.2 M4 Air 实测：`1.8.2-m4air.3` vs `1.8.2-m4air.2`（2026-12-19）

在 `1.8.2-m4air.2` 基础上叠加上述 3 项 Decode 改动，使用相同方案 A 配置（128K、24G、NVFP4、RadixArk DFlash2、512 输出、`temperature=0`），按 `m4air.2 r1 → m4air.3 r1 → m4air.3 r2 → m4air.2 r2` 顺序实测（测于代码等价构建 `1.8.2-m4air.3-rc1`）：

| 输入（真实 token） | 类型 | `m4air.2` TTFT | `m4air.3` TTFT | `m4air.2` ms/cycle | `m4air.3` ms/cycle | cycle 变化 | 专家 SSD 读次（`2 → 3`） | 专家读取量 MiB（`2 → 3`） |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8K (8,076) | 冷 | 21.65 s | 22.34 s | 69.99 ms | **65.44 ms** | **−6.51%** | 817 → **598** | 4,954 → **3,790** |
| 8K (8,076) | 热 | 0.17 s | **0.15 s** | 66.36 ms | **63.62 ms** | **−4.13%** | 214 → **98** | 3,089 → **2,548** |
| 32K (31,892) | 冷 | 88.41 s | **87.49 s** | 68.31 ms | **64.70 ms** | **−5.28%** | 184 → **99** | 3,466 → **2,415** |
| 32K (31,892) | 热 | 0.22 s | **0.19 s** | 66.14 ms | **65.05 ms** | **−1.66%** | 112 → **60** | 3,518 → **2,417** |
| 64K (63,707) | 冷 | 183.63 s | **181.62 s** | 68.89 ms | **68.75 ms** | **−0.22%** | 102 → **57** | 3,313 → **2,625** |
| 64K (63,707) | 热 | 0.28 s | 0.29 s | 68.21 ms | **68.07 ms** | **−0.21%** | 62 → 74 | 3,566 → **2,519** |

- 6 个场景 Decode 单轮 cycle 耗时全胜：全部 12 组 ABBA 均值 **67.99 → 65.94 ms（−3.01%）**，全程处于同热态 `fair` 的稳态轮（`r2` vs `r2`）更是 **75.11 → 69.65 ms（−7.26%）**，且 8K/32K/64K 冷 TTFT 在同热态下同步降 **−4.6% ~ −5.8%**。
- 端到端 Decode 均值 **39.88 → 41.16 tok/s（+3.23%）**；专家 SSD miss 读次下降 **−33.9%**（248.5 → 164.2 次/请求），读取量下降 **−25.5%**（3.65 → 2.72 GiB/请求）。
- 全程 `memory_pressure=normal`；校验通过 `check_architecture.py`（36,500/36,500）、CI CPU 单测（`model-execution-plans`、`ssd-readers`）、本机 M4 GPU `MTL_SHADER_VALIDATION=1` 单测（`expert-store`、`linear-plan`、`lora-projection`、`gdn-metal`、`target-sampling`）以及 4/4 功能烟测。

原始数据：`results/plan-a-m4air3-rc1-abba.tsv`

### 3.3 M4 Air 实测：`1.8.2-m4air.4` vs `1.8.2-m4air.3`（2026-12-20）

端到端 32K/64K/128K ABBA（`results/plan-a-m4air4-rc1-abba.tsv`）最后一轮 `m4air.3` 没有跑完，且被无风扇热漂移主导：这次改动不影响 Decode，但 Decode cycle 按运行顺序从 65 → 77 → 91 → 100 ms 一路上升。这组数据只作记录。

版本差异改用 `attention-sweep` 内核基准测量：Qwen4 `q4` 形状、真实 QSA indexer、NVFP4 KV，每个 full-attention 层处理一个 2048 行 Prefill chunk，8 轮交替 ABBA，每轮取 5 次中位数。

| 历史长度 | 单层注意力合计（`.3 → .4`） | Block indexer（`.3 → .4`） | 输出摘要 |
|---|---:|---:|---|
| 32K | 60.8 → 58.4 ms（−3.9%） | 10.2 → 8.0 ms（−21.4%） | 逐位相同 |
| 64K | 72.0 → 68.0 ms（−5.6%） | 18.6 → 14.4 ms（−22.5%） | 逐位相同 |
| 128K | 92.8 → 84.5 ms（−9.0%） | 35.3 → 26.9 ms（−23.8%） | 逐位相同 |
| 256K | 130.2 → 113.2 ms（−13.1%） | 70.2 → 53.4 ms（−23.9%） | 逐位相同 |

- Decode verify：block indexer −2% ~ −9%，单层注意力 −1.2% ~ −4.6%；两边输出摘要与 block list 长度完全一致。
- 只有 10 层 full-attention 走 QSA。按层数和 chunk 数折算，估计冷 TTFT 在 64K 约 −0.7 s（−0.4%）、128K 约 −2.6 s（−0.6%）、256K 约 −10.6 s（−1.1%）`[估算]`。Decode 在噪声内不变；PLE Scratch 复用省内存不省时间。
- 校验：CI 编译打包（run `50507269929`）、本机 M4 GPU `MTL_SHADER_VALIDATION=1` 单测（`qwen4-kernels`，含 72 行 4K 与 256K / 65,536 block 的 QSA 用例；`expert-store`、`linear-plan`、`target-sampling`），以及 256K 上下文 4/4 功能烟测。

原始数据：`results/plan-a-m4air4-qsa-sweep.tsv`、`results/plan-a-m4air4-rc1-abba.tsv`

### 3.4 M4 Air 实测：官方 1.9.0 与 `1.9.0-m4air.1-rc1` vs `1.8.2-m4air.4`（2026-12-21）

上游跳过 1.8.3，直接发布了 1.9.0（比 1.8.2 多 41 个提交），splash-fast 之前挑入的 PR #1233、#1307 等改动大多已在其中。为此基于 1.9.0 构建了候选 `1.9.0-m4air.1-rc1`（官方 1.9.0 + PR #1308 + M4 测量钩子，分支 `m4-air-qwen4-1.9`），与官方 1.9.0、`1.8.2-m4air.4`（现 `1.0.0`）做三方对照。

条件：QAT 5.2-bit、RadixArk DFlash2、NVFP4 KV、128K、24G，三个版本各用独立端口和临时缓存；8K/32K/64K（8,329 / 32,998 / 65,916 token），每版 2 轮冷热，512 输出，`temperature=0`；顺序 `m4air4 → stock190 → fork190 → fork190 → stock190 → m4air4`。36 个请求全部成功。

| 输入 | 指标 | m4air.4 | 官方 1.9.0 | 1.9.0-m4air.1 |
|---|---|---:|---:|---:|
| 8K | 冷 TTFT | 28.91 s | 29.36 s | 29.04 s |
| 8K | 冷 / 热 Decode（tok/s） | 43.9 / 41.2 | 40.9 / 37.5 | 37.5 / 42.0 |
| 32K | 冷 TTFT | 114.06 s | 111.25 s | 109.44 s |
| 32K | 冷 / 热 Decode（tok/s） | 33.6 / 35.7 | 35.0 / 32.1 | 39.4 / 33.0 |
| 64K | 冷 TTFT | 242.24 s | 224.90 s | 220.75 s |
| 64K | 冷 / 热 Decode（tok/s） | 34.4 / 32.6 | 31.1 / 31.4 | 34.1 / 32.3 |
| 全部 | 单轮验证周期（全部行 / 仅 `fair` 行） | 86.66 / 90.21 ms | 90.03 / 90.03 ms | 90.48 / 90.48 ms |

- 单轮验证周期 = (total − TTFT) / (completion − accepted)，不受 DFlash2 接受率波动影响。m4air.4 的全部行均值偏低，是因为它第 1 轮 8K 冷热两条处在 `nominal`（73.0 / 64.8 ms）；只看同处 `fair` 的行，三者为 90.2 / 90.0 / 90.5 ms，没有可测差异。
- 冷 TTFT 由运行顺序和热漂移主导：m4air.4 第 1 轮 32K/64K 为 102.5 / 224.9 s，排在最后的第 2 轮升到 125.6 / 259.6 s，均值因此偏高，不能当作版本差异。
- 内存：1.9.0 默认按并发规划内存，常驻路由专家从 9,421 降到 9,234 / 10,240（`--max-concurrent-requests 1` 时为 9,298）；全程 `memory_pressure` 为 normal/warning，系统空闲内存 15–17%，swap 0.74–1.65 GB。
- 其他代价：1.9.0 的 #1339 RoPE 修正把持久缓存格式从 2 升到 3，切换后要重建方案 A 的 23G 缓存；求和顺序变了，输出不与 1.8.2 逐位一致。
- 校验：CI 编译打包与 SHA-256；本机 M4 GPU `MTL_SHADER_VALIDATION=1` 单测 `lora-projection`、`linear-plan`、`expert-store`、`gdn-metal`、`target-sampling`、`qwen4-kernels` 通过；`paged-attention-plan` 两次超时（开校验 1,500 s、关校验 900 s），已完成的 682 / 496 个子项全部通过；4/4 功能烟测通过（Go 修复为静态检查，本机未装 Go）。

结论：No-Go。1.9.0 在这台 M4 Air 的单请求场景没有可测提速，换不来缓存重建和常驻专家减少的代价，方案 A 继续使用 `1.0.0`（与 `1.8.2-m4air.4` 引擎代码相同）。预发布 `1.9.0-m4air.1-rc1` 和分支 `m4-air-qwen4-1.9` 保留，上游出 1.9.x 后重新对比；测试用运行时与缓存已删除。

原始数据：`results/plan-a-190-threeway-abba.tsv`

### 3.5 方案 B（无审查 GGUF）上的官方 1.9.1 vs 1.0.0 对照（2026-12-22）

官方 Splash 1.9.1（`4250b866`）与 Splash-fast 1.0.0 在方案 B（AtomicChat Uncensored v6 AD-IQ4_XS + Inco DFlash2、256K、24G、nvfp4、独立临时缓存）上做 ABBA：8K/32K/64K/128K 各 2 轮冷/热，512 输出、`temperature=0`。

| 输入 | 官方 1.9.1 冷 TTFT / Prefill / Decode | 1.0.0 冷 TTFT / Prefill / Decode | 官方 1.9.1 热 TTFT / Decode | 1.0.0 热 TTFT / Decode |
|---|---:|---:|---:|---:|
| 8K | **19.45 s / 430 tok/s / 50.6** | 22.06 s / 378 / 50.3 | 0.12 s / 56.0 | 0.14 s / 47.5 |
| 32K | 92.80 s / 364 / 47.3 | 92.26 s / 360 / 44.0 | 0.15 s / 48.0 | 0.15 s / 44.8 |
| 64K | 190.66 s / 350 / 39.9 | 198.76 s / 333 / 39.1 | 0.24 s / 53.0 | 0.24 s / 37.0 |
| 128K | **401.73 s / 330 / 36.4** | 417.32 s / 316 / 36.8 | 0.17 s / 41.0 | 0.18 s / 33.8 |

- 8K 冷 Prefill 最稳定：两轮 TTFT 为 18.43 / 20.48 s vs 21.47 / 22.66 s（中位数 −11.8%，Prefill +13.8%）；128K 中位数 −3.7%，但 32K/64K 处于 `nominal → fair` 热漂移内，不能当作稳定版本收益。冷 Decode 两边接近；热 Decode 中位数官方更高，但接受率与热状态波动大。
- 重启后 128K 近失追问（同一 prompt 只改最后问题）：官方 1.9.1 启动恢复了 `6 restore points / 7464 KV blocks / 2948 MiB`，但请求 `KV matched 131,616 tokens past the last state`、`cached_tokens=0`，仍完整 Prefill（430.52 s）；1.0.0 启动恢复 0 个 restore points，也完整 Prefill（427.88 s）。该场景两边都没有可用的 state 边界，真正的多轮消息边界前缀复用尚未测试。
- 这说明 1.9.1 的 Prefill 更新在 Qwen4 GGUF 上有效，但方案 A 是 QAT MLX 权重与另一条缓存/常驻路径，不能直接外推；1.9.0 在方案 A 的三方测试没有可测收益（3.4）。因此先不直接切默认，按第 7 节在 1.9.1 上构建候选并回到方案 A 实测。详细数据与适用边界见[其他方案第 17 节](alternatives.md)；原始行：`results/plan-b-atomicchat-v6-191-abba.tsv`、`results/plan-b-atomicchat-v6-191-restart-128k.tsv`。

### 3.6 官方 1.9.1 在方案 A 的候选验证与 1.0.1 转正（2026-12-22）

1. **`1.9.1-m4air.1-rc1`（官方 1.9.1 + PR #1308 + M4 钩子）vs `1.0.0`**：方案 A 配置（QAT 5.2-bit + RadixArk DFlash2 + NFVP4、256K 手动上限、24G、8K/32K/64K/128K，各 2 轮冷/热，ABBA）。冷 TTFT 中位数：候选 **20.38 / 88.59 / 184.93 / 386.74 s** vs `1.0.0` 23.39 / 98.68 / 203.09 / 416.69 s（**−12.9% / −10.2% / −8.9% / −7.2%**）；冷 Prefill：410 / 375.5 / 358 / 340.5 vs 357 / 335 / 324.5 / 316 tok/s。8K 冷 Decode 42.5 vs 51.7 tok/s（接受率 0.343 vs 0.491），32K/64K/128K 冷 Decode 接近（42.0 / 41.1 / 36.9 vs 40.3 / 41.5 / 36.8）。原始：`results/plan-a-191-cand-vs-100-abba.tsv`。
2. **rc1 vs 官方 1.9.1**：同配置 ABBA（8/32/64/128，各 2 轮）。候选冷 TTFT 中位数 21.81 / 89.03 / 181.62 / 381.94 s vs 官方 21.59 / 87.23 / 181.22 / 374.83 s（候选 +1.0% / +2.1% / +0.2% / +1.9%，均在无风扇热漂移内）；冷 Prefill 候选低 1.2–2.9%；128K 冷 Decode 37.1 vs 44.8 tok/s、接受率 0.357 vs 0.456。结论：#1308 在方案 A 没有 Prefill 增益，Decode/接受率反而偏低。原始：`results/plan-a-191-official-vs-cand-abba.tsv`。
3. **rc2（移除 #1308，仅官方 1.9.1 + M4 钩子）vs 官方 1.9.1**：128K 三轮对称 ABBA（顺序 official r1 → rc2 r1 → rc2 r2 → official r2 → official r3 → rc2 r3），12 个请求全部成功。冷 TTFT 中位数 **400.38 vs 410.69 s（−2.5%）**，冷 Prefill 329 vs 321 tok/s，冷 Decode **35.3 vs 36.3 tok/s**，冷接受率 **0.369 vs 0.363**；差异在无风扇热漂移/接受率波动内，没有独立增益。热 Decode 中位数 33.9 vs 42.0 tok/s，但官方三轮为 46.0 / 34.5 / 42.0，波动大。swap 全程 428 MB；常驻路由专家 9,300 / 10,240。原始：`results/plan-a-191-rc2-128k-3r.tsv`。
4. **转正为 `1.0.1`**：rc2 于 2026-12-22 转正并定档独立版本 `1.0.1`（上游 1.9.1 + M4 钩子，不含 #1308）。相对 `1.0.0` 的 Prefill 提升来自上游 1.9.1；相对官方 1.9.1 基本等价。代价：持久缓存格式 v3，旧 v2 缓存需重建；常驻路由专家 9,300 vs 9,368；输出不与 1.8.2 逐位一致。`1.0.0` 保留为 `SPLASH_PROFILE=m4air100` 回退。本轮只测速度/接受率，未重跑 4 项功能烟测与输出质量回归。

### 3.7 1.0.1 上的两项负结果：`--expert-file-cache` 与 PR #1417（2026-12-23）

当前方案 A 配置：Unsloth `UD-Q4_K_M` + RadixArk DFlash2、128K 上下文、24G、`nvfp4`。两组 ABBA 每遍跑 8K/32K 各 2 轮冷热（512 输出、`temperature=0`），每遍重启服务并清空缓存；每格 4 个样本取中位数。另取每遍 `/status` 的 Decode 计数差值（周期数、GPU 时间、输出 token），比单请求 tok/s 噪声小。全程 `system_pressure=normal`，swap 418 MB，常驻路由专家 9,292 / 10,240。

**`--expert-file-cache on/off`（只用 1.0.1，顺序 `off → on → on → off`）**

| 指标 | off | on |
|---|---:|---:|
| 8K / 32K 冷 TTFT | 20.09 / 81.89 s | 19.67 / 82.17 s |
| 8K / 32K 冷 Decode | 47.7 / 48.5 tok/s | 47.0 / 47.0 tok/s |
| 8K / 32K 热 Decode | 56.2 / 54.0 tok/s | 54.7 / 50.8 tok/s |
| 每 token Decode GPU 时间（两遍） | 18.78 / 19.73 ms | 20.01 / 19.00 ms |
| 专家 Decode 命中率 | 99.87% | 99.86% |

off 时每遍只有约 1,500 次专家需要从 SSD 读，所以 macOS 文件缓存没有可省的读取。上游 issue #1371 里 file cache 追回 Decode 的场景是大量专家流式读取（24GB 机器），本机配置不满足。**不传该参数（引擎默认 off）。**

**PR #1417（Apple9 register tile 融合 Hyper-Connection）**

上游 PR #1417（open，head `45c6b12c`）把 8–32 行 drafted decode 的 Hyper-Connection low step 和 mix 合进 register tile 的 dispatch，作者在 M3 Ultra 上测到每周期 −2.1%。当前模型的 `hc_*` 投影是单段 Q8_0（一层 Q5_K），会走这条路径。基于 1.0.1 无冲突 cherry-pick，打包为候选 `1.0.2-rc.1`（CI 构建，SHA-256 `3bd9f37e…d050`）。

- 正确性：本机 M4 GPU 开 Metal shader validation 跑 PR 自带的 `linear-plan` 和 `qwen4-kernels`，全部通过，包括新增的 hyper low/mix table 逐位检查。这补上了作者说明里没做的"其他 Apple9 Mac"验证。
- 速度（顺序 `1.0.1 → 候选 → 候选 → 1.0.1`，每引擎 16 个请求、8,192 个 Decode token）：

| 指标 | 1.0.1 | 候选 | 变化 |
|---|---:|---:|---:|
| 每 Decode 周期 GPU 时间 | 70.77 ms | 71.12 ms | +0.5% |
| 每周期产出 token | 3.451 | 3.398 | −1.5% |
| 8K 冷 Decode | 49.8 tok/s | 49.8 tok/s | 0 |
| 32K 冷 Decode | 47.6 tok/s | 45.3 tok/s | −4.8% |
| 8K / 32K 冷 TTFT | 19.93 / 93.04 s | 19.92 / 92.97 s | 0 |

同一引擎四遍之间每周期 GPU 时间在 68.4–73.1 ms 之间漂移（无风扇热态从 `nominal` 进入 `fair`），+0.5% 落在漂移内。热 Decode 两格方向相反（8K 46.7 vs 60.5、32K 47.5 vs 41.2 tok/s），跟着 DFlash2 接受率走，不是 PR 带来的。**结论：M4 Air 上没有可测收益，候选已删除，不进入 Splash-fast。**

**`--verify-rows auto` 下输出不可复现**

同一 53-token prompt 做 greedy 探针（`temperature=0`）：

- 默认 `--verify-rows auto`：1.0.1 两次输出不同（ABBA 第 1、4 遍），候选两次相同。按 `splash serve --help`，专家需要流式读取时，`auto` 按实测周期耗时选每轮验证的行数，输出允许每次不同。所以跨版本输出 hash 不同不能当作补丁改变数值的证据。
- `--verify-rows all`：两个引擎各 3 次冷请求（384 token），6 次输出逐字相同，说明 PR #1417 不改变 greedy 输出。

以后比较两个版本输出是否一致，用 `VERIFY_ROWS=all`、单请求、冷缓存。日常仍用默认 `auto`（更快）。

原始数据：`results/plan-a-fast101-expert-file-cache-abba.tsv`、`results/plan-a-fast101-vs-pr1417-rc-abba.tsv`、`results/plan-a-fast101-vs-pr1417-rc-greedy-probe.tsv`。

### 3.8 1.0.1 的 Prefill 耗时拆分（2026-12-23）

目的：判断把注意力输入投影交给 Neural Engine（类似 oMLX PR #6808）最多能省多少 Prefill 时间。Splash 现有的 ANE Prefill 只支持 Dense 模型，Qwen4 这类 MoE 模型目前整段 Prefill 都在 GPU 上。

方法：在 1.0.1 上加了一个只用于分析的计时扩展（分支 `m4-air-prefill-census`，不进入发布版）。`decode-profile --prefill-only` 先跑一次融合的冷 Prefill，再把每个 dispatch 单独提交计时；新增的 `--prefill-shapes` 从每个 dispatch 的参数里读出矩阵形状 K×N，按"kernel + K×N"汇总。这样才能把同一个 kernel（`gguf_prefill_q80_a`）背后的 GDN 输入投影、输出投影和 Hyper-Connection 分开。模型目录、草稿和 `nvfp4` KV 与方案 A 相同；前后都没有热告警，swap 410 MB。

| 部分 | 8K | 32K |
|---|---:|---:|
| GDN 输入投影（`attn_qkv_gate`，2048×12352） | 15.5% | 15.0% |
| QSA q/k/v 输入投影（2048×9216） | 3.8% | 3.7% |
| indexer 投影（2048×640、2048×128） | 0.3% | 0.3% |
| **注意力输入投影小计** | **19.6%** | **19.0%** |
| 路由专家 GEMM（`moe_expert_gguf_m32_gate_up` + `down`） | 39.0% | 37.8% |
| 专家加载 `moe_expert_load` | 13.6% | 13.4% |
| Hyper-Connection（low 8192×256 / up 256×8192 / combine） | 9.6% | 9.3% |
| 输出投影（4096×2048） | 6.9% | 6.7% |
| QSA 稀疏注意力 | 6.0% | 8.5% |
| GDN scan | 2.3% | 2.2% |
| 其他 | 3.0% | 3.1% |

占比按逐个提交的时间计算：8K 共 4,695 个 dispatch、23.85 s，32K 共 19,251 个、102.05 s。实际融合运行的 GPU 时间是 8K 17.25 s、32K 74.77 s，多出的部分主要是大量小 dispatch 的提交开销。注意力输入投影都是大块 GEMM（每个约 31 ms），提交开销可以忽略，所以它在实际时间里的占比是 **8K 27.1%（4.67 / 17.25 s）、32K 25.9%（19.38 / 74.77 s）**。

结论：

- 超过事先定的 20% 门槛，ANE 卸载这条路线保留。如果 ANE 能完全藏住这部分，8K 冷 TTFT 最多从 21.2 s 降到约 16.6 s，32K 从 107 s 降到约 88 s（推算，未实测）。
- 上下文越长，注意力本身的占比越高（6.0% → 8.5%），投影的占比越低，所以 128K 的收益会比 32K 更小。
- 路由专家 GEMM 加专家加载仍占约 52%，是 GPU 上最大的部分。专家加载在 Prefill 里占 13.6%：每个 2048 token 的 chunk 几乎会用到全部 256 个专家，没常驻的约 9% 每个 chunk 都要重新读。这是独立于 ANE 的另一个方向。
- 32K 服务端 TTFT（107 s）比这里的 GPU Prefill（74.8 s）多约 32 s，没有拆开：可能来自之前 bench 时 `fair` 热态（这次是 `nominal`），也可能是 GPU 以外的等待。ANE 省不掉这部分。

原始数据：`results/plan-a-fast101-prefill-census.tsv`。

后续：M4 上的 ANE 实测与移植设计见 [ANE Prefill 移植设计](ane-prefill-design.md)。结论是分阶段做，第一阶段预计 8K 冷 TTFT −9%；第一阶段实测 8K −9.8%、128K −15.3%（同文第 9 节）；第三阶段（双 chunk 流水线）相对第一阶段 8K 再快 9.8%，32K 和 124K 持平（同文第 10 节）。

### 3.9 `1.1.1`：ANE 关闭时与 1.0.1 一致（2026-12-24）

`1.1.1` 把 ANE GDN Prefill（P1/P3，见 [ANE Prefill 移植设计](ane-prefill-design.md)）合进 `1.0.1` 的引擎，默认关闭。转正前在方案 A 上确认了不设 ANE 时行为和 1.0.1 一样。测的是代码相同的候选版 `1.1.0-rc.1`（CI 构建，提交 `0cc7bfee`）：

- **单测：** CI 构建的 8 个 Metal 测试在本机 M4 GPU 上开 shader validation 全部通过（`ane-projection`、`qwen4-kernels`、`linear-plan`、`lora-projection`、`gdn-metal`、`paged-attention-plan`、`expert-store`、`target-sampling`）。`paged-attention-plan` 在 shader validation 下要跑约 28 分钟。
- **输出逐位相同：** `--verify-rows all` 下，1.0.1 和 1.1.0-rc.1 按 `1.0.1 → rc → rc → 1.0.1` 各启动 4 次，每次清缓存后发 3 个请求：约 4.4K tokens 的工具调用首轮、约 29.6K tokens 的多 chunk 冷 Prefill、同一请求命中前缀缓存。24 个请求的回答和工具调用全部相同（hash `49ee2dfc…` / `2f10eee3…`）。
- **内存规划相同：** 两版常驻 KV 都是 159,744 tokens，常驻路由专家都是 9,292 / 10,240；1.1.0-rc.1 的 `ane_gdn.state` 为 `off`，没有加载 ANE 程序。
- **速度 ABBA：** `1.0.1 → rc → rc → 1.0.1`，每遍清缓存，8K、32K 各 2 轮冷/热，默认 `--verify-rows auto`。

| 指标 | 1.0.1 | 1.1.0-rc.1 |
|---|---:|---:|
| 每遍 Prefill GPU 时间（遍 1 / 4，遍 2 / 3） | 280.1 / 280.2 s | 278.0 / 278.5 s |
| 每个验证周期的 Decode GPU 时间 | 84.9 / 82.2 ms | 82.6 / 82.5 ms |
| 8K 冷 TTFT 中位数 | 22.2 s | 20.9 s |
| 32K 冷 TTFT 中位数 | 112 s | 115 s |
| 每遍接受率 | 0.513 / 0.499 | 0.568 / 0.561 |

- 两版的 GPU 时间相差不到 1%，冷 TTFT 在 8K 和 32K 上方向相反，都在无风扇机型的热漂移内。1.0.1 的第 1 遍 8K 慢 2–3 s，第 4 遍已经和 rc 持平。
- Decode tok/s 这次 rc 高 10–15%，但每周期 GPU 时间几乎相同，差别来自草稿接受率（`--verify-rows auto` 下每次运行不同），不是引擎变化。
- 中途一次启动失败（`runtime_reserve_exceeded`）是跑单测时设的 `MTL_SHADER_VALIDATION=1` 留在了环境里，Metal 校验层多占了内存；清掉后 1.0.1 和 rc 都正常。测试脚本已改为启动前去掉这个变量。
- **结论：** 不设 ANE 时 1.1.1 等同于 1.0.1，转正为方案 A 默认引擎，ANE 默认关闭。

原始数据：`results/plan-a-fast111-vs-101-greedy.tsv`（逐位比对，24 行）、`results/plan-a-fast111-vs-101-abba.tsv`（速度 ABBA，32 行）。

### 3.10 1.1.1 的 Decode 耗时拆分（2026-12-24）

目的：判断改写 Decode 的 GPU kernel 还有多大空间，特别是要不要移植 inferrax 的 `quant_simt_q512`（4 行 SIMD 量化 GEMV）。之前唯一的 Decode 拆分是旧 QAT 5.2-bit 模型上测的（见 [Splash 优化调查记录](splash-optimization-investigation.md) 第 3 节），kernel 已经换了，不能直接沿用。

方法：方案 A 模型（UD-Q4_K_M + RadixArk DFlash2，`nvfp4` KV），引擎为 1.1.1，ANE 关闭。`decode-profile --census on --census-cycles 8 --experts on`，B1，冷 Prefill 后输出 256 token，8K / 32K / 64K 各一次；全程热状态 `nominal`，swap 310 MB 不变。CI 两次没分到 macOS runner，`decode-profile` 在本机编译（只编 C++），metallib 直接用 1.1.1 发布包里的那份（SHA 一致），三档 census 用的是未改动的 1.1.1 代码。为了把同一个 kernel 背后的不同矩阵分开，另在 8K 上加了约 30 行只用于测量的代码，从每个 dispatch 的参数里读出 K×N，再按这个比例分摊三档的 kernel 时间。

**每个验证周期：**

| 档 | 计时周期中位数 | 抓取的整周期 | 各 pipeline 单独跑的合计 | 每周期 token |
|---|---:|---:|---:|---:|
| 8K | 74.6 ms | 69.6 ms | 62.3 ms | 2.00 |
| 32K | 73.0 ms | 66.3 ms | 63.1 ms | 3.25 |
| 64K | 73.1 ms | 58.1 ms | 52.8 ms | 3.25 |

每个周期只提交 1 个 command，wall 时间和 GPU 时间相差不到 0.6 ms，CPU 调度不是瓶颈。

**时间组成（占各 pipeline 单独跑的合计）：**

| 部分 | 8K | 32K | 64K |
|---|---:|---:|---:|
| GDN 输入投影（2048×12352，30 个） | 15.0% | 14.4% | 17.4% |
| QSA 输入投影（2048×9216，10 个） | 3.8% | 3.7% | 4.4% |
| 目标输出头（2048×248320） | 8.3% | 8.2% | 10.0% |
| mixer 输出投影（4096×2048，40 个） | 7.5% | 7.5% | 9.1% |
| Hyper-Connection（8192×256 / 256×8192，各 81 个） | 8.4% | 8.3% | 10.1% |
| **目标稠密投影小计（Q8_0）** | **43.0%** | **42.1%** | **51.0%** |
| 路由专家 GEMM | 28.9% | 34.2% | 8.7%（偏低，见下） |
| 专家加载 | 7.5% | 2.2% | 9.1% |
| 草稿（输出头、层、注意力） | 7.4% | 7.5% | 10.1% |
| 其他 | 13.2% | 14.1% | 21.0% |

**有效带宽（每周期读的权重字节 ÷ kernel 时间）：**

| 部分 | 每周期读取 | 8K | 32K | 64K |
|---|---:|---:|---:|---:|
| 稠密 Q8_0 合计（含草稿头） | 2,359 MiB | 85 GB/s | 86 GB/s | 85 GB/s |
| 目标输出头 | 515 MiB | 105 GB/s | 104 GB/s | 102 GB/s |
| GDN / QSA 输入投影 | 769 / 191 MiB | 86 / 84 GB/s | 89 / 87 GB/s | 88 / 86 GB/s |
| mixer 输出投影 | 340 MiB | 76 GB/s | 76 GB/s | 74 GB/s |
| Hyper-Connection down / up | 172 / 172 MiB | 66 / 73 GB/s | 66 / 72 GB/s | 65 / 71 GB/s |
| 路由专家 gate_up / down | 8K 999 / 610 MiB，32K 1,116 / 682 MiB | 90 / 100 GB/s | 85 / 92 GB/s | 不可信 |

专家读取量按"每层用到的不同专家数 × 40 层 × 每个专家的字节数"估算；每层不同专家数中位数为 20.9 / 23.3 / 16.0。

结论：

- 最大的矩阵（目标输出头）跑到约 104 GB/s，可以当作这台机器上这种 kernel 的实际上限。假设所有稠密投影都达到这个水平，每个周期能省约 5.0–5.5 ms，占计时周期的 7%。这是改写稠密 kernel 的收益上限，主要来自 Hyper-Connection 和 mixer 输出这些小矩阵。
- 路由专家已经跑到 85–100 GB/s，改写 kernel 的空间更小。它的耗时由每周期验证的行数决定：行数越多，用到的不同专家越多，要读的字节越多。
- inferrax 的 `quant_simt_q512` 是按每次最多 4 个 token 设计的，Splash 这里每周期验证 3–8 行，kernel 用 8 行一组。现有带宽已经接近上限，**不移植**。
- 剩下的方向都只有个位数百分比：一是 8K/32K 下抓取的整周期比各 pipeline 单独跑的合计多 3–7 ms，一个周期有 1,263 个 dispatch，这部分可能是相邻 kernel 之间的切换（推断，未单独测）；二是让 Hyper-Connection 和 mixer 输出接近 104 GB/s，最多省约 3 ms；三是减少每周期读的字节，目标输出头 515 MiB 和草稿头 199 MiB 每周期都以 Q8_0 全量读，降低精度会改变输出，要先做质量回归。

需要注意：

- 64K 的路由专家时间不可信。census 单独重放 MoE 这类间接 grid 时只用了最后一次访问的路由，64K gate_up 在 2.4–14.2 ms 之间跳，算出的带宽超过物理上限，表里没有给出。8K/32K 也有同样的偏差，只是程度更轻。
- 专家加载偏高：`decode-profile` 每次从空的专家缓存开始，只填到 66–69%，常驻运行的服务命中率更高（3.7 节测到 Decode 专家命中率 99.87%）。
- 每周期 token 数不能换算成实际 tok/s：只有 4 个计时周期，用的是合成 prompt，接受率和真实对话不同。
- 各投影的拆分比例来自 8K 的逐个重放，小 dispatch 的提交开销会让小矩阵的比例偏高一些。

原始数据：`results/plan-a-fast111-decode-census.tsv`。测量代码只在本机，没有合入 splash-fast。

### 3.11 `1.1.2`：合并上游 Splash 1.9.2（2026-12-27）

`1.1.2` 在 `1.1.1`（1.0.1 引擎 + 默认关闭的 ANE GDN Prefill）上合并上游 Splash 1.9.2（`9b9c018a`）。候选 `1.1.2-rc.1` 与正式 `1.1.2` 引擎代码相同；变更见 [1.1.2 release notes](https://github.com/flying1574/splash-fast/blob/main/docs/release-notes/1.1.2.md)。上游 1.9.2 会清空一次持久缓存；本机 `--activations auto` 启动日志仍为 `bf16 throughout for this model on this GPU`。

**同热态 ABBA：`1.1.1` vs `1.1.2-rc.1`（8K/32K，每遍清缓存，1 轮冷/热，顺序 `1.1.1 → rc.1 → rc.1 → 1.1.1`）**

| 输入/指标 | 1.1.1 两遍 | 1.1.2-rc.1 两遍 | 结论 |
|---|---:|---:|---|
| 8K 冷 TTFT | 19.53 / 22.32 s（均值 20.93） | 21.76 / 21.55 s（均值 21.66） | 无稳定差异（A1 起始 `nominal` 后转 `fair`，其余 `fair`） |
| 8K 冷 Prefill | 426 / 373 tok/s | 383 / 386 tok/s | 在热漂移内 |
| 32K 冷 TTFT | 90.34 / 93.55 s（均值 91.95） | 91.23 / 89.67 s（均值 90.45） | 在热漂移内 |
| 32K 冷 Prefill | 365 / 353 tok/s | 362 / 368 tok/s | 持平 |
| 8K 冷 Decode | 42.7 / 47.8 tok/s | 42.3 / 47.7 tok/s | 随接受率（0.388–0.593 vs 0.558–0.620）波动 |
| 32K 冷 Decode | 45.2 / 40.9 tok/s | 42.5 / 50.5 tok/s | 随接受率（0.390–0.515 vs 0.558–0.595）波动 |

结论：上游 1.9.2 在这台 M4 Air、BF16 Prefill 下**没有可测的单请求提速**；升级价值是上游 1.9.2 的修复/功能更新与保留 ANE。单臂三轮绝对值（8K/32K/64K/128K 冷 TTFT 18.15 / 76.48 / 159.70 / 358.37 s，冷 Decode 55.2 / 48.7 / 49.8 / 44.7 tok/s）是在 8K/32K `nominal` 更凉热态下测得；历史 1.0.1 数据从 8K 起是 `fair`，差值不能当版本收益。

- 内存：128K 上下文常驻路由专家 9,460 / 10,240（92%），256K 上下文 9,407 / 10,240（91%）；PLE 10,986 MiB 走 SSD；请求压力 14–18%，swap 约 215 MiB。
- ANE（`1.1.2-rc.1`，每模式一次 8K 冷请求）：off 17.68 s → P1 16.42 s（−7.1%）→ P3 14.51 s（−17.9%）；P3 `/status` `ane_gdn` 为 `state: on`、`pipelined: true`、全部命令走流水线、0 次重算；默认仍关闭。
- 128K 输入：默认 128K 上下文三轮均因输入上限（131,651 > 131,071 tokens）拒绝，无效行已从 8/32/64 TSV 剔除；用 256K 上下文重跑三轮成功（冷 TTFT 中位数 358.37 s，全程 `fair`）。
- 原始数据：`results/plan-a-fast112-vs-111-abba.tsv`、`results/plan-a-fast112-vs-official192-abba.tsv`、`results/plan-a-fast112-unsloth-ud-q4-km-8-32-64k-3r.tsv`、`results/plan-a-fast112-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`、`results/plan-a-fast112-ane-8k-1r.tsv`。质量/Coding 回归本轮未跑。

**补测：官方 Splash 1.9.2（`9b9c018a`，`splash-1.9.2-arm64-macos26.tar.gz`，SHA-256 `1fd96f5e...`）vs Splash-fast 1.1.2（8K/32K，每遍清缓存，1 轮冷/热，顺序 `官方 → 1.1.2 → 1.1.2 → 官方`，方案 A 配置、128K 上下文、24G、nvfp4、RadixArk DFlash2，512 输出、`temperature=0`）**

| 输入/指标 | 官方 1.9.2 两遍 | Splash-fast 1.1.2 两遍 | 结论 |
|---|---:|---:|---|
| 8K 冷 TTFT | 18.61 / 19.61 s（均值 19.11） | 19.36 / 19.69 s（均值 19.53） | 本方 +2.2%，在无风扇热漂移内 |
| 8K 冷 Prefill | 447 / 425 tok/s（均值 436） | 430 / 423 tok/s（均值 426.5） | 本方 −2.2% |
| 32K 冷 TTFT | 77.50 / 81.43 s（均值 79.47） | 79.98 / 81.62 s（均值 80.80） | 本方 +1.7% |
| 32K 冷 Prefill | 426 / 405 tok/s（均值 415.5） | 413 / 404 tok/s（均值 408.5） | 本方 −1.7% |
| 8K 冷 Decode | 50.4 / 42.9 tok/s（接受率 0.540 / 0.379） | 50.5 / 45.1 tok/s（接受率 0.520 / 0.430） | 随接受率波动 |
| 32K 冷 Decode | 45.1 / 47.7 tok/s（接受率 0.402 / 0.491） | 52.1 / 48.5 tok/s（接受率 0.532 / 0.503） | 随接受率波动 |
| 8K 热 TTFT | 0.10 / 0.10 s | 0.10 / 0.12 s | 一致 |
| 32K 热 TTFT | 0.21 / 0.21 s | 0.21 / 0.21 s | 一致 |

结论：Splash-fast 1.1.2 与官方 Splash 1.9.2 在本机单请求路径上**等价**；冷 TTFT / Prefill 差值 ≤ 2.2%，方向是官方略快但处于同热态对手的无风扇漂移范围内，Decode 差异随 DFlash2 接受率波动。默认关闭的 ANE 补丁没有引入可测回归，升级 1.9.2 本身也没有单请求提速。该组未额外记录 thermal 状态；原始数据：`results/plan-a-fast112-vs-official192-abba.tsv`。

### 3.12 `1.1.3`：从 Sparrow 合入 PM1 Copy Drafting（2026-12-27）

`1.1.3` 在 `1.1.2`（上游 Splash 1.9.2）基础上，从 [Sparrow](https://github.com/YanTianlong-01/sparrow)（Apache-2.0，commit `cd3529e4`）移植 **PM1 Change-Tracking Copy-Drafting**：`LookupIndex` 增加 CopyTrack，跨 64-token 窗口桥接局部编辑并学习重复替换（`old → new`）；`SPLASH_COPY_TRACK=0/1/2`，默认 2。**只采用 PM1**：未采用 H1 Thin-KV、B3 Prefill↔Decode 内存借用、Cache-Aware MoE Routing（`SPLASH_CACHE_DELTA`）、H2 Persistent Cold Sessions、PM3 Top-K；H2 等价能力由上游已有的 `--persistent-cache` 提供。归属见 splash-fast 的“引用与参考”与 `THIRD_PARTY_NOTICES`。

**同机 ABBA：纯重命名编码任务（2980 字符，6 遍独立启动/缓存，128K、24G、nvfp4、RadixArk DFlash2，ANE 关闭，`temperature=0`，`max_tokens=1800`）**

| 配置 | Decode tok/s（3 次） | 均值 | 接受率均值 | 输出 token（3 次） | 最终输出 |
|---|---:|---:|---:|---:|---|
| `SPLASH_COPY_TRACK=0` | 91.50 / 91.48 / 91.12 | 91.37 | 77.3% | 798 / 798 / 798（reasoning 105） | 2980 字符，6/6 一致 |
| `SPLASH_COPY_TRACK=2` | 104.95 / 113.68 / 104.78 | 107.80 | 85.7% | 849 / 755 / 849（reasoning 156 / 62 / 156） | 同上 |

- 平均 Decode **+18.0%**，中位数 **+14.7%**；最低 on（104.78）仍比最高 off（91.50）高 **+14.5%**；6 次均 `finish=stop`，最终输出哈希一致（`f886a3c03029…`），`legacyAccountId=0`、`accountId=38`；冷 TTFT 3.94–4.07 s。
- 较早 4 遍同类任务（3293 字符）：`track=0` 96.91 / 94.81 → `track=2` 110.56 / 120.85 tok/s，均值 95.86 → 115.71（**+20.7%**），接受率 78.7% → 92.3%，最终输出 4/4 一致。
- 通用 8K 单轮对照：off 冷 TTFT 19.15 s / Prefill 435 tok/s / 冷 Decode 56.6 tok/s / 接受率 0.622 / 热 Decode 60.5；on 20.16 s / 413 / 56.9 / 0.595 / 61.5；Decode +0.5% / +1.7%，无回归；TTFT 差约 1 s 为单轮热漂移（Prefill 代码未改）。
- `--verify-rows all`：同一配置重复输出一致；off/on 最终代码内容一致（3293 字符），隐藏 reasoning 文本在近 tie 处有措辞差异（834 vs 874 字符）。`--verify-rows auto` 下隐藏 reasoning 长度有波动，但最终输出一致。
- 局限：收益集中在高复制编码编辑；另一版带 bug 修复的编码 Prompt reasoning 波动大，速度差 +3.9% 属噪声，不能当作普适提升。未重跑长上下文 8K–128K 三轮，`1.1.2` 基线表仍适用。
- 原始数据：`results/plan-a-fast113-pm1-rename-6r.tsv`、`results/plan-a-fast113-pm1-rename-abba4.tsv`、`results/plan-a-fast113-pm1-8k-control.tsv`、`results/plan-a-fast113-pm1-exactness.tsv`。

### 3.13 `1.1.4`：合并上游 Splash 1.9.3 + Glimmer / Pixtral 支持（2027-01-01）

`1.1.4` 以 `1.1.3` 为基础，完整合并上游 Splash `1.9.3`（`0f6074d4`，21 个提交），保留本机 PM1、M4 调优和默认关闭的 ANE GDN Prefill。合并时解决 6 个冲突文件（`RuntimeResources.mm`、`Runtime.cpp`、`QwenTarget.cpp`、`Qwen4ExpTarget.cpp`、`dev/native.mk`、`README.md`）；`LookupProposals` 与新增的 `AneProjection` 自动合入。上游带来 Qwen GDN 归一化/decay 对齐、专家预取、ANE FFN 启动修复、严格工具 Schema、Muse Glimmer 1.5 / Pixtral（Mistral 5 Nano）路径支持与加密持久缓存。**首次启动会重建一次持久缓存；GDN 数值对齐可能改变 greedy 输出。**

本机实测（Unsloth UD-Q4_K_XL，RadixArk DFlash2，128K，24G，nvfp4，ANE 关闭，1 轮冷/热，512 输出、`temperature=0`）：

| 输入 | 冷 TTFT | 冷 Prefill | 冷 Decode | 冷接受率 | 热 TTFT | 热 Decode |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 19.95 s | 417 tok/s | 49.5 tok/s | 0.584 | 0.10 s | 46.3 tok/s |
| 32K | 86.80 s | 380 tok/s | 36.1 tok/s | 0.386 | 0.24 s | 38.0 tok/s |

- `ANE=p3` 8K 单轮：冷 TTFT **16.90 s**、Prefill **493 tok/s**、冷 Decode **48.2 tok/s**、冷接受率 0.536；热 0.13 s / 54.6 tok/s / 0.567；`/status` `ane_gdn.state=on`、pipelined true、2 条命令、120 次评估、0 次重算。
- 方案 B（AtomicChat v6）1.1.4 烟测：`schema_version=9`、`ane_gdn/ane_ffn=off`、`system_pressure=normal`；短请求正常返回 `2`，Decode **54.72 tok/s**、接受 18/48（仅为短请求烟测，未跑 8K/32K 基准）。
- 同一 1.1.4 运行时还测了 Muse Glimmer 1.5 30B（UD-Q4_K_XL + mmproj Q8_0 + BF16 assistant draft）：2K/8K/32K 冷 Decode 15.4 / 12.2 / 10.9 tok/s；见 [Glimmer 实测](glimmer-1.5-test.md)。Glimmer 是 Dense 30B，速度不能与 Qwen4 MoE 直接比较。
- 局限：本轮为单轮冷/热与烟测，不是三档三轮 ABBA；Glimmer/Pixtral 已完成代码整合，但未做完整质量回归。原始数据：`results/plan-a-fast114-q4kxl-8-32k-1r.tsv`、`results/plan-a-fast114-ane-p3-8k-1r.tsv`、`results/glimmer-1.5-fast114-2-8-32k-1r.tsv`。

### 3.15 `1.1.5`：上游 PR #1633 Chained MoE（2027-01-01）

`1.1.5` 在 `1.1.4` 之上合入上游开放 PR [#1633](https://github.com/incoai/splash/pull/1633)（提交 `303d981d`，仅修改 `MoE.h`、`MoE.cpp`、`moe.metal`、`moe_gguf.metal` 及相关测试/golden）：`MOE_TILES_ALL`、`MOE_TILES_RESIDENT`、`MOE_TILES_LOADED` 三种范围全部使用 Chained MoE，链式 kernel 按 `first..end` 处理选中专家。候选 `1.1.4-rc.pr1633` 的 CI run `53129359820` 全部通过；正式 `1.1.5` 的 CI run `53137075444` 也全部通过。

同机 ABBA（1.1.4 vs 1.1.5；Unsloth `UD-Q4_K_XL`、RadixArk DFlash2、128K/24G/nvfp4、ANE off、512 输出、`temperature=0`；顺序 `1.1.4 → 1.1.5 → 1.1.5 → 1.1.4`，每遍独立启动与临时缓存）：

| 场景 | 1.1.4 均值 | 1.1.5 均值 | 变化 |
|---|---:|---:|---:|
| 8K 冷 Decode | 42.20 tok/s | 50.50 tok/s | **+19.7%** |
| 8K 热 Decode | 52.35 tok/s | 55.70 tok/s | +6.4% |
| 32K 冷 Decode | 43.40 tok/s | 47.10 tok/s | **+8.5%** |
| 32K 热 Decode | 44.85 tok/s | 38.40 tok/s | −14.4% |
| 64K 冷 Decode | 47.50 tok/s | 50.30 tok/s | **+5.9%** |
| 64K 热 Decode | 39.40 tok/s | 48.90 tok/s | +24.1% |

- 冷 TTFT 均值：8K 20.13 → 20.39 s、32K 82.03 → 84.77 s、64K 169.43 → 176.62 s（Prefill 约 −1.9% / −3.8% / −4.4%；两次基线自身 TTFT 跨轮波动约 10–20%，目前不能区分热漂移与真实 Prefill 代价）。
- `--verify-rows all` 精确性对照：同一请求下基线与 #1633 的 `content`（186 字符）与 `reasoning_content`（10 字符）SHA-256 完全一致；#1633 不改变输出。
- 冷请求三档均为正收益；热 32K 较低主要伴随接受率下降（0.415 vs 0.464）。这是每档 1 轮的 ABBA，热 32K 和 Prefill 数字应视为噪声，不是定论。
- 原始数据：`results/plan-a-fast114-vs-pr1633-abba.tsv`；精确性 JSON 见 `/Volumes/FXMD87/localai/experiments/pr1633-114/`（本机实验目录，未纳入仓库）。

### 3.16 1.1.4/1.1.5 Decode census 与后续候选评估（2027-01-01）

在 **Splash-fast 1.1.4 + Unsloth UD-Q4_K_XL + RadixArk DFlash2 + nvfp4** 上重跑 Decode census（B1、256 cycles、8 个 census cycle、fp32 state、ANE off），用于替代旧的 QAT/1.1.1 带宽估算：

| 输入 | Prefill | 周期中位数 | 捕获周期 | pipeline 单独合计 | tokens/cycle | ms/token |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 18.996 s | 73.98 ms | 71.39 ms | 71.76 ms | 2.48 | 29.95 |
| 32K | 93.027 s | 87.80 ms | 84.07 ms | 97.67 ms | 2.72 | 33.26 |
| 64K | 232.184 s | 94.27 ms | 79.07 ms | 88.11 ms | 2.54 | 40.57 |

主要 kernel（每周期 ms）：

| Kernel | 8K | 32K | 64K |
|---|---:|---:|---:|
| `gguf_decode_sg_q80_l1` | 18.79 | 19.65 | 20.91 |
| `gguf_decode_sg_q80_l2` | — | 24.02 | 23.26 |
| `gguf_decode_sg_fused_l1` | 12.29 | 12.49 | 12.98 |
| `gguf_decode_sg_fused_l2` | — | 15.11 | 16.23 |
| `moe_expert_gguf_m8_gate_up` | 16.08 | 23.68 | 12.21 |
| `moe_expert_gguf_m8_down` | 10.12 | 16.23 | 9.08 |
| `moe_expert_load` | 1.06 | 6.35 | 11.50 |
| `gguf_decode_sg_af4g64_l1` | 2.56 | 3.04 | 3.22 |
| `attention_nvfp4_sparse_kv2_g8_vt` | 1.93 | 2.83 | 3.08 |

- 专家驻留：8K 8,018/10,240、32K 8,336/10,240、64K 8,521/10,240；每周期非驻留约 6.4–6.8 个专家，读取约 26–31 MiB。
- MoE `gate_up + down` 在 8K/32K/64K 为 **26.2 / 39.9 / 21.3 ms**，`moe_expert_load` 为 **1.06 / 6.35 / 11.50 ms**；Dense `gguf_decode_sg_*` 仍是最大单项，不能只优化 GEMV 或只看 TPS。
- 草稿 ABBA（同一 1.1.4 + UD-Q4_K_XL，RadixArk vs Inco，8K/32K/64K 各 1 轮冷热）：冷 Decode 均值 RadixArk/Inco 为 8K 35.95/35.35、32K 33.00/30.15、64K 39.75/34.65 tok/s；冷 TTFT Inco 慢约 4–18%。单遍接受率波动大，但当前没有证据支持替换 RadixArk，继续保留 RadixArk 默认。原始数据：`results/plan-a-fast114-draft-abba.tsv`。
- **后续候选评估**（均未改变当前默认）：
  1. **PR #1617（Vectorized GGUF Repack + Coalesced Expert Load）**：diff 786 行，仅改 `runtime/metal/kernels/shared/gguf_repack.metal`；在当前 1.1.5 上 `git apply --check` 干净通过，是最低风险的下一项。应重点测 8K/32K/64K 冷 Prefill，而不是只看 Repack kernel 时间；若 `moe_expert_load` 已被 GPU 计算覆盖，端到端收益会小。（后续已在 3.17 节实测，未转正。）
  2. **PR #1539 / #1607（ANE 读 MoE prompt / 动态 ANE mixer share）**：diff 分别约 6,524 / 8,623 行，且在当前树 `git apply --check` 均在 `Makefile` 失败，需要手工 rebase；M4 Air 只有单颗 16 核 ANE，不能套用 M3 Ultra 双 ANE 的 21–22% 数据；等 #1617 后再做，并保留默认关闭的 ANE GDN P3。
  3. **PR #1595（Speculative Expert Dropping）**：diff 944 行、可干净应用，但属于 opt-in 近似优化，会丢弃 speculative verify rows 的低权重专家，不保证与原模型等价；只适合单独质量实验，不进入默认方案。
  4. **inferd 的 GG_LIVE / GG_NOGATHER / 2048-row Prefill chunk**：作为设计参考；需要改 MoE Gather/GEMM 结构，优先级低于 #1617；可在后续单独测 chunk 2048/3072/4096 对 Prefill 与 p99 Decode 的影响。
  5. **QDA-Qwen4-35B-A3B-Q4-GGUF**：约 36.2 GB 的质量对照模型，作者 LiveCodeBench 数据未经 M4 Metal 原生验证，暂不替换 UD-Q4_K_XL。

### 3.17 1.1.5 后续 PR 验证（2027-01-02）：#1617 / #1693 / #1627 / #1684 均无稳定收益；#1609 取消

在 Splash-fast 1.1.5 上依次构建并测试了 4 个上游候选，全部未改动方案 A/B 默认引擎、模型和启动脚本。统一配置：Unsloth UD-Q4_K_XL、RadixArk DFlash2、128K、24G、nvfp4、ANE 关闭、512 输出、`temperature=0`；ABBA 顺序 `1.1.5 → 候选 → 候选 → 1.1.5`，每遍独立启动和缓存，8K/32K/64K 各 1 轮冷/热。

| 候选 | 改动 | 8K 冷 TTFT | 32K 冷 TTFT | 64K 冷 TTFT | 冷 Decode 变化（8K / 32K / 64K） | 判定 |
|---|---|---:|---:|---:|---:|---|
| PR #1617 | Vectorized GGUF Repack + Coalesced Expert Load | +0.9% | +3.7% | +4.3% | +7.9% / −0.8% / +9.9% | No-Go；Prefill 均值反而慢 2.1–5.0%，Decode 差异在接受率波动内 |
| PR #1693（含 #1690） | 与 #1690 堆叠的调度改动 | +12.8% | +11.9% | +3.4% | −3.6% / −6.7% / +6.7% | No-Go；8K/32K 冷 TTFT 与 Decode 均变差，64K 不显著 |
| PR #1627 | 需手工 rebase（与 #1633 在 `moe_gguf.metal:646` 冲突） | +4.0% | +3.7% | +7.4% | −12.0% / +3.6% / −17.0% | No-Go；64K 冷 TTFT 慢 7.4%、冷 Decode 低 17%，8K 冷 Decode 也低 12% |
| PR #1684 | ExpertStore 调度优化 | +21.4% | +12.6% | +0.3% | −7.9% / −9.4% / +5.1% | No-Go；8K/32K 在热态下也慢于基线，64K 冷 TTFT 持平 |

- 原始数据：`results/plan-a-fast115-vs-pr1617-abba.tsv`、`plan-a-fast115-vs-pr1693-abba.tsv`、`plan-a-fast115-vs-pr1627-abba.tsv`、`plan-a-fast115-vs-pr1684-abba.tsv`（均含 `pass`、`engine` 列）。
- 无风扇 M4 Air 的热漂移依然明显：例如 #1684 的 8K 冷 TTFT 基线两遍为 18.77 → 22.26 s，候选两遍为 24.28 / 25.53 s；64K 两臂均在 187–189 s 内持平。因此这些负结果**不能当作每个候选都造成真实回退**；能确认的是**没有出现可复现的正向收益**，不足以转正。
- 4 个候选在短请求 + `--verify-rows all` 下的 `content` / `reasoning_content` SHA-256 与 1.1.5 一致；正确性通过不能替代性能门槛。
- #1617、#1627、#1684 的候选引擎、分支和 tag 已删除；#1693 未转正。当前默认仍为 1.1.5，不再追加这些小补丁。
- **PR #1609（Muse Glimmer 1.5 30B `--ane-layers`）取消**：该 PR 基于上游 1.9.2，改动 170 个文件（+20,057/−2,889），与 1.1.5 合并有 46 个冲突；计划先以 1.9.2 + PR 独立评估，但按用户决定停止 Glimmer 方向，未生成 `--ane-layers` 预处理文件、没有测试数据，评估分支和 tag 已删除。Muse Glimmer 不再作为后续候选。
- 其余候选状态：#1539 / #1607 仍需手工 rebase 且 M4 Air 只有单颗 16 核 ANE；#1595 是 opt-in 近似优化；inferd 的 GG_LIVE / GG_NOGATHER 与 QDA 模型仍仅作后续研究，不进入 1.1.5。

## 4. Prefix Cache 实践

Splash 已经内置 `--persistent-cache` 和 `--cached-states exact`，不需要改代码。用约 35.8K prompt、固定前缀、只改末尾问题，在独立缓存下实测：

| 场景 | Prompt | 命中缓存 | TTFT |
|---|---:|---:|---:|
| 冷请求，唯一内容 | 35,804 | 0 | 119.73 s |
| 相同前缀 + 新后缀 B | 35,800 | 32,768 | 10.89 s |
| 相同前缀 + 新后缀 C | 35,797 | 35,744 | 0.67 s |
| 改动开头第一个字符，后缀相同 | 35,800 | 0 | 119.79 s |
| 完全重复第一个请求 | 35,804 | 35,776 | 0.29 s |

结论：

- 前缀必须从第一个 Token 开始保持稳定；只改开头会让缓存命中归零。
- 第一次复用可能只命中 32K 附近的检查点；下一轮预热后可命中 35.7K，后续 TTFT 降到 1 秒以内。
- 日常 Agent 应把稳定的 System Prompt、工具定义、项目规则和历史放前面，把当轮任务、动态时间/会话 ID 放后面。

原始数据：`results/plan-a-prefix-cache-practice.tsv`

## 5. 负结果：`--activations auto`

上游 [issue #1249](https://github.com/incoai/splash/issues/1249) 在 M5 Pro 上报告 `--activations auto` 可提速冷 Prefill 15–24%。本机 M4 Air（GPU family 9、10 核）实测无效，启动日志直接显示：

```text
activations auto, bf16 throughout for this model on this GPU
```

ABBA 实测（8K/32K，各 2 轮冷/热）与 `--activations bf16` 无系统性差异，差异在无风扇噪声内。原因是 `auto` 的 INT8 Prefill 路径面向 M5 及以后（Apple10/11）的矩阵单元，M4 退回 BF16。**日常启动脚本不设置该参数，继续使用默认 BF16。**

原始数据：`results/plan-a-activations-auto.tsv`

## 6. 日常使用与回退

在本机 `localai` 目录：

```bash
# 默认：1.1.5，ANE 关闭（1.1.4 / 上游 Splash 1.9.3 + PM1 Copy Drafting + PR #1633 Chained MoE；SPLASH_COPY_TRACK 默认 2）
./scripts/start-A.sh

# 打开 ANE GDN Prefill（1.1.1 起效）：p3 = 跨 chunk 流水线（8K 冷 TTFT 约 −12%，32K 约 −20%），p1 = 顺序执行
# 代价：常驻 KV 约 159,744 → 114,688 tokens；/status 的 ane_gdn.state 为 on 才表示已启用
ANE=p3 ./scripts/start-A.sh
ANE=p1 ./scripts/start-A.sh

# 回退 1.1.4、1.1.3、1.1.2、1.1.1、1.0.1、1.0.0（旧 1.8.2 基线）以及更早的 1.8.2-m4air.3/.2/.1
SPLASH_PROFILE=m4air114 ./scripts/start-A.sh
SPLASH_PROFILE=m4air113 ./scripts/start-A.sh
SPLASH_PROFILE=m4air112 ./scripts/start-A.sh
SPLASH_PROFILE=m4air111 ./scripts/start-A.sh
SPLASH_PROFILE=m4air101 ./scripts/start-A.sh
SPLASH_PROFILE=m4air100 ./scripts/start-A.sh
SPLASH_PROFILE=m4air3 ./scripts/start-A.sh
SPLASH_PROFILE=m4air2 ./scripts/start-A.sh
SPLASH_PROFILE=m4air1 ./scripts/start-A.sh

# 回退官方 Homebrew 1.8.2（需先 brew install incoai/tap/splash）
SPLASH_PROFILE=stock ./scripts/start-A.sh

# 检查解析结果
./scripts/start-A.sh --print-config

# 仅排查/比对用：两版输出逐位比较时固定验证行数（日常不要设）
VERIFY_ROWS=all ./scripts/start-A.sh
```

`EXPERT_FILE_CACHE`、`VERIFY_ROWS`、`PLE_MEMORY`、`PLE_FILE_CACHE`、`STATE_FORMAT`、`MAX_CONC` 都是可选环境变量，不设置时启动脚本不传对应参数，使用引擎默认值。本机实测这些参数都没有稳定收益（见 3.7 节和方案 A 文档第 6 节），日常保持不设置。

公开仓库的 `scripts/start-plan-a.sh` 支持同样的 profile（`m4air`、`m4air113`、`m4air112`、`m4air111`、`m4air101`、`m4air100`、`m4air3`、`m4air2`、`m4air1`、`stock`；`1.1.4` 通过 `m4air114` 回退）和 `ANE=off|p1|p3`；先下载并解压 release 到 `engines/splash-1.1.5/`：

```bash
VER=1.1.5
DL=splash-$VER-arm64-macos26.tar.gz
mkdir -p engines/splash-$VER
curl -fL -o "/tmp/$DL" "https://github.com/flying1574/splash-fast/releases/download/$VER/$DL"
curl -fL -o "/tmp/$DL.sha256" "https://github.com/flying1574/splash-fast/releases/download/$VER/$DL.sha256"
test "$(tr -d '[:space:]' < "/tmp/$DL.sha256")" = "$(shasum -a 256 "/tmp/$DL" | awk '{print $1}')"
tar -xzf "/tmp/$DL" -C engines/splash-$VER --strip-components=1
```


## 7. 推广/退休条件

继续使用 Splash-fast 的前提：

- 32K/64K 冷 TTFT 相对官方仍有约 3–5% 以上稳定提升；
- Decode、接受率、内存压力不恶化；
- 工具调用、IAM JSON、Go 修复和真实 Coding 任务通过回归；
- 没有比官方 1.8.2 更严重的稳定性问题。

2026-12-22 的方案 A 验证（第 3.6 节）已完成：1.9.1 候选相对 `1.0.0` 在 64K/128K 冷 TTFT 约 −8.9% / −7.2%，但相对官方 1.9.1 没有独立增益；移除 PR #1308 后以 **`1.0.1`** 转正。后续规则：

1. `1.1.5` 作为方案 A 日常默认（`SPLASH_PROFILE=m4air`，ANE 默认关闭，PM1 Copy Drafting 默认开启），`1.1.4` 通过 `m4air114` 回退，`1.1.3` 保留为 `m4air113` 回退，`1.1.2` 保留为 `m4air112` 回退，`1.1.1` 为 `m4air111`，`1.0.1` 为 `m4air101`，`1.0.0` 为 `m4air100`；旧的 `1.8.2-m4air.3/.2/.1` 和官方 1.8.2 继续保留。
2. ANE 默认打开的条件：日常用 `ANE=p3` 一段时间（约一周）没有出现方括号短答或 ANE 重算；之后再改 `start-A.sh` 的默认值，并在这里记录。
3. 新上游版本（1.9.x 后续）必须在本机做同热态 ABBA（32K/64K/128K，记录缓存重建、专家数、Decode、接受率、内存压力）；冷 TTFT 稳定快 3–5% 且无回归才进入新版本。
4. 1.1.5 为单轮 ABBA；正式日常使用前建议补一次工具调用 / IAM JSON / Go 修复 / 真实 Coding 回归，以及 1.9.3 加密持久缓存首次重建验证。
5. 后续优先做局部微基准（例如按每专家行数选择 MoE Prefill `m64/m128` tile），不再仅因上游版本号升级而切换引擎。
