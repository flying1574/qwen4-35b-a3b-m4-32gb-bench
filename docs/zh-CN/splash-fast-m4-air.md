# Splash-fast：方案 A 的 M4 Air 运行时

> English: [Splash-fast M4 Air runtime](../en/splash-fast-m4-air.md)

## 1. 它是什么

**Splash-fast** 是基于 [incoai/splash](https://github.com/incoai/splash) 1.8.2 派生、独立版本化维护的运行时（不是上游官方构建）：

- 仓库：<https://github.com/flying1574/splash-fast>
- 长期分支：`main` / `m4-air-qwen4`（另保留 `m4-air-qwen4-1.9` 作为 1.9.0 实验分支）
- 当前发布：`1.0.0`（独立版本号；与旧版 `1.8.2-m4air.4` 引擎代码相同；旧版 `1.8.2-m4air.3`、`.2`、`.1` 保留作回退）
- 发布页：<https://github.com/flying1574/splash-fast/releases/tag/1.0.0>
- 归档：`splash-1.0.0-arm64-macos26.tar.gz`
- SHA-256：`bbcd8aa73a5a8494373f1c56e77538a5385eca5ce9b2daa6ea83bd9ec8897943`
- Commit：`1ad25e23a4368204ba8f281e2e0e4baf27450433`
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
# 默认：1.0.0（与 1.8.2-m4air.4 引擎代码相同：1.8.2-m4air.3 + PR #1333 QSA 切片）
./scripts/start-A.sh

# 回退 1.8.2-m4air.3、1.8.2-m4air.2 或 1.8.2-m4air.1
SPLASH_PROFILE=m4air3 ./scripts/start-A.sh
SPLASH_PROFILE=m4air2 ./scripts/start-A.sh
SPLASH_PROFILE=m4air1 ./scripts/start-A.sh

# 回退官方 Homebrew 1.8.2（需先 brew install incoai/tap/splash）
SPLASH_PROFILE=stock ./scripts/start-A.sh

# 检查解析结果
./scripts/start-A.sh --print-config
```

公开仓库的 `scripts/start-plan-a.sh` 支持同样的五个 profile（`m4air`、`m4air3`、`m4air2`、`m4air1`、`stock`）；先下载并解压 release 到 `engines/splash-1.0.0/`：

```bash
DL=splash-1.0.0-arm64-macos26.tar.gz
mkdir -p engines/splash-1.0.0
curl -fL -o "/tmp/$DL" "https://github.com/flying1574/splash-fast/releases/download/1.0.0/$DL"
curl -fL -o "/tmp/$DL.sha256" "https://github.com/flying1574/splash-fast/releases/download/1.0.0/$DL.sha256"
test "$(tr -d '[:space:]' < "/tmp/$DL.sha256")" = "$(shasum -a 256 "/tmp/$DL" | awk '{print $1}')"
tar -xzf "/tmp/$DL" -C engines/splash-1.0.0 --strip-components=1
```


## 7. 推广/退休条件

继续使用 Splash-fast 的前提：

- 32K/64K 冷 TTFT 相对官方仍有约 3–5% 以上稳定提升；
- Decode、接受率、内存压力不恶化；
- 工具调用、IAM JSON、Go 修复和真实 Coding 任务通过回归；
- 没有比官方 1.8.2 更严重的稳定性问题。

上游跳过 1.8.3，于 2026-12-20 发布 1.9.0（已含 PR #1233）。2026-12-21 的同条件三方对照（第 3.4 节）显示官方 1.9.0 与 Splash-fast 在同热态下没有可测差异，Splash-fast 已不满足"冷 TTFT 稳定快 3–5%"这一条；暂留 Splash-fast 只是因为切换要重建 23G 缓存、常驻专家变少，而速度没有收益。下一个 1.9.x 发布后，升级 Homebrew 官方版并用 `SPLASH_PROFILE=stock` 同条件重测；官方达到或超过 Splash-fast 时，切回官方并删除 `engines/splash-1.0.0/` 与旧版 `engines/splash-1.8.2-m4air.*/`，不要在 Splash-fast 上继续堆叠本地补丁。
