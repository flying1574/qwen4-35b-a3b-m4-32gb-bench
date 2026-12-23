# Qwen4 注意力输入投影交给 Neural Engine：M4 实测与移植设计（2026-12-23）

本文是 Splash-fast 的 ANE Prefill 移植设计。只用于研究，不改方案 A 的脚本、模型、缓存或默认引擎。

## 1. 结论

**Go，分阶段做。** 第一阶段只做 GDN 输入投影的"顺序卸载"（GPU 等 ANE 算完再继续），预计 8K 冷 TTFT 从 21.2 s 降到约 19.3 s（−9%）；第三阶段做双 chunk 流水线，预计约 17.2 s（−19%）。这些是由下面的实测分项推算的，没有端到端实测。

**P1 已实测（第 9 节）：** 同一二进制开关 ANE，8K 冷 TTFT 中位数 −9.8%（均值 −12.6%），32K −6.6%，128K 单次 −15.3%（400.04 → 338.71 s），过了 5% 门槛；Decode 每 token GPU 时间不变。可以进入 P3，但 P1 仍是实验分支，方案 A 默认引擎不变。

决定性的三个数字（本机 M4，macOS 27.2.1）：

| 项目 | 实测 |
|---|---|
| ANE 算一次 GDN 输入投影（2048 行，Q8_0 原样权重） | 13.4 ms，GPU 同一投影 30.8 ms（ANE 快 2.3 倍） |
| ANE 服务为一个已加载程序占的内存 | 约 125–134 MiB |
| ANE 满载时 GPU Prefill 变慢 | 11.4–12.9% |

## 2. 背景

- Splash 现有的 ANE Prefill（`runtime/ops/AneFfn.cpp`）只拆 Dense 模型的 FFN；文档写明 MoE 模型的 mixer 和 decode 都留在 GPU。方案 A 的 Qwen4 是 MoE，整段 Prefill 都在 GPU 上。
- 3.8 节的拆分显示，注意力输入投影占实际 GPU Prefill 时间 27.1%（8K）/ 25.9%（32K），其中 GDN 输入投影（`attn_qkv_gate` + `ssm_beta_alpha`，2048×12352）约占 21%，QSA q/k/v（2048×9216）约占 5%。
- 方案 A 当前模型里，这两组权重都是 **Q8_0**：30 个 GDN 层全部是，10 个 QSA 层（3、7、…、39）是 Q8_0，第 40 层是 Q5_K。indexer 投影是 BF16，量很小，不考虑。
- oMLX PR #6808 用同样的思路在 M3 Ultra 上测到约 +27% Prefill 吞吐，但它给全部投影常驻一份 INT8 权重。按方案 A 的形状算，那份权重约 960 MiB，而方案 A 在 128K 时只剩约 877 MiB 余量。

## 3. 实测方法

在 1.0.1 源码上写了一个只用于分析的探针（`dev/benchmarks/ane_projection_probe.mm`，不进入任何发布版），直接调用 Splash 自己的 `ane::Program`（和 FFN 拆分走同一条私有接口）：

- 用 MIL 生成 GDN（N=12352）和 QSA（N=9216）投影程序，权重作为输入传入，这样一个程序能服务所有层，和 `AneFfn` 的做法一致。
- 测三种算法：
  - **W8A8**：权重按行 int8、激活按 token int8（`AneFfn` 现有方式）。
  - **W8A16 按行**：权重按行 int8，激活 fp16。
  - **W8A16-g32**：直接使用 Q8_0 的 int8 码和每 32 个一组的 fp16 scale，ANE 乘的就是 Q8_0 的原始权重，不做重新量化。
- 每个程序测：编译 + 加载时间、单次求值时间、连续 16 次的平均时间、和 CPU 参考值的误差。
- 内存：同时持有 8 个不同的程序，用整机空闲内存（free + speculative）和 wired 页的变化除以 8，得到每个程序的服务端内存。
- 干扰：用 1.0.1 的计时工具跑 8K 冷 Prefill，顺序 `单独 → 旁边 ANE 满载 → 单独 → 旁边 ANE 满载`，比较融合 GPU 时间。

全程热状态 nominal，swap 固定 402 MB，18800 端口没有服务。

## 4. 实测结果

### 4.1 速度与误差（2048 行，连续求值）

| 方案 | GDN（12352） | QSA（9216） | 相对 CPU 误差 | 说明 |
|---|---:|---:|---:|---|
| GPU `gguf_prefill_q80_a`（3.8 节回放） | 30.8 ms | 22.9 ms | — | 当前方案 A |
| ANE W8A8 按行 | 6.5 ms | 4.9 ms | 3.5e-4 | 需要 GPU 重新量化权重和激活 |
| ANE W8A16 按行 | 9.1 ms | — | 2.9e-4 | 需要 GPU 重新量化权重 |
| **ANE W8A16-g32（Q8_0 原样）** | **13.4 ms** | **9.9 ms** | 3.4e-4 | 不重新量化，只做格式转换 |
| ANE W16A16 | 失败 | — | — | 12352×2048 的 fp16 权重输入求值报错 |

- 误差都是相对 CPU 用同一份权重计算的结果，只反映 ANE 的 fp16 累加误差，量级 3e-4。W8A8 和按行 W8A16 另外还有"把 Q8_0 重新量化成按行 int8"的误差，这次没测，`AneFfn` 在 Qwen3.8 上记录过约 2.5–2.8%。
- 推荐 **W8A16-g32**：比 GPU 快 2.3 倍，数值上就是 Q8_0 原样，正确性最容易验证。W8A8 更快，但会多出重新量化误差，等第一阶段稳定后再考虑。
- 单个程序里放 13 种行数（512–2048，步长 128）可以编译，首次编译加载 5.5 s，之后从缓存加载约 10 ms。Splash 文档记录 M4 上 22 个函数会编译失败，所以行数档最多保持在 13 个左右。

### 4.2 内存

| 程序 | 每个程序的服务端内存（整机 / wired） |
|---|---:|
| W8A8，GDN 2048 行 | 约 96 / 95 MiB |
| W8A16 按行，GDN 2048 行 | 约 76 / 85 MiB |
| W8A16-g32，GDN 2048 行 | 约 134 / 133 MiB |
| W8A16-g32，GDN + QSA 两个函数 | 约 125 / 123 MiB（两个函数共用一份） |

- 这块内存在 Metal 之外，引擎的 Metal 内存统计看不到，只能从整机空闲内存看出来。这和 Splash 文档对 FFN 拆分的描述一致。
- 再加上 GPU 侧要分配的：双缓冲权重 51 MiB、fp16 输入 8 MiB、输出 48 MiB，合计约 **230–240 MiB**，是常驻全部 INT8 权重方案（约 960 MiB）的四分之一。
- 每个路由专家槽约 1.93 MiB，所以这 240 MiB 大约相当于 124 个专家槽，约占常驻专家（9,292 / 10,240）的 1.3%。Prefill 时每个 chunk 本来就要重新读未常驻的专家，按专家加载占 13.6% 线性估算，会多出约 3% 的 Prefill 时间。Decode 的专家命中率是 99.87%，影响应该很小（推断）。

### 4.3 GPU 与 ANE 的相互干扰

| 遍次 | 条件 | 8K 融合 GPU 时间 |
|---|---|---:|
| A1 | 单独 | 18.67 s |
| B1 | ANE 满载（99.6%） | 21.74 s |
| A2 | 单独 | 19.86 s |
| B2 | ANE 满载（99.5%） | 22.13 s |

- ANE 满载时，GPU Prefill 变慢 11.4–12.9%。两者共用统一内存带宽，ANE 读权重会挤占 GPU 的带宽。
- 实际设计里 ANE 只需要约 18% 的时间，按比例估算干扰约 2%。这是线性推算，第三阶段需要实测确认。
- ANE 在 GPU 同时满载时，每次求值从 13.4 ms 变成 14.9–16.1 ms（慢 11–20%）。

## 5. 设计

### 5.1 数据路径（每层、每个 2048 行 chunk）

1. GPU 把 `normalized`（bf16，2048×2048）转成 fp16，写入 ANE 输入 IOSurface（通道在前），每层约 0.5 ms（估算，参照 `ane_ffn_pack`）。
2. GPU 提前一层把下一层 Q8_0 权重的 int8 码和 fp16 组 scale 拷进双缓冲 IOSurface。Q8_0 本身就是 int8 + 每 32 个一个 fp16 scale，只需要换布局，不需要重新量化。每层约 25.6 MiB，按 120 GB/s 约 0.4 ms（估算）。
3. 通过 shared event 交给 ANE 求值（`ane::Handoff`）。
4. ANE 把 fp16 输出写回，GPU 等 event，再把输出转成 `gdnPacked` 原来的 bf16 布局，接着跑原有的 conv/scan。

插入点只有一个：`QwenTarget::addPrefillMixer` 里的 `linear.add(... mixer.inputProjection ...)`。GDN 和 QSA 各有一个。

### 5.2 复用现有代码

- `ane::Program`、`ane::Surface`、`ane::Handoff`：直接复用。
- 失败处理照搬 `AneFfn`：任何 ANE 失败都会让拆分在这个进程里停用，当前 chunk 回到纯 GPU 重算；ANE 比 GPU 慢就暂停（`ane_ffn::Breaker`）。
- 启动校验照搬 `AneFfn::verify`：用前两层比较 ANE 和 GPU 的结果，误差超出界限就停用。
- 不能直接复用的：`AneFfn` 的程序生成、权重布局和 join kernel 都是为 SwiGLU FFN 写的，需要新写一个 `AneProjection`（预计 `runtime/ops/AneProjection.{hpp,cpp}` 加几个 Metal kernel）。

### 5.3 三个阶段

| 阶段 | 内容 | 预计 8K / 32K 冷 TTFT | 风险 |
|---|---|---|---|
| 当前 1.0.1 | — | 21.2 / 107.1 s | — |
| P1 | 只卸载 30 个 GDN 输入投影，顺序执行 | 约 19.3 / 98.9 s（−9% / −8%） | 低：GPU 等 ANE，不改层顺序 |
| P2 | 加上 10 个 QSA q/k/v（第 40 层 Q5_K 留在 GPU） | 约 18.9 / 96.9 s（−11% / −10%） | 低 |
| P3 | 双 chunk 流水线：ANE 算 chunk B 第 L 层投影时，GPU 算 chunk A 第 L 层的 scan、注意力和 MoE | 约 17.2 / 89.5 s（−19% / −16%） | 中：要改 `addPrefillLayers` 的层循环顺序 |

估算已扣除：每层每 chunk 约 1.5 ms 的打包和交接开销、ANE 并发时自身变慢 15%、P3 的 GPU 干扰约 2%。没有扣除专家槽减少带来的约 3%。

P3 可行的依据：方案 A 每个 Prefill 命令有 4 个 2048 行 chunk（`kPrefillGroupChunks = 4`），层循环是"每层依次跑各个 chunk"，所以已经有现成的并行机会。

### 5.4 关键约束

- **在途求值数上限 127**：ANE 客户端对一个程序最多同时排 127 次求值。P1 只卸载 GDN，30 层 × 4 个 chunk = 120 次，刚好放得下；P2 加上 QSA 后是 40 × 4 = 160 次，超过上限，需要把一个 Prefill 命令拆成两个 Metal 命令，或者让第 4 个 chunk 的 QSA 留在 GPU。
- **ANE 只在 Prefill 用**：Decode 和 verify 都留在 GPU，Decode 速度不受影响。
- **短输入收益小**：新增输入不到 512 行时不走 ANE；P3 需要至少 2 个 chunk（约 4K token）。日常 Agent 对话多数轮次是命中缓存后只处理新增几千 token，收益主要出现在冷启动的长 Prompt。
- **内存要记账**：ANE 服务端约 130 MiB 在 Metal 之外，必须计入内存 governor 的 host 占用，否则 128K 时可能触发内存压力。

## 6. 验收

- 正确性：GPU 与 ANE 投影输出的相对 RMS 误差 < 1e-3（W8A16-g32 实测 3.4e-4）；`VERIFY_ROWS=all` 下贪心输出和 1.0.1 比较；`qwen4-kernels` 等现有测试通过。
- 速度：8K / 32K 冷 TTFT 各 ABBA 两轮。P1 要求 8K 至少降 5%，否则不进入 P2。（实测见第 9 节：8K −9.8%，过线。）
- 内存：128K 下常驻专家槽数、整机空闲内存、swap 和内存压力，和 1.0.1 对比。
- Decode：每周期 GPU 时间和 1.0.1 一致（ANE 不参与 Decode）。

## 7. 还没确定的

- 端到端收益只是分项推算，P1 做完才有真实数字。
- 重新量化成按行 int8（W8A8）的误差没测，所以 W8A8 暂不采用。
- W16A16 求值失败的原因没查，因为它不在方案里。
- 32K 服务端 TTFT 比 GPU Prefill 多出的约 32 s（3.8 节）没有拆开，ANE 省不掉这一块。

## 8. 原始数据

- `results/ane-probe-m4-20261223.tsv`：探针速度、误差、内存和干扰测试的汇总。
- 探针源码在 splash-fast 分支 `m4-air-ane-probe`（`dev/benchmarks/ane_projection_probe.mm`），只用于分析，不进入发布版。
- `results/plan-a-fast101-ane-p1-abba.tsv`：P1 的 ANE 开关对照（第 9 节）。

## 9. P1 实测（2026-12-23）

### 9.1 实现

- splash-fast 分支 `m4-air-ane-p1`（基于 1.0.1，提交 `f2af0f36`），环境变量 `SPLASH_ANE_GDN=1` 才启用；不设置时所有路径和 1.0.1 相同。
- 30 个 GDN 层的输入投影（12,544 输出 = q/k/v 8192 + z 4096 + beta/alpha 64 + 补齐，3 个 Q8_0 段）在 Prefill 时交给 ANE，W8A16-g32，ANE 乘的是 Q8_0 原样的码和组 scale。GPU 每层：打包 fp16 输入 → 发 shared event → 把下一层权重拷进另一组 IOSurface（和 ANE 并行）→ 等 ANE → 解包成 bf16。13 个函数（512–2048 行，步长 128），不足 512 行的 chunk 留在 GPU。
- 只接整条命令（一个 pass 跑完全部层），所以开启后 Prefill 不再拆层 pass；失败时整条命令在 GPU 上重算，ANE 路径在本次进程内停用。
- 内存：IOSurface 107 MiB，加 ANE 服务约 136 MiB，一起计入引擎内存计划的 Neural Engine 类别（`ane_ffn_bytes` 0 → 245 MiB）。常驻 KV 容量 159,744 → 114,688 tokens。程序首次编译加载 1.06 s。
- `/status` 新增 `ane_gdn`：状态、命令数、求值数、ANE 毫秒、重算次数。

### 9.2 正确性

`ane-projection` 测试（本机 M4 GPU + ANE）全部通过：
- 512 / 677 / 2048 行、3 层、真实 GDN 形状，ANE 输出和 GPU 的 Q8_0 tile、CPU 参考都在 fp16 误差内，补齐列为 0。
- 一条命令里两个 chunk 按层交错，和各自单独跑逐位相同。
- 拒绝单层、LoRA、Q4_K、两种形状。
- 激活超出 fp16 范围时命令判为不可用，ANE 路径停用。（ANE 会把无穷大的 fp16 权重 scale 截成有限值，所以单靠权重里的 inf 触发不了。）

### 9.3 速度

同一个候选二进制，只改 `SPLASH_ANE_GDN`，方案 A 的模型、草稿和参数（128K、24G、nvfp4）。8K/32K 跑了两种顺序抵消漂移：`off → on → on → off`（8K、32K 各 2 轮）和 `on → off → off → on`（8K 3 轮）；每遍清缓存，512 输出，`temperature=0`。128K 只跑 `off → on` 各一次，这个顺序对 ANE 不利（机器越跑越热）。全程热状态 nominal，swap 394–402 MB。

| 项目 | ANE 关 | ANE 开 | 变化 |
|---|---:|---:|---:|
| 8K 冷 TTFT 中位数（各 10 次） | 22.49 s | 20.29 s | **−9.8%**（均值 −12.6%） |
| 8K 冷 TTFT，相邻 off/on 两遍配对 | — | — | −4.2 / −14.4 / −18.1 / −10.9%，平均 −11.9% |
| 8K 冷 TTFT，每遍第一次请求 | 21.34–22.54 s | 20.26–20.65 s | 每次都更快 |
| 32K 冷 TTFT 中位数（各 4 次） | 94.19 s | 88.01 s | −6.6% |
| 128K 冷 TTFT（各 1 次） | 400.04 s | 338.71 s | **−15.3%** |
| 8K 冷 Decode 中位数 | 47.7 | 48.8 tok/s | +2.2% |
| Decode 每 token GPU 时间 | 19.9–22.6 ms | 20.7–22.7 ms | 噪声内相同 |
| 128K Decode 每 token GPU 时间 | 32.63 ms | 28.90 ms | 单次，噪声 |

- ANE 每次求值平均 17.3 ms（并发时），GPU 做同一投影 30.8 ms。8K 实测每次求值省约 8 ms，其余约 5.5 ms 是打包、解包和交接。
- ANE 关的几遍越往后越慢（第一种顺序第 1 遍均值 20.69 s，第 4 遍 23.06 s），ANE 开稳定在 19.4–21.8 s，所以只看第一种顺序前两遍会低估收益（−4.2%）。
- 128K 的 127,576 token 请求在 ANE 开时仍全部常驻（kv_spill 无溢写），常驻 KV 减少 28% 没有影响到这次测试；超过约 112K 的请求会开始溢写到 SSD。
- 8K 热 Decode 中位数 −5.3%，但 ANE 不参与 Decode，每 token GPU 时间不变，看作接受率和请求位置的噪声。

### 9.4 判断

- **P1 过门槛**（8K ≥ 5%），进入 P3。实际收益和预计的 −9% 一致，32K 偏低（注意力占比更大），128K 偏高。
- **还不能转正：** 每条 Prefill 命令只走一个 pass，Decode 期间插入长 Prefill 的调度会和 1.0.1 不同；常驻 KV 少 45,056 tokens；只覆盖 Unsloth UD-Q4_K_M 的 Q8_0 GDN 投影；没做长时间稳定性和输出质量回归。
- **P3 的余量：** GPU 现在每层要等 ANE 17.3 ms。双 chunk 流水线把这段等待藏到另一个 chunk 的 GPU 工作后面，8K 预计再省约 8–10%（推算）；风险是 GPU 和 ANE 同时抢内存带宽（满载实测 GPU 慢 11–13%）和层循环重排。
