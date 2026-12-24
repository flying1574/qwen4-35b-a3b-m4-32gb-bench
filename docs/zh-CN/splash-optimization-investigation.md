# 方案 A / Splash 优化调查记录（2026-12-17）

这是在本机 MacBook Air M4 32GB 上做 profiling 和调优的证据记录。  
重点记录**试过什么、哪些无效、哪些刻意保持不动**。本轮没有保留性能补丁；方案 A 的文件和运行配置未改变。

引擎侧详细记录在 Splash fork 分支 `local/m4-air-tuning`：

- <https://github.com/flying1574/splash/blob/local/m4-air-tuning/docs/local-m4-air.md>
- <https://github.com/flying1574/splash/blob/local/m4-air-tuning/docs/local-m4-decode-profile.md>
- <https://github.com/flying1574/splash/blob/local/m4-air-tuning/docs/local-m4-decode-census.md>

## 1. 测试条件

- 机器：MacBook Air M4、32GB 统一内存、10 核 CPU / 10 核 GPU、无风扇。
- 方案 A：QAT 5.2-bit MLX + Splash 1.8.2 + RadixArk DFlash2、`nvfp4` KV、24GiB 引擎内存预算；长测时用 256K 手动上下文。
- 工具：Splash `/status` 计数器、0.5s 轮询、`sample` 线程栈、本地构建的 `decode-profile --census on`、512 输出 `temperature=0` 请求。
- 本机没有完整 Xcode/Metal System Trace，也没有 GPU 硬件计数器；下面提到的 occupancy 都是估算代理，不是硬件实测。

## 2. 整机 profile（8K / 32K / 64K）

条件：方案 A，每档 1 次冷请求和 1 次热请求，512 输出，4-cycle decode profile。

| 指标 | 8K | 32K | 64K |
|---|---:|---:|---:|
| 冷 TTFT | 19.55 s | 84.80 s | 180.83 s |
| 冷 Decode | 53.9 tok/s | 49.1 tok/s | 52.8 tok/s |
| 热 TTFT / Decode | 0.09 s / 54.3 | 0.24 s / 52.1 | 0.16 s / 41.4 |
| DFlash 接受率（冷/热） | 0.557 / 0.563 | 0.473 / 0.511 | 0.556 / 0.378 |
| Prefill GPU busy（`gpu/wall`） | 99.84% | 99.90% | 99.92% |
| Decode GPU busy（`gpu/wall`） | 100.44% | 100.44% | 100.46% |
| 引擎 CPU（prefill） | 0.08 核 | 0.05 核 | 0.04 核 |
| 引擎 CPU（decode） | 0.94 核 | 0.97 核 | 0.98 核 |
| 服务进程 CPU（decode） | ~0.01 核 | ~0.01 核 | ~0.01 核 |
| Decode `decode_gap_causes` | 全 0 | 全 0 | 全 0 |
| PLE decode 同步 `stage_ms` 合计 | 0.22 s | 0.30 s | 0.33 s |
| 流式专家 decode 读取（冷+热） | 5.22 GB | 6.10 GB | 6.92 GB |
| 专家 decode 命中率 | 99.44% | 99.60% | 99.69% |
| 常驻 footprint | 22.48 GiB | 22.52 GiB | 22.52 GiB |

解读：

- prefill 和 decode 的 GPU 命令执行基本一直是 100% 忙；CPU 提交/调度不是瓶颈。
- `sample` 中引擎主循环大多停在 `poll`，step runner 停在 `MTLSharedEvent` 等待（`iokit_user_client_trap`），只有后台 SSD reader 线程有 `pread`。
- PLE 和流式专家的 SSD 活动能和 GPU 重叠，同步 gap 统计为 0；PLE 不是优先优化对象。
- 64K 热请求那一次接受率只有 0.378，导致 41.4 tok/s；后面多轮复测表明它属于正常运行波动，不是稳定的 64K 断崖。

## 3. 逐 kernel decode census

> 本节是旧 QAT 5.2-bit 模型上的结果。当前方案 A（UD-Q4_K_M + 1.1.1）的 Decode 拆分见 [Splash-fast 第 3.10 节](splash-fast-m4-air.md)。

`decode-profile` 在本地用 CI 编译出的 `splash.metallib`/`host-step.metallib` 构建；`--census on` 在同一个 fused command 内抓一个 cycle 的 dispatch。下表为 census 捕获 cycle 的每 cycle 时间：

| Kernel | 8K | 32K | 64K |
|---|---:|---:|---:|
| `moe_expert_gguf_m8_gate_up` | 9.037 ms | 10.733 ms | 14.003 ms |
| `moe_expert_gguf_m8_down` | 4.471 ms | 5.324 ms | 5.978 ms |
| `moe_expert_load` | 4.644 ms | 11.018 ms | 11.820 ms |
| `gguf_decode_sg_fused_l1` | 8.688 ms | 8.796 ms | 9.465 ms |
| `gguf_decode_sg_af8g64_l1_a_f32`（logits head） | 7.845 ms | 8.160 ms | 8.221 ms |
| `gguf_decode_sg_af8g64_l1_a` | 4.925 ms | 4.924 ms | 5.370 ms |
| `gguf_decode_sg_af6g64_l1_a` | 3.243 ms | 3.243 ms | 3.643 ms |
| `attention_nvfp4_sparse_halves_kv2_g8_vt` | 1.973 ms | 2.200 ms | 3.179 ms |
| `verify_gdn_fused_table16_vh32_f32` | 1.848 ms | 1.957 ms | 2.680 ms |
| 捕获 cycle 总计 | 56.69 ms | 42.74 ms | 64.26 ms |

捕获 decode cycle 的分类占比：

| 分类 | 8K | 32K | 64K |
|---|---:|---:|---:|
| Dense/GGUF linear（不含 fp32 head） | 38.4% | 32.4% | 30.9% |
| fp32 logits head | 14.8% | 12.9% | 11.3% |
| MoE expert GEMM（gate_up + down） | 25.5% | 25.4% | 27.4% |
| MoE expert load | 8.8% | 17.4% | 16.2% |
| Attention/QSA | 4.8% | 4.5% | 5.5% |
| GDN | 3.5% | 3.1% | 3.7% |
| Indexer | 0.5% | 1.2% | 1.6% |
| Draft/DFlash 执行 | 0.4% | 0.4% | 0.4% |
| PLE/ngram | 0.2% | 0.2% | 0.2% |

注意：profile 是新加载后的 4 个计步 cycle，专家缓存状态在计时 cycle 与 census 捕获 cycle 之间可能变化很大（例如 32K 计时中位 168.7ms，而捕获 42.7ms），所以绝对 cycle 时间不能当日常稳定基准。

### 8K Prefill 归因

- Fused prefill：19.56s；逐 dispatch replay：25.72s（约 31% 是 replay/command 开销）。
- 主要 kernel：GGUF prefill `af6g64` 27.1%、MoE `m32_gate_up` 22.1%、`m32_down` 13.8%、expert load 12.0%、稀疏 attention 6.8%。
- 32K/64K fused prefill 分别为 91.07s / 210.21s；为避免重复超长测试，没有对这两档再做 prefill 逐 dispatch 重放。
- 冷 TTFT 的主要杠杆同样是 MoE/prefill 权重带宽，不是 attention。

## 4. 没跑赢默认值的 C++/策略扫描

8K、512 输出、每个配置新起服务做单轮筛选。这台无风扇机器的单轮噪声很大；没有能稳定胜出的配置，因此都没有保留。

| 配置 | 8K 冷 Decode | 8K 热 Decode | 结论 |
|---|---:|---:|---|
| 默认 `--verify-rows auto` | 51.6 tok/s | 61.4 tok/s | 当前最好 |
| `--verify-rows all` | 51.1 | 57.4 | 无收益 |
| 固定 verify rows 4 / 5 / 6 / 7 / 8 | 40.9 / 37.4 / 38.5 / 43.5 / 45.1 | 43.8 / 39.5 / 58.5 / 53.9 / 51.4 | 无收益 |
| DraftSelector shards 2 / 8 / 16 | 57.1 / 44.9 / 38.4 | 58.3 / 42.1 / 40.9 | 默认实际是 2；8/16 更慢 |
| `--max-concurrent-requests 1` | 41.0 | 50.2 | 无收益 |

实验性环境变量入口只存在于实验室分支 `local/m4-air-tuning`，默认关闭，没有采用。

### Logits head 尝试（已回退）

- decode cycle 中 3 次 `gguf_decode_sg_af8g64_l1_a_f32` 分别是：
  - target verify head：8 行，完整词表 248,320（1 次 dispatch）；
  - DFlash draft head：8 行，窄词表 96,064，拆成 2 个 segment（2 次 dispatch）。
- 合计每 cycle 读约 793MB 权重，耗时 7.85–8.22ms（约 100GB/s），已经是带宽型；512 初测的 1.07 倍在 8K 没有复现（7.845 → 7.862ms）。
- staged `m8`/`m16` tile 在小测试上输出 digest 一致，但没有稳定提速；代码已回退，没有保留选择规则。

## 5. DFlash2 接受率复测（32K / 64K，3 轮）

方案 A 保持原有 256K 配置，每轮一次冷请求加一次立即热请求，512 输出，`temperature=0`。

| 尺寸 | 类型 | 每轮接受率 | 均值 | tokens/cycle | Decode tok/s |
|---|---|---:|---:|---:|---:|
| 32K | 冷 | 0.352 / 0.395 / 0.458 | 0.402 | 2.8 / 3.1 / 3.1 | 37.1 / 42.1 / 40.4 |
| 32K | 热 | 0.410 / 0.505 / 0.431 | 0.449 | 2.8 / 3.9 / 2.9 | 38.1 / 51.5 / 39.2 |
| 64K | 冷 | 0.433 / 0.685 / 0.437 | 0.518 | 2.8 / 4.5 / 2.7 | 36.4 / 53.0 / 33.6 |
| 64K | 热 | 0.536 / 0.438 / 0.358 | 0.444 | 3.6 / 2.6 / 2.5 | 46.5 / 34.2 / 31.4 |

- TTFT：32K 冷 92.14–106.42s；64K 冷 220.81–233.36s；热 TTFT 0.20–0.27s。
- 内存压力 11–13%，swap 约 830–838MB。
- 这 12 个请求中接受率与 decode tok/s 的相关系数约 **0.807**。
- 同配置下接受率范围 0.352–0.685、tokens/cycle 2.5–4.5、decode 31.4–53.0 tok/s 都属于样本波动。
- 同一请求的 cold/hot 在 `temperature=0` 下流式输出也不完全一致，说明还涉及数值/调度非确定性或 draft 选择波动，不只是热状态。
- 没有据此改参数。后续若继续查，需要固定 logits/输出比较和逐 cycle draft/缓存跟踪。

## 6. MoE 有效带宽与占用率检查

专家权重为 6-bit affine group64（`af6g64`），按 6.5 stored bits/weight：

- 单个专家 gate+up：1,703,936B；down：851,968B。

用 census 时间与 profile 里的 routed 专家数估算：

| 尺寸 | 每 cycle 不同专家数（routed/40） | gate_up 表观带宽 | down 表观带宽 | load 时间 / 每 cycle 读取 |
|---|---:|---:|---:|---|
| 8K | 760.5 | 143.4 GB/s | 144.9 GB/s | 4.64 ms / 71.3 MiB |
| 32K | 950.8 | 150.9 GB/s | 152.2 GB/s | 11.02 ms / 182.3 MiB |
| 64K | 807.2 | 98.2 GB/s | 115.0 GB/s | 11.82 ms / 68.0 MiB |

这些是粗算，高于标称 120 GB/s 是因为 `routed` 计数口径与缓存/预取重叠可能不完全一致，不能当硬件利用率；但可以看出 MoE GEMM 已经是高带宽型，没有明显的低垂空间。

线程组规模代理（没有硬件 occupancy 计数器）：

- 单 lane verify step，专家 tile rows=8；
- `gate_up` 16 列 threadgroups × 约 19–24 个活跃专家 tile；`down` 32 × tiles；
- 每 threadgroup 64 线程，每层约 300–800 个 threadgroup，每 GPU 核约 30–75 个；
- 网格规模不算过小。真实 occupancy/stall 需要 Metal System Trace 或引擎内时间戳计数器。

`moe_expert_load` 混合了异步 SSD 读取、staging/repack、slot 拷贝和等待；census 捕获时缓存状态不一致，所以 5–16 GB/s 的表观值不是纯 SSD 带宽。它仍是后续做重叠/追踪的候选，但不是已证明的容易收益。

## 7. tokenizers 1.0.0 评估

- Splash 1.8.2 内置 Python3.13：`transformers 5.15.1`、`tokenizers 0.22.2`；`transformers` 元数据限制 `tokenizers>=0.22.0,<=0.23.0`。
- 用真实 Qwen4 `tokenizer.json` 在隔离环境实测（未改 Splash）：

| 输入 | 0.22.2 编码中位 | 1.0.0 编码中位 | Token IDs |
|---|---:|---:|---|
| 8K | 3.81 ms | 0.55 ms | 测试语料一致 |
| 32K | 15.19 ms | 2.19 ms | 测试语料一致 |
| 64K | 31.24 ms | 4.66 ms | 测试语料一致 |

- 512 token decode stream：0.34ms → 0.09ms；加载+编译约 168ms → 298ms。
- Splash `/status` 的 8 个请求总 tokenization 仅 72.47ms（平均约 9ms，所有 bucket <50ms），tokenizer cache 7 命中 /1 未命中，复用 115,572 token。
- 端到端 TTFT 预计只影响约 0.015–0.017%；decode 服务进程 CPU 约 0.01 核。v1 需要 `Tokenizer.compile()` 和绑定 `DecodeStream` 的新 API，Splash server 仍是旧 API；未接入。

## 8. 来自 X 帖子 / Lean 的记录

- X 帖子约 1.9× 是在 M3 36GB 上，和本机不是同一设备；本机方案 A 8K 实测基线约 50 tok/s。
- 可借鉴的是方法：先 profile；融合只保持同运算顺序；为索引/布局/验证行/投机回滚写明确不变量；真正重写 kernel 时再形式化/验证。
- 本机目前只有 Command Line Tools（无完整 Xcode/Metal 编译器）。fork 的 CI 工作流用 GitHub 托管的 Intel macOS runner 已成功编译 metallib；引擎 C++ 和本地链接可用 CLT；改 `.metal` 只能走这个 CI 闭环。
- 本轮没有保留 kernel 重写，因此没有新增 Lean 证明对象。

## 9. 处理结论

- **没有保留性能补丁。** 方案 A 模型、缓存、脚本、配置均未变；测试后服务已停止。
- Splash fork 分支 `local/m4-air-tuning` 仅作为实验记录（profile 文档、默认关闭的实验开关、benchmark `--attribute-prefill off` 辅助、CI 工作流）。记录发布后本地 checkout 与临时日志已删除。
- 若以后继续，按优先级：
  1. 查 DFlash2 接受率/非确定性（观察到的最大波动源，稳定后理论可回收约 20–30%，但根因未知）；
  2. 增加真实 GPU 时间戳/计数器，再评估 MoE gate_up/down 与 expert-load 重叠；
  3. 单独优化长上下文冷 prefill（MoE m32/prefill），主要改善 TTFT；
  4. logits head 已带宽饱和，不再碰；tokenizers1.0.0 不接入；换引擎的已有测试全部更慢。
