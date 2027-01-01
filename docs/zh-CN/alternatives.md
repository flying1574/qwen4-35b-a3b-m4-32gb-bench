# 本机实测过的其他方案

> English: [Alternatives](../en/alternatives.md)

除非特别说明，全部使用 512 输出 token、相同的 24 GiB 服务预算。“运行内存”指服务占用，不是设备存储。以下方案在本机都没有整体超过方案 A；数字保留下来，避免其他人重复踩坑。

## 1. 旧方案 B（已删除）：mlx-community 4-bit + Splash + DFlash2

- 模型：<https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit>
- 引擎：Splash 1.8.0、`nvfp4` KV、RadixArk DFlash2、128K 上下文。
- 服务内存约 21.1 GiB。全层统一 4-bit PTQ，没有 6-bit 敏感层保护，仓库还裁掉了 MTP head。

| 输入 | 冷 TTFT | 冷 Prefill | 冷 Decode | 热 TTFT | 热 Decode | 接受率 |
|---|---:|---:|---:|---:|---:|---:|
| 8K（两次） | 23.4 / 29.1 s | 356 / 286 tok/s | **36.2 / 32.9** | 0.11 s | **38.3 / 30.1** | 0.27–0.32 |
| 16K | 65.2 s | 254 tok/s | **34.3** | 0.2 s | 32.2 | 0.324 |
| 32K（单样本） | 142 s | — | 26.5 | — | — | — |

结论：8K 已经更慢，16K 明显更慢（Decode −17%、Prefill −20%、TTFT +25%）。DFlash2 接受率只有 0.27–0.32，而方案 A 是 0.42–0.65，权重读取更少的优势被完全抵消。测试后已删除模型。

## 2. 方案 C：ISTA IQ3_XXS + llama.cpp Metal + 原生 MTP

- 模型与 PLE：<https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>
- 引擎：带 Qwen4 支持的 llama.cpp master，Metal，64K 上下文，`--spec-type draft-mtp --spec-draft-n-max 2`、`ngl 99`。
- 服务内存：**RSS 17.6 GiB**（方案 A 约 23.7 GiB），系统空闲约 40%，Swap 约 0.8 GB。

| 输入 | TTFT | Prefill | Decode | MTP 接受率 |
|---|---:|---:|---:|---:|
| 8K | 37.4 s | 223 tok/s | **27.5 tok/s** | 0.59 |
| 16K | 87.4 s | 189 tok/s | **24.7 tok/s** | 0.72 |
| 短请求，关闭 thinking | — | 93–144 tok/s | ~30 tok/s | 0.79–0.80 |

根因：llama.cpp 日志报 `Flash Attention over K/V rows not supported`，部分层的 Qwen Sparse Attention 被分到 CPU（`n_threads=4`），因为这个构建还没有 Metal QSA kernel。MTP 本身很好（最高 0.80 接受率），但补不回 CPU 注意力的损失。质量：关闭 thinking 后 IAM JSON 合法、工具调用正常；默认 smoke 失败是因为 thinking 吃光了 800 token 预算。

结论：不替换 A，Decode 只有 A 的 55–65%。如果 llama.cpp 后续补上 Metal QSA，可再观察。

## 3. 方案 G：Sushi 1.9.3 + Qwen4-35B-A3B-Sushi-STQ-3bpw

- 引擎：Sushi 1.9.3（`--no-vision --kv-quant 8 --qwen-gdn 16`）。
- 模型：`Qwen4-35B-A3B-Sushi-STQ-3bpw`（约 54 GB 包）；原始权重链接未保留，文件已删除。
- Footprint 约 16 GiB，预算 25.6 GiB。

| 输入 | 冷 TTFT | 冷 Decode | 热 TTFT | 热 Decode | 方案 A 冷/热 |
|---|---:|---:|---:|---:|---:|
| 8K（两次启动） | 28.6 / 38.6 s | 32.3 / 27.0 | 0.42 / 0.62 s | 31.9 / 24.8 | 46.4 / 45.6 |
| 16K | 90.4 s | 21.2 | 0.69 s | 24.8 | 41.5 / 45.2 |
| 32K | 186.8 s | 25.3 | 0.92 s | 24.9 | 37.2 / 38.9 |

Prefill 177–291 tok/s（方案 A 294–384）。热 TTFT 慢 3–6 倍，Swap 升到约 1.1 GB。质量：2,000 token 预算下 IAM JSON 合法，但用了 1,537 个 reasoning token、耗时 65 s；工具调用需要 3,000 token 预算或 `reasoning_effort: none`（后者 4 s、0 reasoning）。

结论：速度、内存行为和响应时间都更差；已删除。

## 4. 方案 L1：Swift Qwen4 MLX 4-bit（转换后给 Splash 用）

- 模型：`Swift Qwen4 MLX 4-bit`（约 33 GB），affine 4-bit / group 64，但 scales/biases 是 F16；Splash 1.8 要求 BF16。
- 原始权重链接未保留，两个转换副本均已删除。
- 转换链路（可复用）：
  1. 只把 `.scales` / `.biases` 从 F16 转 BF16（round-to-nearest-even），packed U32 4-bit 权重不动。审计到 894 个 affine 模块、1,788 个 F16 张量、6 个分片。
  2. 把 31 个 `linear_attn.conv1d.weight` 的头部从 `[C,1,K]` 改成 `[C,K,1]`；数据顺序相同，只改头。
  3. 之后 Splash 1.8 能加载（128K、int8 KV、RadixArk 草稿）。
- 速度：8K 冷 41.7 / 37.7，热 41.0 / 35.4；16K 冷 29.7；32K 冷 29.6。DFlash 接受率只有 **0.23–0.30**，因为草稿分布与这个蒸馏模型不匹配。

质量/行为：默认 thinking 下，2,000 token 的 IAM 任务全是 reasoning、没有答案；`reasoning_effort: none` 时 330 token 输出合法 IAM JSON、62.7 tok/s。工具调用正常。

结论：转换链路成立，但默认行为与速度都不如 A。若继续，先测“关闭 thinking + 匹配该模型的草稿”。

## 5. 方案 A 换 Inco DFlash2 草稿

- 草稿：Inco DFlash2，753 MiB；ModelScope 镜像 <https://www.modelscope.cn/models/incoai/Qwen4-35B-A3B-DFlash2>。
- 其余与方案 A 完全一致（128K、nvfp4、512 输出）。

| 草稿 | 8K 冷 Decode | 8K 热 Decode | 64K 冷 Decode | 接受率 |
|---|---:|---:|---:|---:|
| RadixArk（默认） | **50.8** | **57.9** | **42.8** | 0.55 |
| Inco | 41.9 | 49.4 | 31.4 | 0.39–0.43 |

结论：8K 和 64K 都更慢。官方“+16.5%”是引擎 + 草稿一起变化的结果，不是这个草稿单独的收益。草稿已删除。

### Splash 1.8.2 复测（2026-12-17）

用已安装的 **Splash 1.8.2**，在 128K 上下文、24G 预算、`nvfp4` KV、512 输出、每个尺寸 3 轮、各自独立临时持久缓存的条件下，重新对比相同的 `incoai/Qwen4-35B-A3B-DFlash2` 草稿与保留的 RadixArk 草稿。模型文件与 HF LFS SHA256 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1` 一致（790,326,328 字节）。

| 草稿 | 8K 冷 Decode | 8K 热 Decode | 64K 冷 Decode | 64K 热 Decode | 接受率 8K 冷/热 | 64K 冷/热 | 冷 TTFT 8K / 64K |
|---|---:|---:|---:|---:|---:|---:|---:|
| RadixArk | 57.2（55.4） | 49.8（51.2） | 41.5（40.1） | 35.8（36.0） | 0.553 / 0.514 | 0.474 / 0.421 | 22.2 / 229.5 s |
| Inco | 40.2（39.9） | 44.0（43.9） | 35.4（34.5） | 37.7（36.0） | 0.462 / 0.543 | 0.450 / 0.459 | 27.8 / 251.0 s |

表中为中位数（括号为均值）。原始数据：`results/plan-a-radixark-1.8.2-128k.tsv`、`results/plan-a-inco-dflash2-1.8.2-128k.tsv`。

1.8.2 下的结论：差距仍然存在，但比之前单轮表小。Inco 在 8K 冷启动约慢 30%、8K 热约慢 12%、64K 冷约慢 15%；64K 热均值持平（36.0 vs 36.0 tok/s）。与旧总结不同，这组样本中 Inco 的接受率并非全面更低——8K 热和 64K 热的均值反而更高——但 decode 仍没有更快，说明除了接受率，还有草稿/prefill 开销以及热状态/测试顺序影响（先跑 RadixArk，后跑 Inco，结束时均处于 thermal `fair`）。结论仍为 No-Go；临时 Inco 草稿与缓存已删除。

## 6. Strata 0.2.30 — Qwen4 Compact（Mac Metal，已实测，No-Go）

- 权重：<https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata>（公开）；Terminal 0.2.29 / Control 0.1.77 / 引擎 **0.1.77 metal**（`strata-q4-lite`）。
- 当前 Strata 仓库确实提供 macOS arm64 Metal 引擎，支持 Qwen4 `.strata` 形状；之前只是候选，因为没有可审计的 Mac runtime。
- 本机 32GB 的安装计划：**Compact**，下载 23.4 GB（Compact 11GB + PLE-Q4 11.5GB + MTP 0.36GB），128K 上下文，关闭图片。Balanced 34.5GB，会提示 “may run slower”。
- 模型约 15 秒加载；PLE 开启，剩余 VRAM 8.9GB，但 Control 对 10,240 个专家只传了 **`--expert-cache 64`**，只有 64 个专家常驻。

关闭 MTP 后实测（MTP 开启时 8K 立即崩溃）：

| 输入 | 冷 Prompt | 冷 Decode | 热 Prompt | 热 Decode |
|---|---:|---:|---:|---:|
| 2K | 57.0 s / **38.3 tok/s** | **17.6 tok/s** | 0.105 s（命中 2,180） | **17.6 tok/s** |
| 8K | **没有有效结果** | — | — | — |

- MTP 开启：8K 请求在 position 38 触发 `SIGABRT`。
- MTP 关闭：8K 读到 position 2,694 后 60 秒无进展，被 Strata watchdog 杀掉（`reading the prompt, from token 0`，verify window layer step 1）。
- 2K 下方案 A 的 Prefill 快约 8 倍、Decode 快约 2.5 倍；8K 完全不可用。

结论：**No-Go**。64 个专家槽解释了部分 17.6 tok/s 的 Decode，但 8K 卡死发生在 Qwen4 Metal prompt 路径，和 MTP 无关。28GB 的模型/引擎已删除，只保留方案 A。等 Strata 修复 Qwen4 Metal prompt 路径或提供合理的专家缓存大小后再看。

### 6.1 2026-12-17 复测 — Strata 0.2.33 + Compact v3 + MTP（仍 No-Go）

- 已安装官方最新 Strata Terminal **0.2.33**（build 0.1.83），并下载 Qwen4 的形状引擎 `components/shapes/q4_lite/engine/0.1.83-macos-arm64-metal/strata`（日志版本 `0.1.83-metal`）。
- 模型：Qwen4-35B-A3B **Compact v3** `.strata`（15,262,613,504 bytes）+ PLE-Q4（约 11.52GB）+ MTP sidecar（375,226,368 bytes）+ Vision（852MB）；下载/转换后模型目录约 27GB。
- 启动参数：`--family qwen4-35b-a3b --model Compact --context 128k --vision off --loop off --effort off --parallel 1 --drafting mtp --access local --port 18811`；引擎参数为 `--pack ... --native ... --native-dense-gguf ... --ple-gguf ... --expert-profile ... --expert-cache 64 --mmap-experts --prefill auto --spec 2 --max-context 131072`。
- 实际启动日志：`Drafting: MTP (DFlash2 is for Qwen3.8-Flash-Next only)`；`metrics.engine.drafting = mtp`。也就是说当前 Strata 0.2.33 的 Qwen4 Mac 路线**不能测试 DFlash2**，只能测 MTP。
- 引擎日志：`kv = fp16`，`expert_slots = 64`，`mmap-experts`，PLE-Q4 流式；权重加载约 17.9 秒，模型加载完成后服务正常响应。
- 说明：Strata 的 SSE JSON 冒号后有空格，仓库标准 `bench-daily.sh` 的 `"(content|reasoning_content)":"` 正则无法正确取首字，因此本轮 TTFT 由直接 SSE 解析（2K）或引擎日志（8K）记录，**不采用**那两行错误 TSV。

| 输入 | 类型 | TTFT | Prefill | Decode | 接受率 | 方案 A 对照 |
|---|---|---:|---:|---:|---:|---|
| 2K | 冷 | **48.934 s** | 48.0 tok/s | **29.93 tok/s** | 222/291 = 0.763 | 方案 A 中位 TTFT 5.69 s / Decode 47.4 tok/s |
| 2K | 热 | **0.144 s** | 50.6 tok/s | **30.07 tok/s** | 222/289 = 0.768 | 方案 A 中位 0.10 s / 43.9 tok/s |
| 8K | 冷 | **200.095 s**（Prompt 读入） | 41.61 tok/s | **28.80 tok/s** | 226/298 = 0.758 | 方案 A 中位 TTFT 22.29 s / Decode 49.6 tok/s |
| 8K | 热 | **0.110 s** | 45.6 tok/s（仅 5 token） | **29.10 tok/s** | 225/296 = 0.760 | 方案 A 中位 0.10 s / Decode 51.3 tok/s |

- 旧版 0.2.30 的 8K `SIGABRT`/卡死在新版确实不再复现：8K 请求能完成，但冷 Prompt 读入约 **200 秒**，总耗时约 218 秒；Decode 约 28–30 tok/s。
- 2K 冷 TTFT 约 49 秒，是方案 A 的约 **8.6×**；8K 冷 Prompt 约 200 秒，是方案 A 8K 中位 TTFT 的约 **9×**。热 Decode 也只有方案 A 的约 55–60%。
- 系统空闲内存约 23%，swap 约 1045MB；`vram_free_mib` 1515 MiB，无旧版崩溃，但速度明显不达标。
- 由于 2K/8K 已足够判定 No-Go，按既有“16K 不行就不测 32K”的策略提前停止，**未继续 16K/32K 和功能烟测**。
- 现象解释：当前路径的 prompt 通过 mmap 专家/older expert-attention prompt chain，只有 64 个专家在 GPU 槽，Prefill 吞吐约 41–48 tok/s，远低于 Splash Plan A 的 300+ tok/s；MTP 接受率约 0.76，但 Decode 仍只有约 29–30 tok/s。

结论：**仍为 No-Go**。Strata 0.2.32+ 的新版 Metal 路径修掉了旧版 8K 卡死/崩溃，但 2K/8K 的冷 Prefill 和 Decode 都显著慢于方案 A，且 Qwen4 Mac 当前只能走 MTP，不能测试 DFlash2。测试服务已停止，Strata 安装（CLI、引擎、配置）和约 32GB 模型文件已删除，只保留方案 A。原始结果：`results/strata-0.2.33-compact-mtp-128k.tsv`。

## 7. oMLX 0.8.6rc2 — Qwen4 oQ4e（Mac 原生引擎，已实测，No-Go）

- 发布：<https://github.com/jundot/omlx/releases/tag/v0.8.6rc2>；模型：<https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp>（下载 35.2GB）。
- 使用 rc2 的 app/CLI **原生引擎**（不是 Splash 后端），25GB 内存上限，强制 PLE SSD 卸载，分别测 MTP 和 DFlash2。
- oQ4e：完整模型 34.44GB，实际加载 20.86GB。oMLX 日志明确写出：`Qwen4-Exp PLE forced to SSD ... Decode will be roughly 2.5x slower than a resident load.`

| 8K 模式 | Prefill | Decode | TTFT |
|---|---:|---:|---:|
| oQ4e + Lightning MTP | 257 tok/s | **20.5 tok/s** | 32.3 s |
| oQ4e + DFlash2 | — | **16.4 tok/s**（热前缀） | 4.4 s（命中 8,312） |
| 方案 A（QAT 5.2bit） | **327 tok/s** | **46.4 tok/s** | **25.4 s** |

- 这次 base M4 上 DFlash2 反而比 Lightning MTP 慢；rc2 的“最多 +16%”是 M2 Max 数据，补不上 PLE 走 SSD 的损失。
- **oQ3h** 为 28.86GiB 总大小 / 去掉 n-gram 16.94GiB，KL 0.092，oQ4e 是 0.073。它只多约 4GiB 余量，而 11.9GiB 的 PLE 仍放不进 25GB 预算，还是 SSD 流式；oQ4e 失败后没有再下载 oQ3h。

结论：**No-Go**。oQ4e 是质量优先下正确的测试选择，但 8K 只有 20.5 tok/s，约为方案 A 的 44%。33GB 模型和 oMLX 已删除，只保留方案 A。等 oMLX 能让 32GB 上的 Qwen4 PLE 常驻，或解决 SSD PLE 的 Decode 速度后再看。

## 8. Qwegn 0.53.0 — QAT QWP_4 + DFlash2（Apple Silicon 原生，已实测，No-Go）

- 引擎：Qwegn 0.53.0 macOS arm64（<https://github.com/qwegnai/qwegn/releases/tag/v0.53.0>），`qwg serve`。
- 模型：<https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP_4>（`20.73 GiB` `model.qwp` + `10.90 GiB` `ngram.bin`，共 `31.6 GiB`）；DFlash2 草稿：<https://huggingface.co/qwegnai/Qwen4-35B-A3B-DFlash2-QWP_4>（`401.73 MiB`）。
- 服务参数：`--context-tokens 131072 --kv-mode q4 --stream-ngrams --no-load-vision --memory-policy safe --max-concurrent-sessions 1 --warm-cache-limit 1 --ssd-cache-limit 8 --mtp-backend dflash2 --dflash-window 6 --mtp-drafts 7 --temperature 0 --no-thinking`。
- Qwegn 日志报告工作集预算 `24.96 GB`；PLE 通过 SSD 流式读取，上下文容量 128K。
- 前缀缓存：`qwg serve` 拒绝 `--prefix-cache`（`not honoured by qwg serve; qwg run honours it`）。实际需用 `--warm-cache-limit 1 --ssd-cache-limit 8` 才能命中；不设置时 `cached_tokens` 一直为 0，热请求仍会重新 prefill。

| 任务 | 冷 TTFT | 热 TTFT | Decode | 说明 |
|---|---:|---:|---:|---|
| 约 50K 构建日志 + 工具调用（49,915 prompt，25 输出） | **250.7 s** | **0.96 s**（命中 49,915） | 约 29.8 tok/s | Qwegn 日志：`dflash2=18/27`，`mean=3.57 tok/rnd` |
| 8K 构建日志（15,767 prompt，1 输出） | **71.3 s**（prefill 约 221 tok/s） | **0.16 s**（命中 15,767） | — | 原样重放同一请求 |
| 代码生成（99 prompt，177 输出） | 0.84 s | — | **32.2 tok/s** | 生成的 3 个 unittest 通过 |
| 工具 + IAM/SCP 烟测 | — | — | — | 4/4 PASS；`get_weather` 参数正确 |

方案 A 基线：8K Decode 39.8–46.4 tok/s；50K 冷 Prefill 约 2.5 分钟；48K/49K 前缀命中 TTFT 1.2–2.9 s，Decode 35–57 tok/s。Qwegn 的 50K 热缓存更快，但冷 Prefill 和 Decode 在这台 M4 Air 上更慢。Qwegn 模型卡上的 M5 Max 数据（301–433 tok/s DFlash2）不能套到这台 10 核 M4 Air + 32GB 上。

结论：**No-Go**。Qwegn CLI、模型、草稿和缓存均已删除，只保留方案 A。等 Qwegn 改善 M4/32GB 流式读取或出现能常驻内存的配置后再看。

## 9. 方案 A 上的 Pi-Agent v4.0 LoRA — Splash 运行时 `--lora`（已实测，No-Go）

- 适配器：<https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA> — PEFT `adapter_config.json` + `adapter_model.safetensors`（下载 `162 MiB`；310 个适配模块、620 个 A/B 张量，rank 32、alpha 64）。Splash 1.8.1 的 `serve ... --lora DIR` 已将其载入准备后的模型（存在 `lora/` 目录），所以这是针对方案 A QAT 5.2-bit MLX 的真实运行时 LoRA 测试，不是 GGUF/llama.cpp 路线；不需要 `108 MiB` 的 GGUF LoRA。
- 配置：方案 A + RadixArk DFlash2，`--max-memory 24G`、`--max-context 256K`、`nvfp4` KV（测试时正在运行的配置）。
- 方法：两个配置连续各跑一轮；`bench-daily.sh` 测 8K/16K（512 输出），`bench-agent.sh` 测 50K 工具任务、代码生成和工具/IAM/SCP 烟测。单轮无风扇噪声 ±20–40%，但下面的 Prefill/Decode 退化方向一致。

| 测试 | 无 LoRA | + Pi-Agent v4.0 LoRA | 变化 |
|---|---:|---:|---:|
| 8K 冷 TTFT | 23.51 s | 36.72 s | +56% |
| 8K 冷 Prefill | 354 tok/s | 227 tok/s | −36% |
| 8K 冷 Decode | 47.6 tok/s | 31.2 tok/s | −34% |
| 8K 热 Decode | 50.0 tok/s | 37.2 tok/s | −26% |
| 16K 冷 TTFT | 50.82 s | 101.25 s | +99% |
| 16K 冷 Prefill | 325 tok/s | 163 tok/s | −50% |
| 16K 冷 Decode | 35.6 tok/s | 30.2 tok/s | −15% |
| 16K 热 Decode | 32.0 tok/s | 30.5 tok/s | −5% |
| 50K 工具任务 冷 TTFT | 234.36 s | 316.29 s | +35% |
| 50K 工具任务 冷 Decode | 31.4 tok/s | 20.9 tok/s | −33% |
| 50K 工具任务 热 TTFT | 0.38 s | 0.44 s | +16% |
| 代码生成 Decode | 48.3 tok/s | 46.1 tok/s | −5% |
| DFlash2 接受率（8K 冷 / 热） | 0.663 / 0.650 | 0.360 / 0.569 | 更低 |

- 质量烟测：两边 `get_weather` 工具调用参数都正确；工具结果回填和 SCP JSON 都通过；IAM 最小权限 JSON 两边都失败（各 3/4 PASS）。代码生成内置检查在单样本中从无 LoRA 的 FAIL 变为有 LoRA 的 PASS，但不能据此认定普遍质量提升。
- 内存：pressure 8–11%，swap 约 2.0–2.27 GiB，没有 OOM；代价是速度。
- 原因：Pi-Agent 的 310 个适配模块包含 `mlp.shared_expert.*`；Splash 的 LoRA 路径会把适配后的共享专家放到 GPU 单独执行，可能增加每 token 工作量。适配器确实加载成功；这是推理开销，不是格式失败。
- 结论：**No-Go**。适配器、准备后的模型目录、KV 缓存和临时文件均已删除；方案 A 已恢复为无 LoRA 的 256K 配置。若重新考虑 Pi-Agent，应走独立的 GGUF + llama.cpp 路线和独立质量评测，而不是在 256K 的方案 A 上常驻运行时 LoRA。

### 9.1 harness-hub `pi-adapted` / `omp-adapted-xhigh-preview` LoRA（2026-12-19/21；omp-preview 为可选开关，默认不变）

- 适配器：[`harness-hub/Qwen4-35B-A3B-pi-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) 与 [`harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview)。两者都是 26.26 MB 的 PEFT 适配器：rank 32、alpha 64、F32，只改 10 个 full-attention 层的 `q/k/v/o_proj`，不碰 MoE 专家和共享专家。官方在 pi 1.8.0 harness 里用 AsyncGRPO 训练；BF16 + vLLM 评测中准确率在噪声内持平，输出 token 少 9%–33%。
- 与第 9 节的区别：Pi-Agent v4.0 改了 310 个模块（含共享专家），每 token 开销很大；这两个只改 attention，开销小得多。
- 运行时：splash-fast `1.8.2-m4air.3`/`.4` 的 `serve --lora DIR` 直接加载，`/status` 的模型布局哈希随适配器改变，确认已生效。

**第一轮（2026-12-19，`m4air.3`，单次 API 请求，`reasoning_effort=xhigh`，temperature 0）**

| 自然结束任务 | 无 LoRA | `pi-adapted` | `omp-preview` |
|---|---:|---:|---:|
| 工具调用 `list_s3_objects` | 95 tok / 2.9 s | 82 tok / 3.0 s | 95 tok / 3.4 s |
| Go 并发 bug 解释+修复 | 1,694 tok / 33.1 s | 1,250 tok / 27.7 s | 1,218 tok / 30.3 s |
| IAM 最小权限 JSON | 316 tok / 6.0 s | 267 tok / 5.6 s | 297 tok / 6.5 s |

三边结果都正确。固定 512 输出时，同热态 `fair` 的 64K 对比 pi Prefill/Decode 约 −11%，omp-preview Decode −34%、每轮验证接受 token 从 3.3 降到 2.7；8K/32K 被热降频干扰，无法拆出准确开销。

**第二轮（2026-12-21，`m4air.4`，真实 omp agent 任务）**

用 omp 19.8.6 非交互模式（隔离 profile、`--thinking xhigh`，工具 `read,edit,write,bash,grep`）连接独立端口 18821，每个任务在新目录跑，成功以 fixture 的 `unittest` 通过且测试文件未被改动为准。三个任务：修分页 off-by-one、按 docstring 实现 TTL+LRU 缓存、按说明写 S3 只读 IAM 策略并自测。顺序 `base → pi → pi → base`，每轮新起服务和新缓存；128K、24G、nvfp4、RadixArk DFlash2；全程 `thermal_state=nominal`。

| 任务（每轮均值） | 无 LoRA 墙钟 / 输出 token | `pi-adapted` 墙钟 / 输出 token | 变化 |
|---|---:|---:|---:|
| 分页修复 | 32.2 s / 615 | 36.9 s / 842 | +15% / +37% |
| TTL+LRU 缓存 | 75.5 s / 3,578 | 95.2 s / 5,009 | +26% / +40% |
| IAM 策略 | 33.6 s / 1,790 | 22.2 s / 1,021 | −34% / −43% |
| **合计** | **141.3 s / 5,982** | **154.4 s / 6,872** | **+9% / +15%** |

- 成功率两边都是 6/6，测试文件都没被改。
- 按输出 token 加权的 Decode：56.0 vs 56.1 tok/s，每轮验证接受 token 3.67 vs 3.71。**在 omp 的短上下文（约 5–10K）agent 任务里，pi LoRA 没有可测的速度开销。**
- 但它没有省 token：3 个任务里只有 IAM 一项更省；TTL 缓存的 pi 第 2 轮输出 6,175 token，比其他三轮（3,497–3,843）多 60%–75%，是方差最大的一组。每个任务只有 2 轮，单任务方向不可靠；合计 +15% 输出、+9% 墙钟。

`pi-adapted` 的结论：**不替换方案 A 默认**。官方"省 9%–33% token"来自 pi harness 与 BF16 权重，在 omp 任务和 QAT 5.2-bit 上没有复现；速度开销在短上下文可以忽略，所以它不是负担，只是没有收益。两个适配器保存在本机 `models/lora/`（在本仓库之外，不随仓库发布），原始数据：`results/plan-a-lora-harness-hub-ab.tsv`、`results/plan-a-lora-harness-hub-natural.json`、`results/plan-a-lora-pi-omp-ab.tsv`。

**第三轮（2026-12-21，`m4air.4`，`omp-adapted-xhigh-preview` 跑真实 omp 任务）**

任务、omp 配置和成功标准与第二轮相同，顺序 `base → omp → omp → base`。无 LoRA 一列合并了本轮和第二轮各 2 轮（配置相同，共 4 轮），用来压低方差。本轮最后两个任务结束时 `thermal_state` 为 `fair`，其余为 `nominal`。

| 任务（每轮均值） | 无 LoRA（4 轮）墙钟 / 输出 token | `omp-preview`（2 轮） | 变化 |
|---|---:|---:|---:|
| 分页修复 | 33.9 s / 700 | 32.9 s / 656 | −3% / −6% |
| TTL+LRU 缓存 | 86.4 s / 4,128 | 42.2 s / 2,076 | −51% / −50% |
| IAM 策略 | 37.0 s / 1,902 | 24.4 s / 1,076 | −34% / −43% |
| **合计** | **157.2 s / 6,730** | **99.5 s / 3,808** | **−37% / −43%** |

- 成功 6/6，测试文件都没被改。
- 按输出 token 加权的 Decode：54.5 vs 56.5 tok/s，每轮验证接受 token 3.57 vs 3.83，短上下文下没有速度开销。
- 各任务的稳定性：IAM 最稳，omp 两轮 1,301 / 850 都低于无 LoRA 4 轮的最小值 1,776；TTL 缓存的无 LoRA 4 轮在 2,991–6,364 之间，omp 两轮是 3,004 / 1,149；分页没有差别。
- 只和单次无 LoRA 比：对本轮是墙钟 −43%、token −49%，对第二轮是 −30% / −36%，方向一致。官方预览版在 omp 下宣称省 54%–57% token、36%–52% 墙钟，本机 token 节省低于宣称，墙钟落在区间内。

**第四轮（2026-12-21，`m4air.4`，`omp-preview` 64K/128K 长上下文）**

固定 512 输出，`reasoning_effort=xhigh`，temperature 0，`--max-context 256K`、24G、nvfp4、RadixArk DFlash2；prompt 为 71,555 / 142,876 token 的随机服务日志。每个长度 3 个请求：cold（全新前缀）、hot（同一请求重发）、needle（同前缀换问题，要求取出埋在 25% 和 75% 深度的两个值）。顺序 `base → omp → omp → base`，每轮新起服务和新缓存，每个冷请求前先等 `thermal_state` 回到 `nominal`（最多 7 分钟）。

| 场景 | base | omp-preview（2 轮均值） | 变化 |
|---|---:|---:|---:|
| 64K 冷 TTFT / Prefill / Decode | 217.9 s / 328 / 38.9 | 211.8 s / 338 / 39.0 | −2.8% / +3% / +0.3% |
| 128K 冷 TTFT / Prefill / Decode | 436.5 s / 327 / 42.6 | 433.1 s / 330 / 41.1 | −0.8% / +1% / −3.5% |
| 64K 热 Decode（起点 `fair`） | 42.4 | 41.8 | −1.4% |
| 128K 热 Decode（起点 `fair`） | 42.8 | 41.2 | −3.6% |
| 每轮验证接受 token（冷+热） | 3.27–3.35 | 3.20–3.25 | 基本相同 |

冷请求的 base 列取 base 第 2 轮；热请求只比起点同为 `fair` 的轮次。

- base 第 1 轮是在机器最凉时跑的：冷请求前不用等，64K 冷请求 188.8 s / 47.8 tok/s。其余 3 轮的冷请求前都要等约 30 s 才回到 `nominal`，结束时都升到 `fair`。直接取 4 轮平均，Decode 差距会被放大到 −8% ~ −15%，这部分来自热状态差异，不是 LoRA。
- 第一轮在 64K 看到的 omp-preview Decode −34% 主要也是热降频：本轮 base 自己从第 1 轮到第 2 轮，64K 冷 Decode 就从 47.8 降到 38.9。
- needle 8/8 全部答对，LoRA 没有损坏长程检索。
- 内存：两边 `memory_pressure` 都是 `warning`，swap 都是 650.94M。
- 128K needle 的 TTFT 为 414–465 s，等于一次冷 Prefill：KV 前缀能对上，但 Splash 只在请求边界保存 state，换问题后接不上。两边相同，不影响对比。
- 同热态对比每组只有 1–2 个样本，1%–4% 的差距在噪声内。

`omp-preview` 的结论：在 omp 真实任务上省约 43% 输出 token、37% 墙钟，长上下文速度开销在 0–4% 以内，检索不受损。作为**可选开关**提供，默认仍关闭：`SPLASH_LORA=omp ./scripts/start-plan-a.sh`。不设为默认的原因：每个任务只有 2 轮且 TTL 方差大；它是预览版，作者还可能更新；加载 LoRA 后模型布局哈希改变，原前缀缓存不能复用。脚本因此为 LoRA 使用独立缓存目录 `cache/splash-lora-<名称>`，无 LoRA 的缓存保持不动，但开启后第一个长会话需要冷 Prefill（128K 约 7 分钟）。原始数据：`results/plan-a-lora-omp-preview-omp-ab.tsv`、`results/plan-a-lora-omp-preview-long-ab.tsv`。

## 10. OXIL 0.1.7 加载方案 A 的 QAT 5.2-bit + RadixArk DFlash2（已实测，No-Go）

- 引擎：官方 OXIL v0.1.7 arm64 发布包，直接加载现有 `models/qat-5.2bit` 与 `models/dflash2-radixark`，没有下载新模型。Homebrew tap 公式校验和过期，因此安装前同时核对 GitHub Release API digest 与官方 `.sha256`。
- 命令：`oxil-server --model-dir models/qat-5.2bit --dflash-dir models/dflash2-radixark --port 18801 --host 127.0.0.1 --memory-ceiling-gib 24 --kv-quant tq4 --ple-offload mmap --vision off --no-mtp`。
- 加载：识别为 `qwen4_moe` 及 786 个量化 override；`dflash_loaded=true`、`mtp_loaded=false`；上下文上限 1,048,576；启动 12–17 秒；空闲 footprint 约 21.9 GiB。
- 口径：512 输出、`temperature=0`、`reasoning_effort=high`，每轮生成全新的日志语料（避免 OXIL HYPIC suffix/chunk cache 复用上一轮冷请求），每个尺寸单轮；8K/32K 已显示明显落后，因此未单独跑 16K。
- 结果（方案 A 列为 1.8.2 的 8K–64K 中位数；128K 为历史 320 输出单样本，口径不完全相同）：

| 输入 | 冷 TTFT | 冷 Prefill | 冷 Decode | 热 TTFT / Decode | 接受率 冷/热 | 方案 A 冷 TTFT / Decode |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 27.76 s | 300 tok/s | 24.0 tok/s | 0.21 s / 24.2 tok/s | 0.366 / 0.323 | 22.29 s / 49.6 tok/s |
| 32K | 139.71 s | 236 tok/s | 20.7 tok/s | 0.36 s / 22.0 tok/s | 0.281 / 0.399 | 121.69 s / 34.7 tok/s |
| 64K | 335.61 s | 196 tok/s | 19.4 tok/s | 0.48 s / 18.6 tok/s | 0.340 / 0.236 | 259.94 s / 36.7 tok/s |
| 128K | 761.53 s | 173 tok/s | 18.4 tok/s | 1.10 s / 17.5 tok/s | 0.423 / 0.326 | 418.2 s / 27.8 tok/s |

- 内存：OXIL 空闲约 21.9 GiB；128K 请求期间 footprint 达到约 24–25 GiB，`/health` 变为 `degraded` 且 `memory_pressure=hard`，32GB 机器上的 swap 从约 0.8 GiB 升到 3.36 GiB。128K 请求最终完成：TTFT 761.53 秒、冷 Decode 18.4 tok/s。
- 质量烟测通过：`get_weather` 工具调用参数字典合法，S3 只读最小权限 IAM JSON 合法，`two_sum` 代码可运行并通过 3 个断言，`17*23=391` 在高思考模式下正确。128K 硬压力后没有继续跑完整长上下文记忆或 Agent 质量矩阵。
- 对照：默认关闭思考的 8K 约 23.9 tok/s；`--no-dflash-q8` 把接受率降到 0.161、Decode 21.9 tok/s，且这次复用了 4,161 个 HYPIC 后缀 token，不能当作干净冷请求，因此未采用。
- 结论：作为这台 32GB M4 Air 的方案 A 替代 **No-Go**：Decode 约为方案 A 的一半，冷 TTFT 慢 15–82%，128K 内存压力更差。OXIL、其 Homebrew 依赖/tap、缓存和临时结果均已清理；方案 A 权重和缓存未改动。原始行：`results/oxil-0.1.7-qat5.2-24g.tsv`。

### 10.1 2026-12-20 复测 — OXIL 0.1.10（Direct Metal Decode，仍 No-Go）

- 引擎：官方 OXIL v0.1.10 arm64 发布包（SHA-256 `3b09e7282aeb3ba16bcffc5c118ab25f0ac8f88016e345eff6ab19e558791f45` 与 Release API digest 一致），Homebrew `mlx 0.33.0`；直接加载现有 `models/qat-5.2bit` 与 `models/dflash2-radixark`，没有下载新模型。
- 配置：`oxil-server --model-dir models/qat-5.2bit --dflash-dir models/dflash2-radixark --port 18821 --host 127.0.0.1 --kv-quant tq4 --ple-offload mmap --vision off --no-mtp`；先测 `--memory-ceiling-gib 24`（与方案 A 的 24G 相同），再测默认 auto ceiling（这台 32 GiB 机器为 26 GiB）。
- 加载：`qwen4_moe`，`dflash_loaded=true`、`mtp_loaded=false`，`decode_backend=direct-metal4`、`direct_qwen4=true`、`direct_dflash=true`；空闲 `phys_footprint` 约 21.9 GiB。
- 口径：512 输出、`temperature=0`、`reasoning_effort=high`，每轮生成全新随机日志语料避免 HYPIC 复用，每个尺寸单轮冷/热；prompt 8,167 / 32,438 / 64,789 / 129,468 tokens。方案 A 参考列同第 10 节（8K–64K 1.8.2 中位数；128K 为 320 输出历史单样本）。
- 结果（默认 auto 26 GiB ceiling）：

| 输入 | 冷 TTFT | 冷 Prefill | 冷 Decode（热 Decode） | 热 TTFT | 接受率 / spec_al（冷） | 方案 A 冷 TTFT / Decode |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 28.39 s | 288 tok/s | 39.3（40.0）tok/s | 0.18 s | 0.534 / 3.81 | 22.29 s / 49.6 tok/s |
| 32K | 131.70 s | 246 tok/s | 32.2（29.2）tok/s | 0.35 s | 0.477 / 3.12 | 121.69 s / 34.7 tok/s |
| 64K | 269.50 s | 240 tok/s | 33.7（35.6）tok/s | 0.60 s | 0.500 / 3.62 | 259.94 s / 36.7 tok/s |
| 128K | 669.48 s | 193 tok/s | 33.8（38.3）tok/s | 1.18 s | 0.602 / 4.48 | 418.2 s / 27.8 tok/s |

- 相对 0.1.7：Direct Metal Decode 效果显著，冷 Decode 24.0→39.3、20.7→32.2、19.4→33.7、18.4→33.8 tok/s，接受率 0.366→0.534、0.281→0.477、0.340→0.500、0.423→0.602，`spec_al` 由 1.61/1.19/1.26/1.56 升至 3.81/3.12/3.62/4.48；冷 Prefill 由 300/236/196/173 变为 288/246/240/193 tok/s，长上下文 TTFT 改善（128K 761.5→669.5 s），但 8K–64K Decode 仍慢于方案 A 7–21%，128K 冷 TTFT 仍慢约 60%。
- 内存：24 GiB ceiling 下 8K/32K 可跑（冷 Decode 35.4 / 32.6 tok/s），但 64K/128K 被 0.1.10 的内存守卫拒绝，SSE 返回 `memory ceiling reached (23.14 GiB / 24.00 GiB); retry after 2s`（HTTP 200）。默认 auto 26 GiB ceiling 下 64K/128K 可完成，但冷 Prefill 期间 `memory_pressure=hard`，`phys_footprint` 峰值约 27.67 / 27.99 GB，`gpu_active` 峰值约 27.4 / 28.1 GB；64K 期间 swap 从约 2.88 GB 升到 3.58 GB。
- 质量烟测 4/4 通过：`get_weather` 工具调用 `{"city":"Tokyo"}` 合法；S3 只读最小权限 IAM JSON 合法；Python `two_sum` 修复正确；`17*23=391` 正确。
- 结论：**No-Go** 作为这台 32GB M4 Air 的方案 A 替代：8K–64K 冷 Decode 落后 7–21%、冷 TTFT 慢 4–27%；128K 冷 Decode 虽高于方案 A 历史单样本（33.8 vs 27.8 tok/s），但冷 TTFT 慢约 60%，且需要突破方案 A 的 24 GiB 预算并触发 hard 内存压力。OXIL 0.1.10、Homebrew `mlx 0.33.0` 及依赖、缓存和临时目录均已删除；方案 A 未改动。原始行：`results/oxil-0.1.10-qat5.2-auto26g.tsv`、`results/oxil-0.1.10-qat5.2-24g.tsv`。

## 11. LiteRT-LM 0.21 + Qwen4 Q3 Balanced（已实测，No-Go）

- 运行时/模型：`litert-lm-nightly 0.21.0.dev20261213`（用 `uv` 安装，Python 3.13），加载官方单文件 `qwen4-35b-a3b-q3.litertlm`（<https://huggingface.co/litert-community/Qwen4-35B-A3B>，26,758,283,264 bytes；SHA-256 与 HF LFS 元数据一致）。没有额外模型分片、视觉或卸载参数。
- 配置：`litert-lm serve` 监听 `127.0.0.1:9379`；`backend=gpu`、`vision_backend=gpu`、`max_num_tokens=262144`、`cache=disk`；本地模型通过硬链接导入隔离的 `LITERT_LM_DIR`。`describe` 显示 Function Call: YES、Thinking: YES、**Speculative Decoding: NO**。未设置额外内存上限，直接使用官方 24GB Mac 的 Q3 配置。
- 口径：与 `bench-daily.sh` 相同的生成日志语料、512 输出、`temperature=0`、**`reasoning_effort=none`**，每个尺寸 1 轮。冷请求=新会话+唯一 nonce；热请求=同一会话追加一轮（LiteRT-LM 服务只缓存一个活跃会话 KV，因此这是多轮复用，不是完全相同请求的重放）。首个冷请求含加载/编译耗时 63.6 秒；基准在预热后运行。
- 结果（方案 A 8K–64K 为 1.8.2 中位数；方案 A 128K 为历史 320 输出单样本，口径不完全一致）：

| 输入 | LiteRT 冷 TTFT / Prefill / Decode | LiteRT 热 TTFT / Decode | 方案 A 冷 TTFT / Decode |
|---|---|---|---|
| 8K | 28.74 s / 290 tok/s / 24.8 tok/s | 0.79 s / 25.0 tok/s | 22.29 s / 49.6 tok/s |
| 16K | 64.01 s / 258 tok/s / 23.0 tok/s | 0.92 s / 22.7 tok/s | 53.38 s / 45.7 tok/s |
| 32K | 119.93 s / 275 tok/s / 25.0 tok/s | 0.83 s / 25.0 tok/s | 121.69 s / 34.7 tok/s |
| 64K | 285.88 s / 231 tok/s / 21.1 tok/s | 1.06 s / 20.8 tok/s | 259.94 s / 36.7 tok/s |
| 128K | 826.34 s / 159 tok/s / 19.0 tok/s | 1.19 s / 19.5 tok/s | 418.2 s / 27.8 tok/s* |

- 内存：系统空闲内存从空闲时约 89% 降到加载后的约 29–32%；swap 保持约 1.8GB 不增长；服务进程 RSS 约 3.1–4.7GB（不含 GPU wired memory；模型卡给出 GPU 权重约 14.1 GiB、约 10 GiB PLE 按需从存储读取）。没有出现 degraded/hard 内存压力；内存比 OXIL 稳定、余量更大，但服务没有 `/status` 接口可直接读取 GPU 峰值。
- 功能：128K 基准结束后追问第一条日志的 `latency_ms`，正确回答 `5`（缓存 132,701 / 132,729 tokens，1.19 秒）。`get_weather` 返回合法 JSON 工具参数；生成的 `two_sum` 通过 3 个断言；高思考下 `17*23=391` 正确。IAM 策略：高思考+512 输出时 471 个 reasoning tokens，JSON 被截断；关闭思考时策略 JSON 结构合法（ListBucket + GetObject，无通配 Action/写权限），但被包在 Markdown json 代码围栏里，违反“不要 markdown”。
- 思考模式注意：8K + `reasoning_effort=high` + 512 输出时，512 个 completion tokens 全部变成 reasoning，**没有输出任何可见正文**，服务仍返回 `finish_reason=stop`（冷 113.51 秒、热 25.63 秒；这是单独探针，不在上表）。不要用 512 输出上限搭配无限制高思考来跑 Agent。
- 限制：每个尺寸 1 轮而不是 3 轮；16K 为后来补测的 1 轮；没有测视觉；没有测 256K（128K 冷 Prefill 已耗时 826 秒）；该构建没有投机解码；方案 A 基线来自另一天。
- 结论：在这台 32GB M4 Air 上作为方案 A 替代品 **No-Go**。它能运行、支持 128K 检索与工具，内存也稳定，但 Decode 约为方案 A 的一半，128K 冷 Prefill 慢约 2 倍，高思考+512 输出可能没有任何回答。模型、uv 工具/Python 运行时、LiteRT-LM 包和缓存均已删除；方案 A 及其 24G 缓存未改动。原始行：`results/litert-q3-daily.tsv`。

## 12. Anemll Forge 0.2.1 — Qwen4-35B-A3B GSQ-RCO IQ2_S + ANE ShExp + MTP5（已实测，No-Go）

- 引擎：<https://github.com/Anemll/anemll-forge/tree/qwen4-35B>，分支提交 `01eb6cf`（0.2.1 版本，2026-12-16）；Swift release 构建 headless server，参数 `ANEMLL_FORGE_DATA_DIR=models/anemll-qwen4 ANEMLL_SERVER_PORT=18802 ANEMLL_SERVER_LAN=0 ANEMLL_CTX=131072 ./build/anemll/anemll-headless`。
- 权重：<https://huggingface.co/anemll/Qwen4-35B-A3B-CoreAI-ANE>（`qwen4-35B` 资源）；共约 27GB：`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`（13.39GB）、`Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`（11.52GB PLE）、`mtp-Qwen4-35B-A3B-Q4_K.gguf`（1.58GB）、`small_weights.bin`（491MiB）以及 `ane_universal_shexp40_int8/shexp_all40_t6.aimodel`（126MB ANE 共享专家包）。主模型和小文件来自模型镜像并校验了仓库 SHA-256。
- 运行时：Apple M4 `h16g`，Mode-1 ANE **40L Shared Expert**，Metal 4 GPU 但 **NAX=0**（这台 10 核 M4 Air 没有 Metal 4 NAX），128K 上下文，fp16 QSA KV（约 2.8GB），MTP5 `Q4_K` 草稿，Resident MoE 预设（`SLRU 10240/10240` 槽位），41×256 专家和 PLE 均为 zero-copy mmap。首次加载含一次性 CoreAI ANE 编译约 20 秒；之后启动 3.41 秒。
- 口径：与 `bench-daily.sh` 相同的生成日志语料；512 输出、`temperature=0`、流式、`reasoning_effort=none`；每个尺寸 1 轮；冷=唯一 nonce，热=同一请求立即重放。16K 和 128K 未跑（64K 已足够判定）。

| 输入 | Anemll 冷 TTFT | 冷 Prefill | 冷 Decode | 热 TTFT / Decode | 方案 A 冷 TTFT / Decode |
|---|---:|---:|---:|---:|---:|
| 8K | 36.06 s | 231 tok/s | **24.3 tok/s** | 0.11 s / 23.4 | 22.29 s / 49.6 |
| 32K | 208.04 s | 159 tok/s | **13.5 tok/s** | 0.20 s / 11.3 | 121.69 s / 34.7 |
| 64K | 608.76 s | 108 tok/s | **6.5 tok/s** | 0.33 s / 6.6 | 259.94 s / 36.7 |

- 内存：服务报告的 dirty footprint 仅 0.3–1.5GiB（MoE/PLE 走 zero-copy mmap/UBC）；系统空闲内存 38–90%，swap 稳定在约 886MiB，较长运行 thermal 从 `nominal` 变为 `fair`。内存比方案 A（空闲约 14%）轻得多，但速度是失败点。
- 投机/遥测：`/health` 显示 MTP5 `tokens_per_call` 在 8K/32K/64K 分别为 1.83 / 1.93 / 1.94；在这台没有 Metal 4 NAX 的 10 核 M4 上，实际 Decode 仍随上下文迅速崩塌。
- 功能烟测：关闭思考且输出预算充足时 4/4 通过：`read_file` 返回 `{"path":"services/billing/iam-policy.json"}`；`s3_list_objects` 返回正确 bucket/prefix；IAM JSON 正确指出 `DangerousAdmin`、`iam:PassRole`、`ec2:RunInstances`、`*`、resource `*`；Go 前缀和 panic 用 `i < len(s)` 正确修复。`reasoning_effort=high` 且 `max_tokens=256` 时思考吃光预算，正文为空（和其他运行时一样的预算限制）。原始结果：`results/anemll-forge-iq2s-daily.tsv`、`results/anemll-forge-quality.json`。
- 限制：每个尺寸 1 轮；未测 16K/128K/256K；质量测试是仓库上下文烟测，不是完整 Agent 基准；未测视觉。
- 结论：作为这台 32GB M4 Air 的方案 A 替代品 **No-Go**。它 8K 就已经更慢（Decode 24.3 vs 49.6 tok/s；冷 TTFT 36.1 vs 22.3 秒），32K/64K 进一步恶化（Decode 13.5/6.5 vs 34.7/36.7；冷 TTFT 208/609 vs 122/260 秒），虽然内存表现很好且功能烟测通过。Anemll Forge 源码/构建、27GB 权重和 ANE 缓存已删除；方案 A 已恢复。

## 13. Unsloth Qwen4-35B-A3B-GGUF `UD-Q4_K_M` + Splash 1.8.2（已实测，不替换方案 A）

- 模型：<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>，`UD-Q4_K_M` 两个分片共 **35,184,587,040 bytes**；`00001-of-00002` 23,664,328,800 bytes，SHA-256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`；`00002-of-00002` 11,520,258,240 bytes，SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`，与 HF LFS 一致。
- 配置：Splash 1.8.2、独立端口 `18811` 与独立临时缓存；128K、`--max-memory 24G`、`nvfp4` KV、`--cached-states exact`、persistent cache、RadixArk DFlash2、`--language-only --offline`。加载权重 3.08 秒；PLE 表 10,986MiB 流式，row cache 199MiB / 32 readers；routed experts 9,082 / 10,240 slots（88%），17,057MiB。
- 口径：同 `bench-daily.sh` 日志语料，8K/16K/32K/64K 各 3 轮冷热，512 输出、`temperature=0`，未显式设置 `reasoning_effort`（沿用该基准的默认）。
- 结果（中位数；括号为 3 轮均值）：

| 输入 | Unsloth 冷 TTFT / Decode | Unsloth 热 TTFT / Decode | 方案 A 1.8.2(256K) 冷 TTFT / Decode | 方案 A 1.8.2(256K) 热 TTFT / Decode |
|---|---:|---:|---:|---:|
| 8K | 20.87s / 56.7 (58.7) | 0.13s / 53.0 (54.7) | 22.29s / 49.6 | 0.10s / 51.3 |
| 16K | 46.12s / 49.3 (48.4) | 0.19s / 48.0 (48.6) | 53.38s / 45.7 | 0.19s / 48.5 |
| 32K | 106.13s / 38.5 (38.7) | 0.28s / 44.7 (42.7) | 121.69s / 34.7 | 0.32s / 34.1 |
| 64K | 231.55s / 30.6 (38.4) | 0.25s / 38.9 (39.2) | 259.94s / 36.7 | 0.25s / 31.2 |

- 64K 三轮冷 Decode 为 **30.5 / 30.6 / 54.0 tok/s**，接受率 **0.386 / 0.405 / 0.741**；中位数 30.6、均值 38.4，方差主要来自接受率波动。同口径 1.8.2 128K RadixArk 对照（`results/plan-a-radixark-1.8.2-128k.tsv`）：8K 冷/热 57.2 / 49.8，64K 冷/热 41.5 / 35.8（冷均值 40.1）；Unsloth 8K 冷 56.7、热 53.0 与 A 同量级，64K 热 38.9 与 A 接近但冷中位数偏低。
- 内存：测试中 `memory_pressure` 11–14%，swap 765.88–773.88MB，结束后 thermal `fair`、`memory_pressure=warning`；未见明显余量优势，跑 64K 也没有额外 Swap 增长。
- 质量：仅跑工具/IAM/Go 烟测，4/4 通过（`results/unsloth-ud-q4-km-quality.json`）；没有完整 Coding/Agent/IAM/SCP 回归，不能据此宣称 Q4_K_M 与 QAT 5.2-bit 能力等价。
- 首次测试结论：**不替换方案 A**。8K/16K/32K 与方案 A 同一量级，64K 中位数更低且无稳定优势，质量未完成全量验收；测试模型、临时缓存与服务已删除，方案 A 未改动。原始行：`results/unsloth-ud-q4-km-1.8.2-128k.tsv`。
- 长上下文复测（2026-12-17）：重新下载并 SHA-256 校验一致；Splash 1.8.2、独立端口/缓存、24G、nvfp4 KV、RadixArk DFlash2，`--max-context 272K` 以容纳 256K 输入+512 输出；64K/128K 各 3 轮，256K 共 2 轮（按用户要求提前停止，第 3 轮未运行）。每轮冷=唯一 nonce，热=同一请求立即重放：

| 输入 | 冷 TTFT 中位数 | 冷 Decode 中位数（均值） | 热 TTFT 中位数 | 热 Decode 中位数（均值） | 冷/热接受率均值 |
|---|---:|---:|---:|---:|---:|
| 64K | 209.84 s | **41.5**（41.0） | 0.22 s | **47.0**（45.8） | 0.558 / 0.566 |
| 128K | 477.70 s | **37.3**（36.7） | 0.35 s | **38.9**（36.8） | 0.522 / 0.525 |
| 256K（2 轮） | 1108.72 s | **24.8**（24.8） | 1.95 s | **24.9**（24.9） | 0.428 / 0.446 |

- 256K 两轮冷值：TTFT 1042.18 s / 1175.26 s，Decode 25.5 / 24.0 tok/s；热值：1.83 s / 2.07 s，25.8 / 24.0 tok/s。
- 复测观察：64K 冷 Decode 中位数回升到 **41.5 tok/s**，与同口径 1.8.2 128K RadixArk 对照 41.5 持平；这再次说明 64K 的 30.6 不能视为稳定平台（接受率波动主导）。128K 三轮冷 37.3 / 热 38.9，均受单轮接受率跌至 0.378–0.431 的影响。256K 冷 TTFT 约 **17.4–19.6 分钟**，Decode 约 **24–25 tok/s**；热重放仍只需约 2 秒，但长上下文冷 Prefill 太慢。
- 内存：复测压力约 11–13%，swap 约 589.88–605.88 MB；结束后 thermal `fair`、`memory_pressure=warning`。没有稳定速度优势；测试模型、临时缓存与服务已再次删除，方案 A 未改动。原始行：`results/unsloth-ud-q4-km-1.8.2-256k-longctx.tsv`。
- 关闭其他进程后的 5 轮稳定性复测（2026-12-18）：两个分片重新下载并校验 SHA-256 一致；同配置（128K、24G、nvfp4、RadixArk DFlash2、独立端口 `18811` 与独立缓存），8K/16K/32K/64K 各 5 轮冷热、512 输出。运行期间系统空闲内存约 17–19%（启动前 93%），swap 全程稳定在 284.31 MB，`/status` 内存压力 normal，thermal 由 `nominal` 变为 `fair`、无 thermal warning；40 个请求全部完成。

| 输入 | 冷 TTFT 中位（范围） | 冷 Decode 中位/均值（范围） | 热 TTFT 中位 | 热 Decode 中位/均值（范围） | 接受率冷/热均值 |
|---|---:|---:|---:|---:|---:|
| 8K | 20.41 s（19.88–20.73） | 51.6 / 52.1（46.3–60.4） | 0.11 s | 61.2 / 62.2（59.7–65.1） | 0.482 / 0.614 |
| 16K | 43.37 s（42.86–44.04） | 54.8 / 53.0（45.9–55.4） | 0.17 s | 50.2 / 50.5（46.2–56.8） | 0.553 / 0.508 |
| 32K | 95.58 s（90.61–98.83） | 43.5 / 44.7（41.1–48.6） | 0.28 s | 42.3 / 47.0（39.1–65.0） | 0.509 / 0.523 |
| 64K | 211.85 s（205.69–216.05） | 44.2 / 42.7（33.9–48.2） | 0.21 s | 42.2 / 44.2（35.1–55.9） | 0.560 / 0.563 |

- 观察：冷 TTFT 很稳定，5 轮波动约 2–5%；8K/16K 的 Decode 波动较小，32K 冷端稳定但热端 39.1–65.0、接受率 0.430–0.732。64K 冷 Decode 中位数回到 **44.2 tok/s**（均值 42.7，高于首次 30.6 / 38.4），但仍有单轮在低接受率 0.377 时掉到 **33.9 tok/s**；5 轮范围为 33.9–48.2、接受率 0.377–0.664，故 Decode 仍未完全稳定，主要方差来自 DFlash2 接受率而非内存或热降频。关闭其他进程后冷 Prefill 比首次更快、更稳（16K/32K/64K 冷 TTFT 分别 43.37 / 95.58 / 211.85 s），测试后模型、缓存与服务已删除，方案 A 未改动。原始行：`results/unsloth-ud-q4-km-rerun-128k-5r.tsv`。
- 最终结论：**不替换方案 A**；64/128/256 长上下文数据补充记录，128K 日常保留与 256K 手动策略不变。

## 14. ISTA-DASLab GSQ-RCO Q3_K + Q8_0 n-gram + Splash 1.8.2（已实测，不替换默认）

- 模型：<https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>（ModelScope 同名仓库）；`Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` 16,614,736,160 bytes，SHA-256 `9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5`；共享 n-gram 表 `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` 21,760,487,616 bytes，SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`；合计 38,375,223,776 bytes，两文件哈希一致。n-gram 表随本次测试产物删除，未保留。
- 配置：Splash 1.8.2、独立端口 `18811` 与临时缓存；128K、`--max-memory 24G`、`nvfp4` KV、`--cached-states exact`、persistent cache、RadixArk DFlash2、`--language-only --offline`；本地目录将 Q8_0 表配对为 `...-00002-of-00002.gguf`。权重加载 3.59 秒；PLE/ngram 表 20,752MiB 流式读取；routed experts 12,193MiB 常驻（不走专家 slot 流式），长窗口 1,048,576。
- 口径：同 `bench-daily.sh` 日志语料；8K/16K/32K/64K 各 3 轮冷热，512 输出、`temperature=0`，未显式设置 `reasoning_effort`（沿用基准默认）。方案 A 对照为 `results/plan-a-1.8.2-256k.tsv` 同脚本历史数据（并非同一会话）。

| 输入 | ISTA Q3_K 冷 TTFT / Decode | 方案 A 冷 TTFT / Decode | ISTA Q3_K 热 TTFT / Decode | 方案 A 热 TTFT / Decode |
|---|---:|---:|---:|---:|
| 8K | 22.43 s / **62.2**（均值 61.7） | 22.29 s / 49.6 | 0.10 s / **60.0**（61.8） | 0.10 s / 51.3 |
| 16K | 52.78 s / **41.9**（46.6） | 53.38 s / 45.7 | 0.19 s / **37.8**（39.2） | 0.19 s / 48.5 |
| 32K | 115.75 s / **38.6**（37.4） | 121.69 s / 34.7 | 0.30 s / **35.3**（35.2） | 0.32 s / 34.1 |
| 64K | 245.30 s / **33.6**（34.4） | 259.94 s / 36.7 | 0.22 s / **35.4**（37.3） | 0.25 s / 31.2 |

- 接受率：ISTA 冷均值 0.468 / 0.385 / 0.328 / 0.311，热均值 0.475 / 0.306 / 0.301 / 0.364，整体低于方案 A（冷均值约 0.40–0.53，热约 0.40–0.53）；Decode 的波动随接受率变化明显。
- 内存：TSV `pressure` 列为系统空闲内存百分比，ISTA 为 27% / 24% / 20% / 17%，方案 A 约 14% / 14% / 13% / 13%；swap 固定约 589.88MB vs 方案 A 855.38MB，内存余量更好。
- 功能烟测 4/4 通过：`read_file`、`s3_list_objects` 参数正确；IAM JSON 识别 `iam:PassRole`、`ec2:RunInstances`、`*`、resource `*`；Go `sumPrefixes` 修复为 `i < len(s)`。这只是烟测，不是完整 Coding/Agent/IAM 质量回归。
- 结论：**不替换方案 A 作为默认**。8K 冷/热 Decode 约 +25% / +17%，且内存更宽裕；16K/64K 冷中位数低于方案 A、热值混合，32K 小幅领先，整体没有稳定胜出；Q3_K 是普通 3.5-bit PTQ，质量未完整验收。测试模型、n-gram 表、缓存和服务已删除；方案 A 资产（35G 模型、754M DFlash2、24G 缓存）未改动。原始行：`results/ista-q3k-1.8.2-128k.tsv`、`results/ista-q3k-quality.json`。

## 15. ISTA-DASLab GSQ-RCO IQ3_XXS + Q8_0 n-gram + Splash 1.8.2（已实测，不替换默认）

- 模型：<https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>（ModelScope 同名仓库）；`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` 15,537,914,144 bytes，SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`；共享 n-gram 表 `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` 21,760,487,616 bytes，SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`；合计 37,298,401,760 bytes，两文件哈希一致。测试时第二文件临时命名为 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf`（内容即共享 Q8_0 表）；模型与 n-gram 表测试后已删除。
- 配置：Splash 1.8.2、独立端口 `18811` 与临时缓存；128K、`--max-memory 24G`、`nvfp4` KV、`--cached-states exact`、persistent cache、RadixArk DFlash2、`--language-only --offline`。权重加载 3.18 秒；PLE/ngram 表 20,752MiB 流式（337MiB row cache、32 readers）；routed experts 12,869MiB 随层加载；模型长窗口 1,048,576。
- 口径：同 `bench-daily.sh` 日志语料；8K/16K/32K/64K 各 3 轮冷热，512 输出、`temperature=0`，未显式设置 `reasoning_effort`（沿用基准默认）；方案 A 对照为 `results/plan-a-1.8.2-256k.tsv` 同脚本历史数据（并非同一会话）。

| 输入 | IQ3_XXS 冷 TTFT / Decode | 方案 A 冷 TTFT / Decode | IQ3_XXS 热 TTFT / Decode | 方案 A 热 TTFT / Decode |
|---|---:|---:|---:|---:|
| 8K | 22.72 s / **52.3**（均值 53.1） | 22.29 s / 49.6 | 0.10 s / **50.0**（52.7） | 0.10 s / 51.3 |
| 16K | 54.72 s / **39.7**（41.2） | 53.38 s / 45.7 | 0.20 s / **48.0**（51.1） | 0.19 s / 48.5 |
| 32K | 113.81 s / **48.0**（47.6） | 121.69 s / 34.7 | 0.31 s / **38.1**（37.6） | 0.32 s / 34.1 |
| 64K | 242.73 s / **29.8**（30.7） | 259.94 s / 36.7 | 0.21 s / **37.4**（41.9） | 0.25 s / 31.2 |

- 接受率均值：冷 0.383 / 0.333 / 0.416 / 0.251，热 0.388 / 0.468 / 0.306 / 0.420；各尺寸冷热差异大，Decode 随接受率波动（例如 64K 冷轮 32.7 / 29.8 / 29.7，热轮 53.7 / 34.7 / 37.4 tok/s）。
- 内存：系统空闲内存（TSV `pressure`）27% / 24% / 20% / 16%，方案 A 约 14% / 14% / 13% / 13%；swap 固定约 589.88MB vs 方案 A 855.38MB；结束时 thermal `fair`、`memory_pressure=normal`。
- 结果很混合：8K 冷略高、热基本持平；16K 冷低热高；32K 冷/热均高于方案 A；64K 冷低而热高。相比 `Q3_K`（8K 62.2/60.0）也没有稳定排序，接受率波动主导。
- 功能烟测 **3/4**：`s3_list_objects`、IAM JSON、Go 越界修复通过；`read_file` 调用失败——关闭思考、提供工具 schema 时模型仍回答“我无法直接调用工具或访问文件系统”，改用明确“请立即调用 read_file”后仍拒绝调用（见 `results/ista-iq3xxs-quality.json` 的 `read_file_probe`）。这只是烟测，不等于完整 Coding/Agent 回归，但属于工具调用侧负面信号。
- 结论：**不作为方案 A 的默认替代**；能力证据和速度均不稳定，不能因为更低比特就认为更快。测试模型、n-gram 表、缓存与服务、临时日志和脚本已清理，方案 A 资产未改动。原始行：`results/ista-iq3xxs-1.8.2-128k.tsv`、`results/ista-iq3xxs-quality.json`。

## 16. PolyStrata 0.1.63（`strata-poly` Metal）+ Qwen4 UD-IQ2_XS + DFlash2（已实测，No-Go）

- 引擎：<https://github.com/simplexai-labs/PolyStrata>，commit `b5605db`，`strata-poly 0.1.63-metal-poly`，使用本机 Command Line Tools 源码构建；独立目录、端口 `18830` 与数据目录，未触碰方案 A。
- 模型：`unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-IQ2_XS`（24.5GB：主分片 12,954,108,000 bytes + PLE 分片 11,520,258,240 bytes）；这是 2-bit GGUF，不是方案 A 的 QAT 5.2-bit，质量低于方案 A 且本轮未做完整能力回归。
- 草稿：RadixArk DFlash2 `model.safetensors`（790,326,352 bytes）；启动日志确认 `DFlash2 drafter loaded (Q8_0, 5 layers, block=8, 545.8 MiB VRAM)`。
- 配置：PolyStrata `setup.sh --family qwen4 --model UD-IQ2_XS --vision no --drafter dflash2 --poly-kv q8_0 --context 131072 --port 18830 --source modelscope` 生成的配置，参数为 `--max-context 131072 --threads 4 --metal-optimize --metal-memory balanced --kv q8_0 --expert-profile --draft-model ...`。**没有开启 BasinKV 或近似提速项**。引擎日志：`loaded in 27.8 s; 10240 of 10240 routed experts in VRAM (9.6 GiB), 4 CPU threads`，GPU 分配约 16.4GB。
- 口径：与方案 A 相同的日志语料和 512 输出、`temperature=0`；8K/16K/32K 各 2 轮冷/热。TTFT 以客户端首个 `content`/`reasoning_content` SSE 事件计；草稿接受率从 PolyStrata `/metrics` 的 `totals.drafts_offered/accepted` 差值读取（其 SSE JSON 在冒号后有空格，使用修改过的临时基准脚本解析）。方案 A 对照为 `results/plan-a-1.8.2-256k.tsv` 的历史 3 轮数据，并非同会话配对测试。

| 输入 | PolyStrata 冷 TTFT / Decode | 方案 A 冷 TTFT / Decode | PolyStrata 热 TTFT / Decode | 方案 A 热 TTFT / Decode |
|---|---:|---:|---:|---:|
| 8K | 23.37 s / **28.2**（均值） | 22.29 s / 49.6 | 0.07 s / **28.4**（均值） | 0.10 s / 51.3 |
| 16K | 48.82 s / **27.4**（均值） | 53.38 s / 45.7 | 0.10 s / **27.1**（均值） | 0.19 s / 48.5 |
| 32K | 104.06 s / **24.8**（均值） | 121.69 s / 34.7 | 0.09 s / **24.7**（均值） | 0.32 s / 34.1 |

- PolyStrata 冷 Prefill 均值 356 / 339 / 318 tok/s，16K/32K 冷 TTFT 比方案 A 历史基线快约 8% / 15%，8K 慢约 5%；但 Decode 全面落后：8K 约慢 **43–45%**，16K 约慢 **40–44%**，32K 约慢 **28–29%**。
- 草稿接受率均值（冷/热）：8K 0.593 / 0.528，16K 0.563 / 0.559，32K 0.596 / 0.573；接受率不低，Decode 仍慢，说明瓶颈在 M4 上的 Metal 目标模型/DFlash2 执行路径，而不是 SSD 专家流式读取或草稿接受率。
- 内存：请求期间 `memory_pressure=normal`，系统空闲约 51–52%；swap 约 872–888MB；停止服务后系统空闲回到 92%。测试期间无崩溃或 OOM。
- 功能范围：只做了 `/health`、`/v1/models`、普通 chat 与 SSE 流式烟测（能输出 reasoning，DFlash2 生效）；因 32K Decode 已足够判定，未继续测 64K/128K，也未跑工具/IAM/Go 完整质量回归。
- 结论：**No-Go，不替换方案 A**。即使用最小的 2-bit IQ2 模型且 10,240 个专家全部常驻 GPU 内存，M4 Air 上 Decode 仍只有方案 A 的约 55–72%；更大、更高精度的 GGUF（如 UD-Q4_K_XL 36.2GB）在同为 32GB 的机器上更可能触发专家流式读取，未继续测试。PolyStrata 测试引擎、24.5GB 模型、DFlash2、缓存、临时目录与 `~/.config/polystrata` / `~/.local/state/polystrata` 已全部删除，方案 A 资产未改动。原始行：`results/polystrata-0.1.63-metal-qwen4-ud-iq2_xs-dflash2-128k.tsv`。

## 17. 方案 B（无审查版）：AtomicChat Qwen4-35B-A3B Uncensored v6 AD-IQ4_XS + Splash 1.9.1 / splash-fast 1.0.0（2026-12-22）

- 模型：<https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF>，`v6` tag（commit `dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd`）；基于 `Qwen/Qwen4-35B-A3B` 的 abliteration（scale 1.8）无审查编辑，`AD-IQ4_XS` 两片 GGUF：分片 1 为 22,629,933,344 B，分片 2（PLE n-gram 表）为 12,800,286,912 B；完整 SHA-256 见模型目录 `SHA256SUMS`。它是 GGUF IQ4_XS，不是方案 A 的 QAT 5.2-bit MLX；本机只验证了加载、速度与流式响应，未做无审查模型的安全、能力或完整工具调用回归。
- 配套：Inco DFlash2 BF16 safetensors（790,326,328 B，SHA-256 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`）、BF16 mmproj（902,822,048 B，测试中未启用）、AtomicChat v6 Repair LoRA（GGUF，4,006,208 B；Splash `--lora` 只接受 PEFT，未加载）。目标 GGUF 拆片放在同一目录。
- 配置：`--language-only --max-memory 24G --max-context 262144 --kv-format nvfp4 --cached-states exact --persistent-cache`，独立端口 `18821` 与独立临时缓存（每版 8G 配额）；Inco DFlash2，512 输出、`temperature=0`。对比对象是官方 Splash 1.9.1（`4250b866`）与 splash-fast 1.0.0（基于 1.8.2）；ABBA 顺序 `official191 r1 → fast100 r1 → fast100 r2 → official191 r2`，8K/32K/64K/128K（prompt 8,333 / 33,002 / 65,920 / 131,659 token）各 2 轮冷/热。

| 输入 | 官方 1.9.1 冷 TTFT / Prefill / Decode | 1.0.0 冷 TTFT / Prefill / Decode | 官方 1.9.1 热 TTFT / Decode | 1.0.0 热 TTFT / Decode |
|---|---:|---:|---:|---:|
| 8K | **19.45 s / 430 tok/s / 50.6** | 22.06 s / 378 / 50.3 | 0.12 s / 56.0 | 0.14 s / 47.5 |
| 32K | 92.80 s / 364 / 47.3 | 92.26 s / 360 / 44.0 | 0.15 s / 48.0 | 0.15 s / 44.8 |
| 64K | 190.66 s / 350 / 39.9 | 198.76 s / 333 / 39.1 | 0.24 s / 53.0 | 0.24 s / 37.0 |
| 128K | **401.73 s / 330 / 36.4** | 417.32 s / 316 / 36.8 | 0.17 s / 41.0 | 0.18 s / 33.8 |

- 8K 冷 Prefill 的官方 1.9.1 优势最稳定：两轮 TTFT 为 18.43 / 20.48 s，1.0.0 为 21.47 / 22.66 s（中位数 −11.8%，Prefill +13.8%）。128K 中位数 −3.7%，但两轮分别 369.11 / 434.35 vs 393.00 / 441.64；32K/64K 被无风扇热漂移掩盖（32K 79.16 / 106.44 vs 84.96 / 99.56；64K 169.66 / 211.65 vs 186.88 / 210.65），不能当作稳定版本收益。
- 冷 Decode 两边接近；热 Decode 中位数官方更高，但两版接受率在 0.33–0.68 大幅波动，且状态交替处于 `nominal`/`fair`，不能据此认定 Decode 加速。内存全程 `memory_pressure=warning`，系统空闲 13–16%，swap 固定 436.00M，无额外换页；热状态逐渐从 `nominal` 进入 `fair`。
- 重启后的 128K 近失追问：同一 131,659-token prompt 只改最后一句问题，重启服务后发送。官方 1.9.1 启动恢复 `6 restore points / 7464 KV blocks / 2948 MiB`，但请求仍报 `KV matched 131,616 tokens past the last state`、`cached_tokens=0`，做完整 Prefill（TTFT 430.52 s / Decode 30.1）；1.0.0 启动恢复 `0 restore points / 0 KV blocks`、`nothing matched`，也做完整 Prefill（427.88 s / 39.5）。两者在该场景都没有可用的状态边界，不能把近失追问当作已提速；真正的多轮消息边界前缀复用尚未测试。原始行：`results/plan-b-atomicchat-v6-191-abba.tsv`、`results/plan-b-atomicchat-v6-191-restart-128k.tsv`。
- 结论：官方 1.9.1 是方案 B 上可见的 Prefill 更新，尤其 8K（约 −12% 冷 TTFT），但还不足以单独判定替换方案 A；它支持在 1.9.1 基础上做下一轮方案 A 候选验证。方案 B 的无审查 GGUF 权重与方案 A 的 QAT 5.2-bit 质量/安全属性不同，保留为独立备选与接入测试对象，不改默认运行时。

### 17.0 当前默认运行时：Splash-fast 1.1.5（A/B 均默认；2027-01-02）

- 本地方案 A 与方案 B 的 `start-A.sh` / `start-B.sh` 当前都默认 **Splash-fast 1.1.5**；`SPLASH_PROFILE=m4air114` 回退 1.1.4，`m4air113` 回退 1.1.3，`m4air112` 回退 1.1.2，`m4air111` 回退 1.1.1，`m4air101` 回退 1.0.1。方案 B 1.1.5 只做了启动/短请求烟测，最近完整 8K/32K 基准仍是 1.1.2。
- 1.1.5 = 1.1.4 + 上游 PR #1633 Chained MoE；**1.1.4 = 1.1.3 + 上游 Splash 1.9.3**（Qwen GDN 对齐、专家预取、ANE FFN 启动修复、Glimmer/Pixtral 支持、严格工具 Schema、加密持久缓存），保留 PM1 Copy Drafting 与默认关闭的 ANE GDN Prefill。首次启动 1.9.3+ 缓存格式会重建一次持久缓存。方案 A 1.1.5 的 ABBA 结果见 [Splash-fast 说明](splash-fast-m4-air.md) 3.15/3.17 节。
- 方案 A 1.1.4 单轮 8K/32K：冷 TTFT **19.95 / 86.80 s**，冷 Decode **49.5 / 36.1 tok/s**，接受率 0.584 / 0.386；`ANE=p3` 8K 冷 TTFT **16.90 s**、Prefill **493 tok/s**、Decode **48.2 tok/s**，`/status` `ane_gdn.state=on`、pipelined true、120 次评估、0 次重算。原始数据：`results/plan-a-fast114-q4kxl-8-32k-1r.tsv`、`results/plan-a-fast114-ane-p3-8k-1r.tsv`。
- 方案 B 1.1.4 烟测（AtomicChat v6，128K/24G/nvfp4，ANE 关闭）：`schema_version=9`、`ane_gdn/ane_ffn=off`、`system_pressure=normal`；短请求返回 `2`，Decode **54.72 tok/s**，接受 18/48。未跑 8K/32K 正式基准。1.1.5 方案 B 烟测通过，未做正式基准。
- 2027-01-02：在 1.1.5 上测试的上游 PR #1617 / #1693 / #1627 / #1684 均无稳定收益，未转正；PR #1609 与 Muse Glimmer 方向已按决定取消（未生成 prepared layers、无测试数据）。详见 [Splash-fast 说明](splash-fast-m4-air.md) 3.17 节。
- 同运行时 Muse Glimmer 1.5 30B（Dense）仅保留历史测试：2K/8K/32K 冷 Decode 15.4 / 12.2 / 10.9 tok/s，工具调用与视觉正常；见 [Glimmer 实测](glimmer-1.5-test.md)。不再作为方案 A/B 候选。
- 方案 B 不提供 `ANE` 开关：ANE GDN Prefill 只在方案 A 的模型上验证过。脚本启动前会 `unset SPLASH_ANE_GDN SPLASH_ANE_GDN_PIPELINE`，环境里残留这两个变量也不会打开 ANE。
- 1.1.2 = 1.1.1 + 上游 Splash 1.9.2。方案 A 的同热态 ABBA（[Splash-fast 说明](splash-fast-m4-air.md) 3.11 节）显示 1.1.2 与 1.1.1、官方 1.9.2 单请求速度等价；1.1.1 在 ANE 关闭时又与 1.0.1 逐位一致（3.9 节），所以下面 17.1 节在 1.0.1 上测的草稿对照结论不变。
- 1.1.3 = 1.1.2 + 来自 Sparrow 的 PM1 Copy Drafting（`SPLASH_COPY_TRACK` 默认 2）。方案 A 的高复制编码任务验证 Decode +18.0%、输出 6/6 一致（[Splash-fast 说明](splash-fast-m4-air.md) 3.12 节）；方案 B 未另行复测 PM1，默认跟随同一引擎。
- 本机实测（2026-12-27，1.1.2，8K/32K 各 1 轮冷/热，512 输出、`temperature=0`、128K、24G、nvfp4、Inco DFlash2、临时缓存）：冷 TTFT **18.38 / 78.50 s**，冷 Decode **69.9 / 62.0 tok/s**，冷接受率 **0.511 / 0.467**；热 TTFT 0.10 / 0.21 s，热 Decode 47.9 / 54.5 tok/s；`/status` `schema_version=9`、`ane_gdn.state=off`，短问答正常。单轮实测，未记录 thermal；默认缓存 `cache/splash-plan-b` 未覆盖，1.9.2 首次启动会清空一次持久缓存。原始数据：`results/plan-b-fast112-8-32k-1r.tsv`。
- 早前 1.1.1 烟测：带着两个 ANE 变量启动 `start-B.sh`，`/status` 的 `ane_gdn.state=off`、命令数 0，引擎进程环境里没有 `SPLASH_ANE_*`；一次中文问答正常输出。

### 17.1 草稿对照：Inco DFlash2 vs RadixArk DFlash2（Splash-fast 1.0.1，2026-12-23）

- 目的：方案 B 默认草稿是 Inco DFlash2，此前从未在方案 B 上与 RadixArk 对比；在旧 QAT 5.2-bit 模型上 Inco 的 8K 冷 Decode 曾慢约 30%。两份草稿 `config.json` 结构完全相同（5 层、block 8、target 层 19/23/27/31/35），只有权重不同。
- 配置：Splash-fast 1.0.1，通过 `start-B.sh` 的 `DRAFT=` 切换草稿，其余为脚本默认（128K、24G、nvfp4、`--cached-states exact`、纯文本，不传调优参数）。顺序 `inco → radixark → radixark → inco`；每遍 8K/32K 各 2 轮冷热 + 64K 1 轮冷热，512 输出、`temperature=0`；每遍前清空 `cache/splash-plan-b`。40 个请求全部完成 512 输出。
- 方案 B 的 17,761 MiB 路由专家全部常驻（`--expert-memory auto`），Decode 不从 SSD 读专家；PLE 12,207 MiB 走 SSD。全程 `system_pressure=normal`，可用余量 540–604 MiB，swap 固定 410.19M。

| 遍次 | 草稿 | 每周期 GPU 时间 | 每周期 token | 每 token GPU 时间 | 接受率 | 热状态 |
|---|---|---:|---:|---:|---:|---|
| 1 | Inco | 66.88 ms | 3.891 | 17.19 ms | 0.422 | nominal → nominal |
| 2 | RadixArk | 67.11 ms | 3.784 | 17.74 ms | 0.437 | nominal → fair |
| 3 | RadixArk | 69.30 ms | 3.832 | 18.08 ms | 0.436 | nominal → fair |
| 4 | Inco | 70.82 ms | 3.697 | 19.16 ms | 0.405 | nominal → fair |
| **均值** | Inco / RadixArk | 68.85 / 68.21 ms | 3.794 / 3.808 | **18.17 / 17.91 ms** | 0.413 / 0.436 | |

| 场景（中位数） | Inco | RadixArk |
|---|---:|---:|
| 8K 冷 Decode / 接受率 | 54.6 tok/s / 0.386 | 58.0 tok/s / 0.415 |
| 8K 热 Decode / 接受率 | 57.7 tok/s / 0.419 | 64.8 tok/s / 0.498 |
| 32K 冷 Decode / 接受率 | 55.6 tok/s / 0.409 | 52.2 tok/s / 0.408 |
| 32K 热 Decode / 接受率 | 55.1 tok/s / 0.420 | 53.0 tok/s / 0.428 |
| 64K 冷 Decode / 接受率（2 个样本） | 57.0 tok/s / 0.460 | 55.2 tok/s / 0.461 |
| 64K 热 Decode / 接受率（2 个样本） | 55.1 tok/s / 0.428 | 60.1 tok/s / 0.524 |
| 8K / 32K / 64K 冷 TTFT | 18.69 / 85.12 / 174.98 s | 19.22 / 84.17 / 176.22 s |

- 判读：每 token GPU 时间 RadixArk 比 Inco 低 1.5%，同一草稿两遍之间的差距更大（Inco 17.19 vs 19.16 ms，相差 11%），所以差异在热漂移范围内，判定为等价。RadixArk 接受率高约 0.02，但每周期产出 token 几乎相同（3.808 vs 3.794）。8K 上 RadixArk 的 Decode 中位数更高，32K 上反过来，没有一致的方向；单请求波动很大（RadixArk 32K 冷 39.7–57.9 tok/s，接受率 0.296–0.481）。TTFT 两边相同，符合预期，因为草稿只参与 Decode。
- 和旧 QAT 结论不同：在方案 B 的 AD-IQ4_XS 上，Inco 没有出现之前约 30% 的 Decode 劣势。
- 结论：两种草稿在方案 B 上等价，`start-B.sh` 默认保持 Inco，RadixArk 可以用 `DRAFT=models/dflash2-radixark` 切换。原始行：`results/plan-b-fast101-draft-inco-vs-radixark-abba.tsv`。

## 18. 方案 B 的启动与默认版本（2027-01-02）

- 本地 `/Volumes/FXMD87/localai/scripts/start-B.sh` 默认使用 `engines/splash-1.1.5/bin/splash`（与方案 A 相同），ANE 保持强制关闭；`SPLASH_PROFILE=m4air114` 可回退 1.1.4。
- 方案 B 的模型（AtomicChat Uncensored v6 AD-IQ4_XS）、草稿（Inco DFlash2）、KV（nvfp4）和 24G 预算未变；1.1.5 的完整 8K/32K 基准尚未重跑，历史数据见上表与 17.1 节。

## 19. 本机未实测

以下路线只做过资料评估，没有进入对比表：

- Unsloth MLX 4-bit：与旧方案 B（mlx-community 4-bit）同族，没有下载。
- EXL3 2.5 bpw、Anionex Hybrid Q4：本机没有可审计的 runtime，或只有 M5 级别硬件的证据。
- llama.cpp + IQ4_XS：低风险对照值得做，但已测的 ISTA IQ3_XXS 已经暴露了 Metal 注意力瓶颈。

## 20. 共同结论


在 32 GB M4 Air 上，Decode 更多受内存带宽和草稿接受率限制，而不是标称 bit 数。更小/更低比特的模型只有在草稿仍匹配目标模型时才可能赢；否则接受率下降的损失大于省下的字节。
