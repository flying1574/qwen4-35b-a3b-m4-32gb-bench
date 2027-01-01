# 方案 A：Splash-fast 1.1.5 + RadixArk DFlash2（当前模型 Unsloth UD-Q4_K_XL）

> English: [Plan A deployment & results](../en/plan-a-qat-splash.md)
>
> 2027-01-01 更新：引擎升级为 **Splash-fast 1.1.4**（合并上游 Splash 1.9.3：Qwen4 GDN 对齐、专家预取、ANE FFN 启动修复、Muse Glimmer / Pixtral 支持、严格工具 Schema、加密持久缓存；保留 PM1 Copy Drafting 与默认关闭的 ANE GDN Prefill）。首次启动会重建一次持久缓存；1.1.3 通过 `SPLASH_PROFILE=m4air113` 回退。第 4 节顶部为 1.1.4 实测，1.1.3 单轮结果保留作历史。
> 2027-01-01 1.1.5：在 1.1.4 上合入上游 PR #1633 Streamed MoE Chained Execution；ABBA 冷 Decode 8K/32K/64K 42.20→50.50 / 43.40→47.10 / 47.50→50.30 tok/s（+19.7% / +8.5% / +5.9%），`--verify-rows all` 输出逐字一致；1.1.4 通过 `m4air114` 回退。详见 [Splash-fast 3.15/3.16](splash-fast-m4-air.md)。
>
> 2027-01-02：在 1.1.5 上继续验证的 PR #1617 / #1693 / #1627 / #1684 均无稳定收益，未转正；PR #1609 与 Muse Glimmer 方向取消。详见 [Splash-fast 第 3.17 节](splash-fast-m4-air.md)。
>
> 2026-12-29 更新：方案 A 主模型从 `UD-Q4_K_M` 切换为 **Unsloth Dynamic v3.5 的 `UD-Q4_K_XL`**（`unsloth/Qwen4-35B-A3B-GGUF`，2026-12-28 更新）。旧的 `UD-Q4_K_M` 已从本机删除；引擎仍为 Splash-fast 1.1.3，草稿 RadixArk DFlash2，KV `nvfp4`，24G 预算。新模型实测见第 4 节开头，旧 Q4_K_M 数据保留作历史对照。
>
> 2026-12-27 更新：引擎升级为 **Splash-fast 1.1.3**（在 1.1.2 / 上游 Splash 1.9.2 之上加入从 Sparrow 移植的 PM1 Copy Drafting，保留默认关闭的 ANE GDN Prefill；不改变模型、KV 和持久缓存格式）。第 4 节保留 1.1.2 的 8K–128K 三轮基线，PM1 编码实测见 [Splash-fast 第 3.12 节](splash-fast-m4-air.md)。
>
> 2026-12-23 更新：当前方案 A 主模型已从 QAT 5.2-bit MLX（模型已删除）切换为 **Unsloth `Qwen4-35B-A3B-GGUF` 的 `UD-Q4_K_M` 两个分片**。第 1–3 节是当前配置，第 4 节先列 2026-12-23 新模型实测，再保留历史 QAT 5.2-bit 测试用于对照；两个模型的数字不能直接横向比较。

这是本机当前使用的日常配置。

## 1. 组合

| 部分 | 选择 | 链接 |
|---|---|---|
| 引擎 | Splash-fast 1.1.5（基于 1.1.4 / 上游 Splash 1.9.3 + 上游 PR #1633 Chained MoE；保留来自 Sparrow 的 PM1 Copy Drafting（`SPLASH_COPY_TRACK` 默认 2）、默认关闭的 ANE GDN Prefill 与 Glimmer/Pixtral 支持；[Splash-fast 运行时](splash-fast-m4-air.md)） | <https://github.com/flying1574/splash-fast/releases/tag/1.1.5> |
| 主模型 | `unsloth/Qwen4-35B-A3B-GGUF` · `UD-Q4_K_XL`（Unsloth Dynamic v3.5，2 个分片，约 36.62 GB） | <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>（ModelScope 镜像暂无 v3.5 更新） |
| 草稿 | `RadixArk/Qwen4-35B-A3B-Dflash2`（753 MiB） | <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2> |
| KV | `nvfp4`（训练时的 4-bit KV） | — |
| 上下文 | 日常 128K，256K 手动临时 | — |
| 内存预算 | 24 GiB | — |

当前主模型是 Unsloth Dynamic v3.5 GGUF `UD-Q4_K_XL`：`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`（25,096,552,544 bytes，SHA-256 `a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce`）和 `...00002-of-00002.gguf`（11,520,258,240 bytes，SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`，即 IQ4_NL engram 表），合计 **36,616,810,784 bytes（约 36.62 GB）**；PLE 表从本地存储流式读取。旧 `UD-Q4_K_M` 两个分片已从本机删除；历史 QAT 5.2-bit MLX 模型已于 2026-12-23 删除。`--language-only` 不加载视觉塔；投机解码仍用 RadixArk DFlash2。

## 2. 安装与下载

```bash
# 方案 A 默认引擎：先按 splash-fast-m4-air.md 下载并解压 1.1.5 到 engines/splash-1.1.5/
# 1.1.5 = 1.1.4 + 上游 PR #1633（Streamed MoE Chained Execution；保留 PM1 Copy Drafting、默认关闭的 ANE GDN Prefill、Glimmer/Pixtral）。
# 1.0.x / 1.1.x 使用持久缓存格式 v3；旧的 23-25G v2 缓存不会复用，首次长会话需重建。
# 回退 1.1.2：SPLASH_PROFILE=m4air112 ./scripts/start-plan-a.sh；回退 1.1.1 用 m4air111，1.0.1 用 m4air101，1.0.0 用 m4air100
# 仅回退官方 Homebrew 1.8.2 时需要：
# brew install incoai/tap/splash
python3 -m pip install -U "huggingface_hub[cli]"

mkdir -p models/unsloth-qwen4-35b-a3b-gguf models/dflash2-radixark
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-Q4_K_XL/*" \
  --local-dir models/unsloth-qwen4-35b-a3b-gguf
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/dflash2-radixark
```

国内可用 ModelScope 镜像，但 2026-12-29 时 ModelScope 尚无 Dynamic v3.5 的 `UD-Q4_K_XL`；新版模型请从 Hugging Face 下载并校验上面的 SHA-256。第二分片是同一份 IQ4_NL engram 表，也可复用已有文件（需保持文件名与分片编号一致）。

## 3. 启动

```bash
SPLASH_API_KEY='change-me' ./scripts/start-plan-a.sh 128K
```

启动脚本默认 `SPLASH_PROFILE=m4air`（splash-fast 1.1.5：1.1.4 / 上游 Splash 1.9.3 + PM1 Copy Drafting + PR #1633，ANE 关闭；默认 `--activations auto` 在本机 M4 仍走 BF16 Prefill）；回退 `1.1.4` 用 `SPLASH_PROFILE=m4air114`，回退 `1.1.3` 用 `SPLASH_PROFILE=m4air113`，回退 `1.1.2` 用 `SPLASH_PROFILE=m4air112`，回退 `1.1.1` 用 `SPLASH_PROFILE=m4air111`，`1.0.1` 用 `m4air101`，`1.0.0` 用 `m4air100`，官方 Homebrew 1.8.2 用 `SPLASH_PROFILE=stock`。打开 ANE Prefill 用 `ANE=p3`（1.1.1 上 8K/32K 冷 TTFT 约 −12% / −20%；1.1.2-rc.1 上 8K 冷 TTFT 17.68 → 14.51 s，常驻 KV 降到约 114,688 tokens，见 [ANE Prefill 移植设计](ane-prefill-design.md) 与 [Splash-fast 实测](splash-fast-m4-air.md)）。可选运行时 LoRA 用 `SPLASH_LORA=omp`（默认关闭，使用独立缓存目录，见 [其他方案 9.1 节](alternatives.md)）。注意 `1.0.1` 升级到持久缓存格式 v3，旧的 `cache/splash` 中 v2 缓存不再复用；上游 1.9.2（`1.1.2`）还会先清空一次持久缓存，首次长会话需重建。

等价的核心命令：

```bash
splash serve \
  --model local/qwen4-unsloth-ud-q4-k-xl \
  --model-dir "$PWD/models/unsloth-qwen4-35b-a3b-gguf/UD-Q4_K_XL" \
  --draft-model "$PWD/models/dflash2-radixark" \
  --language-only --offline \
  --host 0.0.0.0 --port 18800 \
  --max-memory 24G --max-context 128K \
  --kv-format nvfp4 --cached-states exact \
  --persistent-cache --cache-dir cache/splash --max-cache-disk 24G \
  --served-model-name qwen4 --announce-served-name
```

参数理由：

- `--max-memory 24G`：32 GB Mac 上传更高会被压回 24 GiB；24G 给 macOS 留出空间。
- `--kv-format nvfp4`：本机 8K 下明显快于 int8（见下表）。
- `--cached-states exact`：bf16 state 实测会降低 16K 的草稿接受率，不用。
- `--persistent-cache`：跨重启保留前缀，热 TTFT 0.1–0.3 s。
- `--language-only`：把内存让给专家；本机只做文本。
- 其余参数（`--expert-file-cache`、`--verify-rows`、`--ple-memory`、`--ple-file-cache`、`--state-format`、`--max-concurrent-requests`）不传，用引擎默认值；本机实测都没有稳定收益（见第 6 节）。启动脚本提供同名可选环境变量，只用于 A/B 或排查。

注意：用 `bench-daily.sh` 构造 128K 输入时，实际 prompt 约 131,651 tokens，超过 128K 上下文的输入上限 131,071 tokens；测试 128K 输入需要用 `./scripts/start-plan-a.sh 256K` 启动（仍是同一个 Splash-fast 1.1.2 引擎）。

## 4. 结果（512 输出，temperature 0）

### 1.1.5：Unsloth UD-Q4_K_XL + Splash-fast 1.1.5（2027-01-01，ABBA）

配置：Splash-fast 1.1.5（1.1.4 + PR #1633 Chained MoE，默认 PM1 Copy Drafting，ANE 关闭）、`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`（Dynamic v3.5）、RadixArk DFlash2、`--max-memory 24G`、`--kv-format nvfp4`、`--cached-states exact`、`--language-only --offline`、128K 上下文、512 输出、`temperature=0`。ABBA 顺序 `1.1.4 → 1.1.5 → 1.1.5 → 1.1.4`，每遍独立服务/缓存。

| 输入 | 冷 Decode 1.1.4 → 1.1.5 | 冷变化 | 热 Decode 1.1.4 → 1.1.5 | 热变化 |
|---:|---:|---:|---:|---:|
| 8K | 42.20 → 50.50 tok/s | **+19.7%** | 52.35 → 55.70 tok/s | +6.4% |
| 32K | 43.40 → 47.10 tok/s | **+8.5%** | 44.85 → 38.40 tok/s | −14.4% |
| 64K | 47.50 → 50.30 tok/s | **+5.9%** | 39.40 → 48.90 tok/s | +24.1% |

冷 TTFT 均值：8K 20.13 → 20.39 s、32K 82.03 → 84.77 s、64K 169.43 → 176.62 s（热漂移内，需复测）；`--verify-rows all` 输出与 1.1.4 逐字一致。原始数据：`results/plan-a-fast114-vs-pr1633-abba.tsv`。

### 1.1.4 单轮基线：Unsloth UD-Q4_K_XL + Splash-fast 1.1.4（2027-01-01，单轮）

配置：Splash-fast 1.1.4（默认 PM1 Copy Drafting，ANE 关闭）、`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`（Dynamic v3.5，2026-12-28 更新）、RadixArk DFlash2、`--max-memory 24G`、`--kv-format nvfp4`、`--cached-states exact`、`--language-only --offline`、128K 上下文、512 输出、`temperature=0`。旧 `UD-Q4_K_M` 已删除。

| 输入 | 实际 prompt tokens | 冷 TTFT | 冷 Prefill | 冷 Decode | 冷接受率 | 热 TTFT | 热 Decode | 热接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 19.95 s | 417 tok/s | 49.5 tok/s | 0.584 | 0.10 s | 46.3 tok/s | 0.475 |
| 32K | 32,994 | 86.80 s | 380 tok/s | 36.1 tok/s | 0.386 | 0.24 s | 38.0 tok/s | 0.421 |

原始数据：`results/plan-a-fast114-q4kxl-8-32k-1r.tsv`。启动日志：128K 上下文常驻路由专家 **8,807 / 10,240（86%）**、PLE `per_layer_token_embd.weight` 10,986 MiB 从本地存储流式读取、`memory_governor.headroom` 约 648–874 MiB、`system_pressure=normal`、swap 约 201.69 MB；Prefill 专家读取命中率约 86.7%。

这是 **1 轮**冷/热烟测，不是三轮正式基线，且运行后 `pressure` 约 11–13%。相对旧 `UD-Q4_K_M`（1.1.2 三轮 8K/32K 冷 TTFT 18.15/76.48 s、冷 Decode 55.2/48.7 tok/s），新模型当前单轮速度偏低；主要可见差异是 Q4_K_XL 文件更大（36.62 GB vs 35.18 GB），常驻专家从旧版约 9,460 降到 8,807。Unsloth 官方给出的 v3.5 优势是质量/推理长度（Terminal Bench 4.1 等）；本机尚未做完整 Coding/Agent 质量回归，不能把官方提升当作本机实测结论。

- `ANE=p3` 8K 单轮：冷 TTFT **16.90 s**、Prefill **493 tok/s**、冷 Decode **48.2 tok/s**、接受率 **0.536**；热 TTFT 0.13 s、热 Decode **54.6 tok/s**、接受率 0.567；`/status` `ane_gdn.state=on`、pipelined true、2 条命令、120 次评估、0 次重算。原始数据：`results/plan-a-fast114-ane-p3-8k-1r.tsv`。
- 1.1.3 单轮烟测（8K/32K 冷 TTFT 21.64/81.77 s、冷 Decode 49.6/40.1 tok/s）保留在 `results/plan-a-fast113-q4kxl-8-32k-1r.tsv`；1.1.4 相比 1.1.3 增加上游 1.9.3 修复，单轮数字不能当作稳定版本收益。

### 1.1.2 基线：Unsloth UD-Q4_K_M + Splash-fast 1.1.2（2026-12-27，3 轮）

> 日常引擎现已升级为 **1.1.5**（1.1.4 + PR #1633）（1.1.2 + Sparrow PM1 Copy Drafting）；PM1 在纯重命名编码任务上 Decode 均值 **+18.0%**、最终输出 **6/6 一致**，见 [Splash-fast 第 3.12 节](splash-fast-m4-air.md)。下表保留 1.1.2 的 8K–128K 长上下文基线。

配置：Splash-fast `1.1.2-rc.1`（与正式 `1.1.2` 引擎代码相同）、`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`、RadixArk DFlash2、`--max-memory 24G`、`--kv-format nvfp4`、`--cached-states exact`、`--language-only --offline`、512 输出、`temperature=0`。8K/32K/64K 使用默认 128K 上下文；128K 输入（131,651 tokens）使用 256K 上下文。每档 3 轮冷请求（唯一 nonce）和紧接着的热请求；TTFT、Decode、接受率取中位数，Prefill 取 3 轮平均。

| 输入 | 实际 prompt tokens | 冷 TTFT | 冷 Prefill | 冷 Decode | 冷接受率 | 热 TTFT | 热 Decode | 热接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 18.15 s | 459 tok/s | 55.2 tok/s | 0.574 | 0.11 s | 57.4 tok/s | 0.598 |
| 32K | 32,994 | 76.48 s | 431 tok/s | 48.7 tok/s | 0.473 | 0.23 s | 49.5 tok/s | 0.462 |
| 64K | 65,912 | 159.70 s | 409 tok/s | 49.8 tok/s | 0.577 | 0.20 s | 55.4 tok/s | 0.573 |
| 128K | 131,651 | 358.37 s | 375 tok/s | 44.7 tok/s | 0.533 | 0.28 s | 44.8 tok/s | 0.547 |

三轮波动范围（冷）：8K TTFT 17.81–18.45 s / Decode 49.1–66.2 tok/s / 接受率 0.425–0.618；32K 75.73–77.29 s / 47.8–56.2 / 0.442–0.581；64K 158.39–166.08 s / 49.8–53.2 / 0.511–0.600；128K 332.78–362.82 s / 43.2–48.0 / 0.482–0.613。

测试过程：8K/32K/64K 在 128K 上下文下各 3 轮；把 128K 输入并入同一轮时三轮均被默认 128K 上下文拒绝（`prompt exceeds the context window: 131651 tokens > 131071 maximum input tokens`），无效行已从 `plan-a-fast112-unsloth-ud-q4-km-8-32-64k-3r.tsv` 剔除，随后用 `256K` 上下文单独重跑 128K 三轮。热状态：8K/32K 全程 `nominal`，64K 中段 `nominal → fair`，128K 从开始即 `fair`；历史 1.0.1 数据从 8K 起就是 `fair`。因此本表相对 1.0.1 的差值包含热状态差异，不能直接当作版本收益。与 `1.1.1` 的同热态 ABBA（8K/32K，顺序 `1.1.1 → 1.1.2-rc.1 → rc.1 → 1.1.1`，每遍清缓存）：8K 冷 TTFT 19.53 / 22.32 s vs 21.76 / 21.55 s（对称均值 20.93 vs 21.66 s），32K 90.34 / 93.55 s vs 91.23 / 89.67 s（91.95 vs 90.45 s），Prefill 400 vs 385 / 359 vs 365 tok/s，均在无风扇热漂移与接受率波动内，**没有稳定版本差异**（详见 [Splash-fast 第 3.11 节](splash-fast-m4-air.md)）；即上游 1.9.2 在本机 BF16 Prefill 下没有可测的单请求提速。启动日志：128K 上下文常驻路由专家 **9,460 / 10,240**（92%）、256K 上下文 **9,407 / 10,240**（91%），PLE 10,986 MiB 走 SSD；请求压力约 14–18%，swap 约 215 MiB，`system_pressure` normal。`--activations auto` 启动日志仍为 `bf16 throughout for this model on this GPU`。ANE 快速验证（`1.1.2-rc.1`，每模式一次 8K 冷请求）：off 17.68 s → P1 16.42 s → P3 14.51 s；P3 `/status` `ane_gdn` 为 `state: on`、`pipelined: true`、全部命令走流水线、0 次重算；默认仍关闭。质量/Coding 回归本轮未运行。

原始数据：`results/plan-a-fast112-unsloth-ud-q4-km-8-32-64k-3r.tsv`、`results/plan-a-fast112-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`、`results/plan-a-fast112-ane-8k-1r.tsv`、`results/plan-a-fast112-vs-111-abba.tsv`。

### 当前模型：Unsloth UD-Q4_K_M + Splash-fast 1.0.1（2026-12-23，3 轮）

配置：Splash-fast 1.0.1、`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`、RadixArk DFlash2、`--max-memory 24G`、`--kv-format nvfp4`、`--cached-states exact`、`--language-only --offline`、512 输出、`temperature=0`。8K/32K/64K 使用默认 128K 上下文；128K 输入使用 256K 上下文（引擎仍为 1.0.1）。每档 3 轮冷请求（唯一 nonce）和紧接着的热请求；TTFT、Decode、接受率取中位数，Prefill 取 3 轮平均。

| 输入 | 实际 prompt tokens | 冷 TTFT | 冷 Prefill | 冷 Decode | 冷接受率 | 热 TTFT | 热 Decode | 热接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 8,325 | 21.23 s | 390 tok/s | 55.8 tok/s | 0.556 | 0.10 s | 54.2 tok/s | 0.596 |
| 32K | 32,994 | 107.11 s | 320 tok/s | 41.6 tok/s | 0.437 | 0.28 s | 41.9 tok/s | 0.520 |
| 64K | 65,912 | 194.47 s | 341 tok/s | 49.6 tok/s | 0.568 | 0.20 s | 47.4 tok/s | 0.539 |
| 128K | 131,651 | 394.89 s | 337 tok/s | 45.3 tok/s | 0.570 | 0.30 s | 35.1 tok/s | 0.400 |

三轮波动范围（冷）：8K TTFT 21.23–21.60 s / Decode 47.8–58.4 tok/s / 接受率 0.447–0.616；32K 94.69–108.85 s / 31.4–47.1 / 0.336–0.619；64K 188.57–196.63 s / 41.9–50.4 / 0.486–0.596；128K 381.32–396.11 s / 34.3–47.6 / 0.483–0.627。

测试过程与失败重试：第一次以默认 128K 上下文测试 128K 输入返回 `400 context_length_exceeded`（`prompt exceeds the context window: 131651 tokens > 131071 maximum input tokens`），随后以 `start-plan-a.sh 256K` 重新运行 128K 三轮并成功；该失败请求不计入结果。运行期间服务初始 `thermal_state=nominal`，8K 第 2 轮末转为 `fair`，之后 32K/64K/128K 全程 `fair`，结束后为 `fair`。初始 128K 上下文 `/status`：常驻路由专家 **9,292 / 10,240**（90.7%）、PLE **10,986 MiB** SSD streaming、`memory_governor.headroom_bytes` 约 **877 MiB**；测试后 256K 上下文余量约 **168 MiB**，`system_pressure=normal`，swap 约 **418–426 MiB**。Swap/压力明细写入原始 TSV。质量/Coding 回归本轮未运行。

原始数据：`results/plan-a-fast101-unsloth-ud-q4-km-8-32-64-128k-3r.tsv`（8K/32K/64K + 128K 合并）；128K 在 256K 上下文下的单独原始文件：`results/plan-a-fast101-unsloth-ud-q4-km-128k-input-256k-ctx-3r.tsv`。

### 历史基线：QAT 5.2-bit MLX（模型已删除，历史对照）

中位数来自 `results/plan-a-daily.tsv`，每个尺寸 3 轮；128K/256K 是 320 输出 token 的单次长上下文样本。这些行是在 **Splash 1.8.0** 上测的；1.8.1 复测和 1.8.2 最新复测见下。以下 QAT 5.2-bit 结果仅作历史对照，不能和上面的 Unsloth `UD-Q4_K_M` 直接比较。

| 输入 | 冷 TTFT | 冷 Prefill | 冷 Decode | 热 TTFT | 热 Decode | 接受率 冷/热 |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 5.7 s | 384 tok/s | 47.4 tok/s | 0.10 s | 43.9 tok/s | 0.47 / 0.40 |
| 4K | 11.3 s | 374 tok/s | 47.9 tok/s | 0.11 s | 42.7 tok/s | 0.49 / 0.40 |
| 8K | 25.4 s | 327 tok/s | 46.4 tok/s | 0.11 s | 45.6 tok/s | 0.52 / 0.51 |
| 16K | 52.3 s | 316 tok/s | 41.5 tok/s | 0.21 s | 45.2 tok/s | 0.46 / 0.49 |
| 32K | 108.9 s | 303 tok/s | 37.2 tok/s | 0.31 s | 38.9 tok/s | 0.41 / 0.41 |
| 64K | 224.5 s | 294 tok/s | 42.8 tok/s | 0.21 s | 45.6 tok/s | 0.48 / 0.51 |
| 128K | 418.2 s | 315 tok/s | 27.8 tok/s | — | — | — |
| 256K | 981.1 s | 264 tok/s | 30.5 tok/s | — | — | — |

瓶颈是冷 prefill，不是 Decode：50K 约 2.5 分钟，128K 约 7 分钟，256K 约 16 分钟。Prefill 速度基本平稳（264–384 tok/s），所以 TTFT 几乎随实际输入长度线性增长。

### Splash 1.8.1 复测（4-bit PLE）

Homebrew 现在安装 1.8.1。同一模型、参数、128K 上下文；每个尺寸 2 轮，512 输出。

| 输入 | 冷 TTFT | 冷 Prefill | 冷 Decode | 热 TTFT | 热 Decode |
|---|---:|---:|---:|---:|---:|
| 8K | 22.4 s | 371 tok/s | 39.8 tok/s | 0.12 s | 38.2 tok/s |
| 16K | 48.9 s | 338 tok/s | 37.3 tok/s | 0.24 s | 39.1 tok/s |
| 32K | 105.2 s | 314 tok/s | 34.8 tok/s | 0.28 s | 42.2 tok/s |

1.8.1 下 4-bit PLE 正常工作，速度与 1.8.0 同区间。8K 比上面的 46.4/45.6 低，是会话/热降频波动，不是引擎退化；这台无风扇 Air 的单次波动为 ±20–40%。BF16 PLE 实验（必须用 1.8.1）见[这里](bf16-ple-experiment.md)；没有测到速度或质量收益，所以日常继续用 4-bit PLE。

### Splash 1.8.2 复测（256K 手动模式，3 轮）

服务使用 24G 预算、默认并发和 256K 手动上下文；8K/16K/32K/64K 各 3 轮，512 输出。TTFT 与 Decode 取中位数，Prefill 与接受率取均值：

| 输入 | 冷 TTFT | 冷 Prefill | 冷 Decode | 热 TTFT | 热 Decode | 接受率 冷/热 |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 22.29 s | 373 tok/s | 49.6 tok/s | 0.10 s | 51.3 tok/s | 0.525 / 0.532 |
| 16K | 53.38 s | 318 tok/s | 45.7 tok/s | 0.19 s | 48.5 tok/s | 0.515 / 0.520 |
| 32K | 121.69 s | 269 tok/s | 34.7 tok/s | 0.32 s | 34.1 tok/s | 0.399 / 0.426 |
| 64K | 259.94 s | 254 tok/s | 36.7 tok/s | 0.25 s | 31.2 tok/s | 0.475 / 0.402 |

测试开始时 `memory_pressure=normal`、`thermal_state=nominal`；8K 第 1 轮冷请求为 21.60 s TTFT / 385 tok/s Prefill / 47.6 tok/s Decode。22:22:47 起 `thermal_state` 进入 `fair`，16K–64K 全程在 `fair` 下完成，结束后恢复 `nominal`，同时 `memory_pressure` 变为 `warning`（余量约 689 MB）；64K 冷 Decode 实际波动 29.1–40.5 tok/s。因此 32K/64K 冷 TTFT 比历史 128K 正常状态基线慢约 12–16%，主要反映持续测试下的热状态，不是 1.8.2 回归。没有保留额外调优启动参数；本表就是默认启动配置的结果。原始数据：`results/plan-a-1.8.2-256k.tsv`。

### splash-fast 1.8.2-m4air.1（PR #1233，2026-12-18）

方案 A 默认引擎改为此 Splash-fast 发布版；它与官方 1.8.2 的唯一性能差异是 PR #1233 的 Qwen4 QSA Sparse Prefill 优化。两边同样使用 QAT 5.2-bit、128K、24G、NVFP4、RadixArk DFlash2、512 输出，ABBA 顺序各 2 轮冷/热：

| 输入 | 官方 1.8.2 冷 TTFT | PR #1233 冷 TTFT | 冷 Prefill：基线 → 候选 | 冷 TTFT 变化 |
|---|---:|---:|---:|---:|
| 32K | 96.94 s（88.26 / 105.63） | 91.94 s（89.69 / 94.20） | 343 → 359 tok/s（+4.7%） | **−5.2%** |
| 64K | 203.46 s（189.47 / 217.45） | 191.52 s（187.76 / 195.28） | 325.5 → 344.5 tok/s（+5.8%） | **−5.9%** |

热 TTFT 两边都约 0.18–0.37 s；热 Decode 差异主要来自 DFlash2 接受率波动（本次 0.341–0.679），不能归因于 PR。内存压力正常，swap 稳定在 276.31 MB。限制：每边仅 2 轮、无风扇漂移明显，且本轮没有跑完整 Coding/IAM 回归；结论是 5–6% 趋势的初步验证，不是永久质量认证。

### splash-fast 1.8.2-m4air.2（PR #1307/#1245/#1246/#1200/#1257/#1224/#1269/#1215-subset，2026-12-19）

在 `1.8.2-m4air.1` 基础上叠加 8 项上游开放优化 PR（现保留为 `SPLASH_PROFILE=m4air2` 回退）。与 `1.8.2-m4air.1` 的 ABBA 对照（128K、24G、NVFP4、RadixArk DFlash2、512 输出、同轮同尺寸 prompt 一致，测于代码等价构建 `1.8.2-m4air.2-rc1`）：

| 输入（真实 token） | 类型 | `m4air.1` TTFT | `m4air.2` TTFT | TTFT 变化 | `m4air.1` ms/cycle | `m4air.2` ms/cycle | cycle 变化 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8K (7,468) | 冷 | 20.87 s | **19.70 s** | **−5.6%** | 79.84 ms | **73.72 ms** | **−7.7%** |
| 8K (7,468) | 热 | 0.13 s | **0.11 s** | **−15.4%** | 70.54 ms | **65.32 ms** | **−7.4%** |
| 32K (30,233) | 冷 | 88.50 s | **84.46 s** | **−4.6%** | 73.53 ms | **71.24 ms** | **−3.1%** |
| 32K (30,233) | 热 | 0.18 s | 0.18 s | 0.0% | 71.78 ms | **69.06 ms** | **−3.8%** |
| 64K (60,470) | 冷 | 182.40 s | **178.44 s** | **−2.2%** | 73.73 ms | **72.41 ms** | **−1.8%** |
| 64K (60,470) | 热 | 0.17 s | 0.17 s | +3.0% | 73.56 ms | **72.74 ms** | **−1.1%** |

全部 12 组对比中单轮 Decode verify cycle 均值从 **73.83 降到 70.75 ms（−4.18%）**，并多出 11 个常驻路由专家槽（9,142 → 9,153 / 10,240）；本机 M4 GPU `MTL_SHADER_VALIDATION=1` 单测（`paged-attention-plan`、`gdn-metal`、`target-sampling`）和 4/4 功能烟测（`read_file`、`s3_list_objects`、IAM JSON、Go 修复）全部通过。

### splash-fast 1.8.2-m4air.3（ExpertStore 64 槽上限 + PR #1308 + 内联 BufferList，2026-12-19）

在 `1.8.2-m4air.2` 基础上叠加 `ExpertStore` 64 槽 staging 上限（回收 495 MiB 直接转给常驻路由专家：**9,153 → 9,417 / 10,240 槽**，89.4% → 92.0%）、PR #1308 FP32 Decode 融合和内联 `BufferList`，曾是方案 A 默认引擎，现由 `1.8.2-m4air.4`（独立版本号 `1.0.0`，代码相同）接替。与 `1.8.2-m4air.2` 的 ABBA 对照（128K、24G、NVFP4、RadixArk DFlash2、512 输出、`m4air.2 r1 → m4air.3 r1 → m4air.3 r2 → m4air.2 r2`，测于代码等价构建 `1.8.2-m4air.3-rc1`）：

| 输入（真实 token） | 类型 | `m4air.2` ms/cycle | `m4air.3` ms/cycle | cycle 变化 | 专家 SSD 读次（`2 → 3`） | 专家读取量 MiB（`2 → 3`） |
|---|---|---:|---:|---:|---:|---:|
| 8K (8,076) | 冷 | 69.99 ms | **65.44 ms** | **−6.51%** | 817 → **598** | 4,954 → **3,790** |
| 8K (8,076) | 热 | 66.36 ms | **63.62 ms** | **−4.13%** | 214 → **98** | 3,089 → **2,548** |
| 32K (31,892) | 冷 | 68.31 ms | **64.70 ms** | **−5.28%** | 184 → **99** | 3,466 → **2,415** |
| 32K (31,892) | 热 | 66.14 ms | **65.05 ms** | **−1.66%** | 112 → **60** | 3,518 → **2,417** |
| 64K (63,707) | 冷 | 68.89 ms | **68.75 ms** | **−0.22%** | 102 → **57** | 3,313 → **2,625** |
| 64K (63,707) | 热 | 68.21 ms | **68.07 ms** | **−0.21%** | 62 → 74 | 3,566 → **2,519** |

全部 12 组 ABBA 单轮 Decode cycle 均值下降 **67.99 → 65.94 ms（−3.01%）**（同热态 `fair` 稳态轮 r2 vs r2：**75.11 → 69.65 ms，−7.26%**），端到端 Decode 均值 **39.88 → 41.16 tok/s（+3.23%）**，专家 SSD miss 读次下降 **−33.9%**（读取量 −25.5%）。本机 M4 GPU `MTL_SHADER_VALIDATION=1` 单测（`expert-store`、`linear-plan`、`lora-projection`、`gdn-metal`、`target-sampling`）和 4/4 功能烟测全部通过。

### splash-fast 1.8.2-m4air.4（PR #1333 QSA 切片，2026-12-20）

在 `1.8.2-m4air.3` 基础上叠加上游 PR #1333 的长上下文部分，以独立版本号 `1.0.0`（引擎代码相同）发布，曾作为方案 A 默认引擎（现由 `1.0.1` 接替）：64 行 block-indexer Prefill 评分 + 多步 `scoreGroups`、12-bit 两遍 Radix Top-K（每行评分只读 2 遍而不是 3 遍，block ID 全程 `uint32`，支持 256K），以及流式 PLE Scratch 复用。同一 PR 里的 Fine-Row Decode 投影和 64-lane 并发改动没有合入。

端到端 32K/64K/128K ABBA 被无风扇热漂移主导（两边 Decode cycle 按运行顺序从 65 ms 升到 100 ms），所以版本差异改用 `attention-sweep` 内核基准测量：Qwen4 `q4` 形状、真实 QSA indexer、NVFP4 KV，每个 full-attention 层处理一个 2048 行 Prefill chunk，8 轮交替 ABBA，每轮取 5 次中位数。

| 历史长度 | 单层注意力合计（`.3 → .4`） | Block indexer（`.3 → .4`） | 输出摘要 |
|---|---:|---:|---|
| 32K | 60.8 → 58.4 ms（−3.9%） | 10.2 → 8.0 ms（−21.4%） | 逐位相同 |
| 64K | 72.0 → 68.0 ms（−5.6%） | 18.6 → 14.4 ms（−22.5%） | 逐位相同 |
| 128K | 92.8 → 84.5 ms（−9.0%） | 35.3 → 26.9 ms（−23.8%） | 逐位相同 |
| 256K | 130.2 → 113.2 ms（−13.1%） | 70.2 → 53.4 ms（−23.9%） | 逐位相同 |

只有 10 层 full-attention 走 QSA，估计端到端冷 TTFT 在 64K 约 −0.4%、128K 约 −0.6%、256K 约 −1.1%。Decode verify 的 indexer 耗时降 2–9%，只占一个 Decode cycle 的约 1%，Decode 在噪声内不变。本机 M4 GPU `MTL_SHADER_VALIDATION=1` 单测（`qwen4-kernels`，含 72 行 4K 与 256K / 65,536 block 的 QSA 用例；`expert-store`、`linear-plan`、`target-sampling`）和 256K 上下文 4/4 功能烟测全部通过。

为什么使用 Splash-fast、Prefix Cache 实践、`--activations auto` 负结果以及上游合并后的退休条件见 [Splash-fast：方案 A 的 M4 Air 运行时](splash-fast-m4-air.md)。原始数据：`results/plan-a-pr1233-ab.tsv`、`results/plan-a-m4air2-rc1-abba.tsv`、`results/plan-a-m4air3-rc1-abba.tsv`、`results/plan-a-m4air4-qsa-sweep.tsv`、`results/plan-a-m4air4-rc1-abba.tsv`、`results/plan-a-prefix-cache-practice.tsv`、`results/plan-a-activations-auto.tsv`、`results/plan-a-191-cand-vs-100-abba.tsv`、`results/plan-a-191-official-vs-cand-abba.tsv`、`results/plan-a-191-rc2-128k-3r.tsv`。

### splash-fast 1.0.1（对应上游 Splash 1.9.1，2026-12-22 转正）

`1.0.1` 是独立版本号，映射上游 Splash 1.9.1（`4250b866`）+ 默认关闭的 M4 测量钩子；移除了 rc1 中的 PR #1308。方案 A 实测（QAT 5.2-bit + RadixArk DFlash2 + NVFP4，24G、256K 手动上限）：

- 候选 `1.9.1-m4air.1-rc1` 相对 `1.0.0`：8K/32K/64K/128K 冷 TTFT 中位数 **20.38 / 88.59 / 184.93 / 386.74 s vs 23.39 / 98.68 / 203.09 / 416.69 s（−12.9% / −10.2% / −8.9% / −7.2%）**，冷 Prefill **410 / 375.5 / 358 / 340.5 vs 357 / 335 / 324.5 / 316 tok/s**。8K 冷 Decode 42.5 vs 51.7 tok/s（接受率 0.343 vs 0.491），其余尺寸冷 Decode 接近。
- `rc1` 相对官方 1.9.1：8K/32K/64K/128K 冷 TTFT 中位数 21.81 / 89.03 / 181.62 / 381.94 s vs 21.59 / 87.23 / 181.22 / 374.83 s（候选 +0.2% 至 +2.1%）；128K 冷 Decode 37.1 vs 44.8 tok/s、接受率 0.357 vs 0.456；#1308 在方案 A 没有 Prefill 收益。因此移除 #1308。
- `rc2`（仅官方 1.9.1 + M4 钩子）相对官方 1.9.1 的 128K 三轮对称 ABBA：冷 TTFT 中位数 **400.38 vs 410.69 s（−2.5%）**、冷 Prefill 329 vs 321 tok/s、冷 Decode **35.3 vs 36.3 tok/s**、冷接受率 **0.369 vs 0.363**；差异在无风扇热漂移/接受率波动内，无独立增益。swap 全程 428 MB，常驻路由专家 9,300 / 10,240。随后转正并定档 `1.0.1`；`1.0.0` 保留为 `SPLASH_PROFILE=m4air100` 回退。
- 代价与限制：持久缓存格式 v3，旧 v2 缓存需重建；输出不与 1.8.2 逐位一致；本轮只测速度/接受率，**未重跑 4 项功能烟测与输出质量回归**。原始数据见上列三份 TSV。


## 5. KV 格式 A/B（8K，512 输出）

以下为历史 QAT 5.2-bit 基线结果。

| KV | 冷 Decode | 热 Decode | 冷接受率 |
|---|---:|---:|---:|
| `nvfp4` | 50.8 tok/s | 57.9 tok/s | 0.55–0.70 |
| `int8` | 40.3 tok/s | 41.7 tok/s | 0.42–0.49 |

这是默认用 `nvfp4` 的原因。原始行：`results/plan-a-kv-nvfp4.tsv`、`results/plan-a-kv-int8.tsv`。

## 6. 调优实验（负结果）

以下为历史 QAT 5.2-bit 基线结果。

全部使用 256K 上下文、512 输出；每种配置都重启服务，并在同一时段跑基准。

| 配置 | 8K 冷 / 热 | 16K 冷 / 热 | 结论 |
|---|---|---|---|
| 默认 | 35.2 / 43.9 | 39.0 / 43.1 | 基线 |
| `--ple-file-cache on --ple-memory 512M --max-concurrent-requests 1` | 36.2–48.5 / 34.5–39.4 | 40.9 / 42.8 | 噪声，无稳定收益 |
| 上者 + `--state-format bf16` | 40.9 / 43.4 | **31.8 / 34.0** | ❌ 接受率 0.563 → 0.358 |

`--state-format bf16` 虽然把 state 减半，但恢复出的状态与 DFlash2 草稿失配，16K 明显掉速；已弃用。PLE 缓存/内存只把专家槽从 9,090 抬到 9,116，8K/16K 差异仍在波动范围内。原始数据：`results/plan-a-tuning.tsv`。

实际结论：**日常启动不要加这些调优参数**。这台无风扇 M4 已经接近带宽/量化上限。

### Splash 1.8.2 复测（Phollama 思路，8K 筛选，单轮）

参考 Phollama 的持久 Radix KV、MoE 专家缓存、文件缓存和线程余量思路，在 Splash 1.8.2 上逐一验证可对应的参数。每项都重启服务并使用隔离缓存目录，原始 `cache/splash` 未改动；除 `128K` 行外均为 256K、8K prompt、512 输出、单轮。筛选阶段没有候选超过基线，因此未继续做 32K/64K 多轮验证。

| 配置 | 冷 TTFT / Prefill / Decode | 热 TTFT / Decode | 专家槽位 | 结论 |
|---|---:|---:|---:|---|
| 默认基线 | 21.91 s / 380 tok/s / 50.5 tok/s | 0.10 s / 54.6 tok/s | 9,090 | 基线 |
| `--ple-file-cache on` | 22.38 s / 372 / 46.6 | 0.10 s / 48.4 | 9,090 | 文件缓存生效（约 12.8GB）但无收益 |
| `--weights auto` | 22.24 s / 374 / 49.1 | 0.10 s / 53.0 | 9,090 | 16-bit 投影转 Q8_0；无收益且增加质量风险 |
| `--max-context 128K` | 22.28 s / 374 / 46.1 | 0.10 s / 58.4 | 9,142 | 多 52 个专家槽，冷速度无收益；热 Decode 是单样本波动 |
| `--max-cache-disk 0` | 22.46 s / 371 / 44.0 | 0.17 s / 53.7 | 7,886→8,234 | 更差；失去持久缓存且专家槽减少 |
| `--expert-memory 19G` | 启动失败 | — | — | 强制加载全部 10,240 专家，上下文上限 32,753，无法满足 256K |
| `--expert-memory 18G` | 启动失败 | — | 9,478 | PLE 缓存降到 16 MiB（1 行），上下文上限 90,097，无法满足 256K |

补充：

- Splash 没有 Phollama 的 `--threads` 参数；`--gpu-share` 只是主动降 GPU 占空比，不是提速选项。
- `--sparse-kv-memory` 只影响溢写到 SSD 的长上下文 KV；日常 100K/128K 请求仍在常驻 KV 内，未纳入本轮筛选。
- `--cache-history-spacing` 影响长对话编辑/分支后的重算范围，不改变单次请求速度。
- 原始数据：`results/plan-a-tuning-1.8.2-default.tsv`、`-ple-file-cache.tsv`、`-weights-auto.tsv`、`-128k.tsv`、`-no-ssd-cache.tsv`；早期 1.8.0 数据仍为 `results/plan-a-tuning.tsv`。
- 2026-12-18 追加：`--activations auto` 在 M4 Air（GPU family 9）上启动日志为 `bf16 throughout for this model on this GPU`，8K/32K ABBA 与 `bf16` 无系统性差异；不采用。原始数据：`results/plan-a-activations-auto.tsv`；详见 [Splash-fast 说明](splash-fast-m4-air.md)。

### Splash-fast 1.0.1 + 当前 Unsloth 模型（2026-12-23）

- `--expert-file-cache on`：ABBA（8K/32K，各 2 遍）冷/热 TTFT 与 Decode 均无差异；专家 Decode 命中率本来就是 99.87%，没有 SSD 读可省。不采用。
- 上游 PR #1417（Apple9 register tile 融合 Hyper-Connection）：本机 GPU 逐位测试通过，但每周期 GPU 时间 70.77 vs 71.12 ms，无可测收益。不采用。
- 默认 `--verify-rows auto` 下 greedy 输出每次可能不同；`--verify-rows all` 下可复现。比对输出用 `all`，日常用默认。
- 详见 [Splash-fast 第 3.7 节](splash-fast-m4-air.md)；原始数据：`results/plan-a-fast101-expert-file-cache-abba.tsv`、`results/plan-a-fast101-vs-pr1417-rc-abba.tsv`、`results/plan-a-fast101-vs-pr1417-rc-greedy-probe.tsv`。

## 7. 真实 Agent 使用

48–86K 真实 prompt、12 个 tools、`reasoning_effort` high/xhigh：

- 48K/49K 前缀命中：TTFT **1.2–2.9 s**，Decode **35–57 tok/s**。
- 无缓存：50K 以上首字分钟级；尽量保持 system prompt 和工具列表稳定。
- 工具调用：参数 JSON 合法，工具结果回填通过。
- IAM Policy / SCP：JSON 合法，`jq` 可校验。
- 代码生成：可运行，但一次 3 个 unittest 里有 1 个断言与自身规格矛盾。不要把模型自己写的测试当证明。
- Thinking：默认开启，会吃小 `max_tokens`；≤256 时可能空回答或没有 tool_call。工具任务至少给 800–1,000 tokens。

## 8. 限制

以下为历史 QAT 基线限制；2026-12-23 当前 Unsloth 测试的内存/热状态见第 4 节。

- 24 GiB 工作集上限：128K 时 `pressure=warning`，余量约 0.9 GiB；浏览器或 Docker 会让请求等待。
- 无风扇：持续压测进入 `thermal_state=fair`。
- 冷长上下文不可交互；256K 是批处理模式，不适合日常。
- DFlash 接受率在 0.36–0.65 波动，同一配置下 Decode 也能差 ±20–40%。
