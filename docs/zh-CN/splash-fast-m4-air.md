# Splash-fast：方案 A 的 M4 Air 引擎分支

> English: [Splash-fast M4 Air runtime](../en/splash-fast-m4-air.md)

## 1. 它是什么

**Splash-fast** 是 [incoai/splash](https://github.com/incoai/splash) 的非官方 fork：

- 仓库：<https://github.com/flying1574/splash-fast>
- 长期分支：`m4-air-qwen4`
- 当前发布：`1.8.2-m4air.1`（预发布，不是上游正式版）
- 发布页：<https://github.com/flying1574/splash-fast/releases/tag/1.8.2-m4air.1>
- 归档：`splash-1.8.2-m4air.1-arm64-macos26.tar.gz`
- SHA-256：`608d7e622fbb1b0c5374b77f1aa2eb5d05685e108f5ec8be5574d902cd93e1ff`

内容来源：

1. 上游 **Splash 1.8.2**；
2. 上游开放 PR [#1233](https://github.com/incoai/splash/pull/1233)（Qwen4 QSA Sparse Prefill 的 per-part block list 优化，提交 `aabfb326`）；
3. fork 自己的 M4 Air profiling / A/B 钩子和测量记录。默认关闭，不改变日常推理行为。

归档是 arm64 macOS 26 运行时包（含内嵌 Python、启动器、引擎与 Metal 库），**不含模型权重**。解压后它是一个自包含的运行时目录，不是 Homebrew bottle。

## 2. 为什么方案 A 默认用它

| 原因 | 证据 |
|---|---|
| 直接针对当前瓶颈 | 方案 A 在 QAT 5.2-bit + NVFP4 KV + RadixArk DFlash2 下，PR #1233 在 32K/64K 冷 Prefill 上实测下降约 5–6% TTFT |
| 不换模型、KV 或草稿 | 只替换 Splash 引擎；模型、DFlash2、128K、24G、NVFP4 KV 与启动参数都不变 |
| 可回退 | 官方 Homebrew 1.8.2 保持不动，`SPLASH_PROFILE=stock` 可立即切回 |
| 上游仍在审核 | PR #1233 尚未合并；fork 发布版把已验证的补丁固定下来，方便日常使用和继续做 A/B |
| 不是永久替代 | 上游合并 PR #1233 或发布 1.8.3 后，重新对比，官方达到或超过当前 fork 就切回官方 |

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
# 默认：1.8.2-m4air.1（PR #1233 + M4 fork 构建）
./start-A.sh

# 回退官方 Homebrew 1.8.2（需先 brew install incoai/tap/splash）
SPLASH_PROFILE=stock ./start-A.sh

# 检查解析结果
./start-A.sh --print-config
```

公开仓库的 `scripts/start-plan-a.sh` 也支持同样两个 profile；先下载并解压 release 到 `engines/splash-1.8.2-m4air.1/`：

```bash
DL=splash-1.8.2-m4air.1-arm64-macos26.tar.gz
mkdir -p engines/splash-1.8.2-m4air.1
curl -fL -o "/tmp/$DL" "https://github.com/flying1574/splash-fast/releases/download/1.8.2-m4air.1/$DL"
curl -fL -o "/tmp/$DL.sha256" "https://github.com/flying1574/splash-fast/releases/download/1.8.2-m4air.1/$DL.sha256"
(cd /tmp && shasum -a 256 -c "$DL.sha256")
tar -xzf "/tmp/$DL" -C engines/splash-1.8.2-m4air.1 --strip-components=1
```

## 7. 推广/退休条件

继续使用 fork 的前提：

- 32K/64K 冷 TTFT 相对官方仍有约 3–5% 以上稳定提升；
- Decode、接受率、内存压力不恶化；
- 工具调用、IAM JSON、Go 修复和真实 Coding 任务通过回归；
- 没有比官方 1.8.2 更严重的稳定性问题。

上游合并 PR #1233 或发布 1.8.3 后，先用 `SPLASH_PROFILE=stock` 做同条件对比；官方达到或超过 fork 时，切回官方并删除 `engines/splash-1.8.2-m4air.1/`，不要在 fork 上继续堆叠本地补丁。
