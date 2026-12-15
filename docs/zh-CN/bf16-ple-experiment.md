# BF16 PLE 实验（质量优先，未采用）

> English: [BF16 PLE experiment](../en/bf16-ple-experiment.md)

**问题：** 方案 A 的 20.5B N-gram PLE 当前是 affine 4-bit（g32、BF16 scales/biases）。把它反量化成 BF16 能否提升质量？速度代价多少？

**结论：** BF16 PLE 只能在 **Splash 1.8.1+** 上运行，1.8.0 会直接拒载。在 1.8.1 下，现有探针看不到质量提升，速度在噪声范围内，模型多 26 GiB、PLE 缓存多 0.4 GiB。因此日常方案 A 继续用 4-bit PLE；实验副本已删除。

## 1. 转换内容

QAT 模型的 PLE 张量：

```text
language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.N.weight  U32  [1250028, 16]
...scales  BF16 [1250028, 4]
...biases  BF16 [1250028, 4]
```

- 128 个分片，**160,003,584 行**，每行 128 个值。
- Affine 4-bit、group size 32：64 B codes + 8 B scales + 8 B biases = **80 B/行**。
- 原表 **11.92 GiB**。
- 反量化 `value = code * scale + bias`，输出 BF16：**256 B/行**，表变 **38.15 GiB**。
- 模型副本从 35 GiB 增到 **60.69 GiB**。

## 2. 引擎兼容性

- **Splash 1.8.0** 拒载：

```text
...ngram_embedding.shards.0 is unquantized; Splash loads quantized projections
```

- **Splash 1.8.1** 可以正常加载并服务。Homebrew tap 已提供 1.8.1。这是实验能跑起来的前提；4-bit PLE 在 1.8.0/1.8.1 都能工作。

## 3. 同引擎速度对比（Splash 1.8.1）

128K、`nvfp4` KV、512 输出、temperature 0。8K/16K 为 3 轮中位，32K 为 2 轮；两个模型使用相同草稿、预算和机器。

| 输入 | 4-bit PLE 冷 / 热 Decode | BF16 PLE 冷 / 热 Decode | 4-bit 冷 TTFT / Prefill | BF16 冷 TTFT / Prefill |
|---|---:|---:|---:|---:|
| 8K | 39.8 / 38.2 tok/s | 39.0 / 44.7 tok/s | 22.4 s / 371 tok/s | 23.4 s / 356 tok/s |
| 16K | 37.3 / 39.1 tok/s | 36.5 / 38.6 tok/s | 48.9 s / 338 tok/s | 53.6 s / 308 tok/s |
| 32K | 34.8 / 42.2 tok/s | 未测 | 105.2 s / 314 tok/s | 未测 |

- 冷 Decode 基本持平，4-bit 在 8K/16K 还高约 2%。
- BF16 的 8K 热中位更高，但三轮是 **44.7 / 38.3 / 53.1**，中位被一次快样本拉高。
- 这轮 BF16 的冷 TTFT/Prefill 没有更快；更早的 BF16 轮次曾快 9–15%，说明差异在热降频/会话噪声内。
- 没有稳定的速度理由选 BF16。

## 4. 运行成本

| 项 | 4-bit PLE | BF16 PLE |
|---|---:|---:|
| PLE 表 | 11.92 GiB | **38.15 GiB** |
| 模型副本 | 35 GiB | **60.69 GiB** |
| PLE 行缓存（auto） | ~216 MiB | **~596 MiB**（2M 行） |
| 专家槽 | 9,090–9,142 | **8,929** |
| Decode 专家命中率 | ~99.1% | ~98.2% |
| PLE stage p50 | ~1.0 ms | ~1.0 ms |

PLE 行缓存不跨重启持久化，命中率随当前会话变化。基准会话里 BF16 达到 prefill 93.4% / decode 68.4%，重启并跑短测后降到 57.9% / 42.7%。不要拿单次命中率下结论。

## 5. 质量探针

| 探针 | 4-bit PLE | BF16 PLE |
|---|---|---|
| OpenAI 工具调用 + 结果回填 | 通过 | 通过 |
| IAM 最小权限 JSON | 通过（最终 1.8.1 轮 4/4） | 通过 |
| SCP JSON | 通过 | 通过 |
| 10 题 AWS/Terraform/Git/Python 小测 | 实际 10/10 | 实际 10/10 |

两边的答题实质相同；两边各出现的一次 “FAIL” 都是评分正则过严，把正确的 `ss -tlnp` 判错。更早 4-bit 有一次 IAM 空回答（thinking 预算），重测即通过，不能当作 PLE 质量差异。

**质量结论：** BF16 PLE 在数值上更保真，但这组探针看不出质量提升。要判断是否值得切换，需要更大的知识/召回测试集（稀有实体、长尾事实、多轮回忆），10 题烟测不够。

## 6. 决策

- 日常方案 A 保持 **4-bit PLE**：模型更小、专家槽更多、没有测到质量损失、速度也没有损失。
- Splash 保持 **1.8.2**；本实验在 1.8.1 上完成，以后重做 BF16 PLE 实验时仍可使用该版本。
- 60.69 GiB 的 BF16 副本及测试缓存已删除，只保留方案 A。

## 7. 如果要重做

1. 转换所有 PLE 分片；另外保留 4-bit 权重作为对照。
2. 更新 safetensors index：删除 PLE 的 `.scales`/`.biases`，保留 `.weight`。
3. 从 `config.json` 删除 PLE 分片的 `quantization` 条目，其他配置不动。
4. 用独立端口、Splash 1.8.1 启动副本；1.8.0 会拒载。
5. 真正跑一个知识/召回集再决定是否替换日常模型；10 题烟测无法区分 4-bit 和 BF16 PLE。
