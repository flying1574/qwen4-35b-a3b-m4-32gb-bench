# Muse Glimmer 1.5 30B：M4 Air 32GB 实测（Splash-fast 1.1.4）

> English: [Glimmer 1.5 test](../en/glimmer-1.5-test.md)

2027-01-01 在 M4 MacBook Air 32GB 上，用 **Splash-fast 1.1.4** 实测了 `Muse-Glimmer-1.5-30B`。这是 **30B Dense** 模型，不是 Qwen4 的 MoE；速度明显慢于方案 A，但工具调用和视觉路径都正常。

> **后续决定（2027-01-02）：** 已停止 Muse Glimmer 方向；PR #1609（`--ane-layers`）的评估取消，未生成 prepared layers、无测试数据。本页仅保留 1.1.4 的历史实测，Muse Glimmer 不作为方案 A/B 候选。

## 1. 配置与下载

- 引擎：Splash-fast `1.1.4`（上游 Splash 1.9.3，默认关闭 ANE GDN Prefill）
- 主模型：`unsloth/Muse-Glimmer-1.5-30B-GGUF` → `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`（约 15.7 GB，SHA-256 `638b1439d64b9c1e1eebc0d04d492f6dc7d23ee42342f1182dc9b97c1c0d5f80`）
- 视觉塔：`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`（2.06 GB，SHA-256 `a1e36d07f41636476e8330be0e78b2c49e69c5e870ed48ef67b62b31c980dc35`）
- 草稿：`meta-models/Muse-Glimmer-1.5-30B-assistant`（BF16 `model.safetensors` 5.54 GB，SHA-256 `472893c30f8df89d50cd91d641357e98966ba8ba5da94a2a8ed0655ca1ca5152`）
- 未使用 `unsloth` 仓库里的 `dflash-*.gguf`：Splash 1.9.3 的 Muse Glimmer draft 只支持 `meta-models/...-assistant`（BF16/INT4 目录）
- 启动参数：`--max-memory 26G`（Splash 自动压到 24 GiB）、`--max-context 128K`、`--kv-format int8`、`--max-concurrent-requests 1`、`--mmproj .../mmproj-Q8_0.gguf`、`--draft-model .../assistant`、`--default-reasoning-effort high`
- 模型目录：`models/muse-glimmer-1.5-30b/`（本机实测路径）

启动状态：权重加载约 6.96 秒；ANE FFN split 自动启用（`ane_ffn.state=split`，share 0.974，校准 134.6 秒，1024 行 72.8 ms vs GPU 单独 269.5 ms）；首次整体启动约 3 分钟。运行后 `/status`：charged 约 20.7 GB、headroom 约 3.2 GB、`system_pressure=normal`、swap 193.69 MB、`vision=true`。

## 2. 速度（512 输出，1 轮，默认 high reasoning）

原始数据：`results/glimmer-1.5-fast114-2-8-32k-1r.tsv`。

| 输入 | 实际 prompt | 冷 TTFT | 冷 Prefill | 冷 Decode | 冷接受率 | 热 TTFT | 热 Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2K | 1,763 | 8.92 s | 198 tok/s | 15.4 tok/s | 0.405 | 0.59 s | 15.2 tok/s |
| 8K | 6,341 | 45.75 s | 139 tok/s | 12.2 tok/s | 0.403 | 0.64 s | 11.9 tok/s |
| 32K | 24,821 | 213.67 s | 116 tok/s | 10.9 tok/s | 0.389 | 1.24 s | 11.2 tok/s |

对比方案 A（Qwen4-35B-A3B UD-Q4_K_XL，1.1.4，8K/32K 单轮，见 `plan-a-qat-splash.md`）：8K 冷 TTFT 19.95 s / Prefill 417 tok/s / Decode 49.5 tok/s；32K 冷 TTFT 86.80 s / Prefill 380 tok/s / Decode 36.1 tok/s。Glimmer 的 Prefill 约 1/3、Decode 约 1/4，原因是 30B Dense 每 Token 都要读取整份权重，而 Qwen4 是每 Token 只激活约 3B 参数的 MoE。热缓存恢复很快（0.59–1.24 s）。

## 3. 功能测试

- **中文基础问答（`reasoning_effort=low`）**：176 prompt / 508 completion，Decode 13.23 tok/s，总耗时 41.3 s；正确解释 IAM 最小权限并给出 S3 最小权限 Policy（`s3:ListBucket` 前缀条件 + 对象级动作限制）。
- **高推理预算注意**：`reasoning_effort=high`、`max_tokens=512` 时 509 个 Token 全用于 reasoning，最终 `content` 为空；需要增大 `max_tokens` 或使用 `low/medium`。模型原始默认是 `xhigh`。
- **编程（low）**：186 prompt / 238 completion，Decode 17.85 tok/s，总耗时 16.57 s；生成的递归 `strip_strings` 通过本地断言测试。
- **工具调用（low）**：678 prompt / 75 completion，Decode 20.71 tok/s，总耗时 8.63 s；正确返回 `get_weather({"city":"上海"})`，`finish_reason=tool_calls`。
- **视觉**：生成写着 `HELLO MUSE 42` 的 PNG 图片，模型识别结果为 `HELLO MUSE 42`；284 prompt / 51 completion，Decode 20.97 tok/s，总耗时 8.19 s。说明 `mmproj-Q8_0` + Pixtral/Glimmer 视觉路径工作正常。

## 4. 结论

- Glimmer 可以作为**质量/工具调用/视觉对照模型**，但 **不适合替代方案 A 作为 M4 Air 日常高速模型**。
- 日常快速问答建议 `reasoning_effort=low/medium` 并给足 `max_tokens`；复杂任务再用 `high/xhigh`。
- `dflash-*.gguf` 不要用于 Splash；需要 draft 时用 `meta-models/Muse-Glimmer-1.5-30B-assistant` 或 `...-INT4-assistant`。
- 模型保留在移动硬盘 `models/muse-glimmer-1.5-30b/`，方案 A/B 默认不变。
