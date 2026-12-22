# Raw results / 原始结果

Plan A TSVs are tab-separated and were produced by `scripts/bench-daily.sh` on the machine described in `docs/en/hardware-and-methodology.md` (中文：[硬件与测评方法](../docs/zh-CN/hardware-and-methodology.md)); the OXIL and LiteRT TSVs came from one-off adapted harnesses with the same log corpus, 512 output tokens and temperature 0.

| File | Content |
|---|---|
| `plan-a-daily.tsv` | Plan A，2K–64K，3 轮，512 输出；文档中的中位数来源 |
| `plan-a-1.8.2-256k.tsv` | Plan A，Splash 1.8.2，256K 手动上下文，8K–64K，3 轮，512 输出；冷/热、TTFT、Prefill、Decode、接受率与内存压力 |
| `oxil-0.1.7-qat5.2-24g.tsv` | OXIL 0.1.7 加载方案 A QAT 5.2-bit + RadixArk DFlash2；8K/32K/64K/128K 单轮，512 输出，`reasoning_effort=high`，24G ceiling、TQ4 KV、PLE mmap、MTP off |
| `oxil-0.1.10-qat5.2-auto26g.tsv` | OXIL 0.1.10 加载方案 A QAT 5.2-bit + RadixArk DFlash2；8K/32K/64K/128K 单轮，512 输出，`reasoning_effort=high`，默认 auto 26 GiB ceiling（32 GiB 机器），TQ4 KV、PLE mmap、MTP off、Direct Metal 4 Decode；64K/128K 冷 Prefill 峰值内存约 27.7–28.0 GB 且 `memory_pressure=hard` |
| `oxil-0.1.10-qat5.2-24g.tsv` | OXIL 0.1.10 同配置但 `--memory-ceiling-gib 24`；8K/32K 完成，64K/128K 被内存守卫拒绝（rc=1，SSE `memory ceiling reached (23.14 GiB / 24.00 GiB)`） |
| `litert-q3-daily.tsv` | LiteRT-LM 0.21.0.dev20261213 + Qwen4 Q3 Balanced；8K/16K/32K/64K/128K 单轮，512 输出，`reasoning_effort=none`；冷=新会话，热=同会话追加多轮 KV；TTFT/Prefill/Decode/RSS/swap |
| `anemll-forge-iq2s-daily.tsv` | Anemll Forge 0.2.1（qwen4-35B）+ GSQ-RCO IQ2_S + ANE ShExp + MTP5；8K/32K/64K 单轮，512 输出，`reasoning_effort=none`，128K 上下文；TTFT/Prefill/Decode/内存空闲百分比/swap |
| `anemll-forge-quality.json` | Anemll Forge 工具调用（read_file、s3_list_objects）、IAM 策略 JSON、Go 越界修复功能烟测；4/4 通过（关闭思考，足够输出预算） |
| `plan-a-kv-nvfp4.tsv` | Plan A，8K，`nvfp4` KV，3 轮 |
| `plan-a-kv-int8.tsv` | Plan A，8K，`int8` KV，3 轮 |
| `plan-a-tuning.tsv` | 256K A/B：基线 vs PLE 缓存 vs `--state-format bf16`；增加了 `config` 列 |
| `plan-a-tuning-1.8.2-default.tsv` | Splash 1.8.2 调优基线：256K、8K、单轮，512 输出 |
| `plan-a-tuning-1.8.2-ple-file-cache.tsv` | Splash 1.8.2 `--ple-file-cache on`：256K、8K、单轮，512 输出 |
| `plan-a-tuning-1.8.2-weights-auto.tsv` | Splash 1.8.2 `--weights auto`：256K、8K、单轮，512 输出 |
| `plan-a-tuning-1.8.2-128k.tsv` | Splash 1.8.2 `--max-context 128K`：8K、单轮，512 输出 |
| `plan-a-tuning-1.8.2-no-ssd-cache.tsv` | Splash 1.8.2 `--max-cache-disk 0`（关闭 SSD 缓存）：128K、8K、单轮，512 输出 |
| `plan-a-radixark-1.8.2-128k.tsv` | Splash 1.8.2 + RadixArk DFlash2：128K、8K/64K、3 轮，512 输出，独立临时缓存 |
| `plan-a-inco-dflash2-1.8.2-128k.tsv` | Splash 1.8.2 + Inco DFlash2：128K、8K/64K、3 轮，512 输出，独立临时缓存 |
| `unsloth-ud-q4-km-1.8.2-128k.tsv` | Unsloth Qwen4-35B-A3B-GGUF UD-Q4_K_M + Splash 1.8.2：128K、8K/16K/32K/64K、各 3 轮冷热，512 输出，RadixArk DFlash2，独立临时缓存 |
| `unsloth-ud-q4-km-quality.json` | 同配置工具调用（read_file、s3_list_objects）、IAM 策略 JSON、Go 越界修复功能烟测；4/4 通过 |
| `unsloth-ud-q4-km-1.8.2-256k-longctx.tsv` | Unsloth UD-Q4_K_M 同配置长上下文复测：272K 临时上限；64K/128K 各 3 轮，256K 2 轮，512 输出，冷热、TTFT、Decode、接受率、压力与 swap |
| `unsloth-ud-q4-km-rerun-128k-5r.tsv` | Unsloth UD-Q4_K_M 关闭其他进程后的稳定性复测：128K、8K/16K/32K/64K 各 5 轮冷热，512 输出，RadixArk DFlash2，独立临时缓存；模型、缓存与服务已删除 |
| `ista-q3k-1.8.2-128k.tsv` | ISTA GSQ-RCO Q3_K + Q8_0 n-gram + Splash 1.8.2：128K 上下文，8K/16K/32K/64K 各 3 轮冷热，512 输出，RadixArk DFlash2，独立临时缓存 |
| `ista-q3k-quality.json` | 同配置工具调用（read_file、s3_list_objects）、IAM 策略 JSON、Go 越界修复功能烟测；4/4 通过 |
| `ista-iq3xxs-1.8.2-128k.tsv` | ISTA GSQ-RCO IQ3_XXS + Q8_0 n-gram + Splash 1.8.2：128K 上下文，8K/16K/32K/64K 各 3 轮冷热，512 输出，RadixArk DFlash2，独立临时缓存；测试模型与缓存已删除 |
| `ista-iq3xxs-quality.json` | 同配置工具调用、IAM JSON、Go 修复烟测 **3/4**（read_file 拒绝调用工具）；含 read_file 两次提示回复的证据 |
| `strata-0.2.33-compact-mtp-128k.tsv` | Strata 0.2.33 Metal 0.1.83 + Compact v3 + PLE-Q4 + MTP：2K/8K 冷热，512 输出，128K；TTFT/Decode/Prefill/接受率来自 SSE 解析与引擎日志；2K/8K 已判 No-Go，未测 16K/32K |
| `plan-a-pr1233-ab.tsv` | 官方 Splash 1.8.2（`base`）vs splash-fast 1.8.2-m4air.1 / PR #1233（`pr1233`）：32K/64K、ABBA 顺序各 2 轮冷热，512 输出，128K、24G、nvfp4、RadixArk DFlash2、独立临时缓存；含 `variant` 列 |
| `plan-a-prefix-cache-practice.tsv` | Splash 1.8.2 前缀缓存实践：约 35.8K prompt、128 输出；冷请求、固定前缀+新后缀两轮、改动开头前缀、完全重复；记录 cached_tokens/TTFT/Decode/输出摘要 |
| `plan-a-activations-auto.tsv` | splash-fast 1.8.2-m4air.1：`--activations bf16`（`bf16`）vs `--activations auto`（`auto`），8K/32K、ABBA 各 2 轮冷热，512 输出；M4 上 auto 实际仍为 bf16，无收益 |
| `polystrata-0.1.63-metal-qwen4-ud-iq2_xs-dflash2-128k.tsv` | PolyStrata 0.1.63（`strata-poly` Metal，commit `b5605db`）+ Qwen4 GGUF UD-IQ2_XS + RadixArk DFlash2：8K/16K/32K 各 2 轮冷热，512 输出，128K，`--kv q8_0`，端口 18830；全部 10,240 专家驻留 9.6 GiB；12 个基准请求 + 2 个烟测请求全部完成，已判 No-Go，测试环境已删除 |
| `plan-a-m4air2-rc1-abba.tsv` | splash-fast `1.8.2-m4air.1`（`m4air1`）vs `1.8.2-m4air.2-rc1`（`m4air2`，与正式 `1.8.2-m4air.2` 代码等价）：8K/32K/64K（7.5K/30.2K/60.5K token）ABBA 各 2 轮冷热，512 输出，128K、24G、nvfp4、RadixArk DFlash2；含 `variant`、`thermal`、`out_sha` 列；冷 TTFT 降 2.2–5.6%、单轮 cycle 均降 4.18%，已转正为 `1.8.2-m4air.2` |
| `plan-a-m4air3-rc1-abba.tsv` | splash-fast `1.8.2-m4air.2`（`m4air2`）vs `1.8.2-m4air.3-rc1`（`m4air3`，与正式 `1.8.2-m4air.3` 代码等价）：8K/32K/64K（8.1K/31.9K/63.7K token）ABBA 各 2 轮冷热，512 输出，128K、24G、nvfp4、RadixArk DFlash2；常驻路由专家 9,153 → 9,417 槽，专家 SSD 读次 −33.9%，单轮 cycle 均值 −3.01%（同热态 `fair` −7.26%），已转正为 `1.8.2-m4air.3` |
| `plan-a-m4air4-qsa-sweep.tsv` | `attention-sweep` 内核基准：`1.8.2-m4air.3`（`m4air3`）vs `1.8.2-m4air.4-rc1`（`m4air4`，与正式 `1.8.2-m4air.4` 代码等价），Qwen4 `q4` 形状、真实 QSA indexer、nvfp4 KV，32K/64K/128K/256K 历史，prefill（2048 行 chunk）与 verify，8 轮交替 ABBA；列 `pass, arm, history, kind, fused_ms, indexer_ms, score_ms, select_ms, attn_ms, list_entries, digest`；indexer −21% ~ −24%，输出摘要逐位相同，已转正为 `1.8.2-m4air.4` |
| `plan-a-m4air4-rc1-abba.tsv` | 端到端 32K/64K/128K 冷热 ABBA（`m4air3 r1 → m4air4 r1 → m4air4 r2`，最后一轮 `m4air3 r2` 未完成），512 输出，128K、24G、nvfp4、RadixArk DFlash2；两边 Decode cycle 按运行顺序从 65 ms 升到 100 ms，被无风扇热漂移主导，不用于估算版本差异，仅作记录；列 `variant, round, size, kind, prompt_tokens, completion_tokens, ttft_s, prefill_tps, decode_tps, srv_decode_tps, tok_per_cycle, ms_per_cycle, ple_stage_ms, ple_read_mb, thermal, pressure` |
| `plan-a-lora-harness-hub-ab.tsv` | harness-hub LoRA 第一轮（2026-12-19，splash-fast `1.8.2-m4air.3`）：`base`、`pi`（pi-adapted）、`omp`（omp-adapted-xhigh-preview）；`phase=A` 为 8K/32K/64K 冷热固定 512 输出，`phase=B` 为自然结束任务（工具调用、Go 修复、IAM JSON）；128K、24G、nvfp4、RadixArk DFlash2，`reasoning_effort=xhigh`，temperature 0 |
| `plan-a-lora-harness-hub-natural.json` | 同一轮的原始响应摘要（9 个自然结束任务的 token、墙钟、finish_reason）与 4K 快速 ABBA 结果 |
| `plan-a-lora-pi-omp-ab.tsv` | harness-hub pi-adapted LoRA 第二轮（2026-12-21，`1.8.2-m4air.4`）：omp 19.8.6 非交互真实 agent 任务（分页修复、TTL+LRU 缓存、IAM 策略），`base → pi → pi → base`，每轮新服务与新缓存；成功 = fixture `unittest` 通过且测试文件未改；列 `arm, round, task, success, tests_untouched, wall_s, requests, output_tokens, input_tokens_sum, cached_tokens_sum, ttft_sum_s, decode_tps_wavg, tok_per_cycle_wavg, omp_rc, thermal_end, mem_end, plan_a_released`（Decode 与 tok/cycle 按输出 token 加权） |
| `plan-a-lora-omp-preview-omp-ab.tsv` | harness-hub omp-adapted-xhigh-preview LoRA 第三轮（2026-12-21，`1.8.2-m4air.4`）：与 `plan-a-lora-pi-omp-ab.tsv` 相同的 3 个 omp 任务与列，`base → omp → omp → base`；文档中的无 LoRA 均值合并了本文件与 `plan-a-lora-pi-omp-ab.tsv` 的 base 行 |
| `plan-a-lora-omp-preview-long-ab.tsv` | omp-preview 第四轮长上下文 ABBA（2026-12-21，`1.8.2-m4air.4`）：64K/128K（71,555 / 142,876 token）× cold/hot/needle，512 输出，`reasoning_effort=xhigh`，256K 上限、24G、nvfp4、RadixArk DFlash2，`base → omp → omp → base`，每轮新服务与新缓存；列 `arm, round, size_k, kind, prompt_tokens, cached_tokens, completion_tokens, ttft_s, prefill_tps, decode_tps, tok_per_cycle, drafted, accepted, accept_rate, wall_s, needle_ok, thermal_start, thermal_end, cooldown_s, mem_pressure, swap, plan_a_released`（`needle_ok` 只对 needle 行有值，`cooldown_s` 为冷请求前等待回到 `nominal` 的秒数） |
| `plan-a-190-threeway-abba.tsv` | 三方对照：splash-fast `1.8.2-m4air.4`（`m4air4`）、官方 Splash 1.9.0（`stock190`）、`1.9.0-m4air.1-rc1`（`fork190`，官方 1.9.0 + PR #1308 + M4 测量钩子）；8K/32K/64K（8,329 / 32,998 / 65,916 token），每版 2 轮冷热，顺序 `m4air4 → stock190 → fork190 → fork190 → stock190 → m4air4`，512 输出，128K、24G、nvfp4、RadixArk DFlash2，各自独立临时缓存；36 个请求 `rc=0`；同热态 `fair` 下单轮验证周期 90.2 / 90.0 / 90.5 ms，无可测差异，判 No-Go；列 `variant, round, size, kind, prompt_tokens, cached, completion, ttft_s, prefill_tps, decode_tps, total_s, drafted, accepted, accept_rate, thermal, mem_pressure, free_pct, swap, rc`（`free_pct` 为系统空闲内存百分比；单轮验证周期 = (total_s − ttft_s) / (completion − accepted)）
| `plan-b-atomicchat-v6-191-abba.tsv` | 方案 B（AtomicChat Uncensored v6 AD-IQ4_XS + Inco DFlash2）：官方 Splash 1.9.1（`official191`）vs Splash-fast 1.0.0（`fast100`）；8K/32K/64K/128K（8,333 / 33,002 / 65,920 / 131,659 token），各 2 轮冷热，顺序 `official191 r1 → fast100 r1 → fast100 r2 → official191 r2`，512 输出、`temperature=0`、256K、24G、nvfp4、独立临时缓存；全部请求成功；列 `engine, round, size_k, kind, prompt_tokens, cached_tokens, completion, ttft_s, prefill_tps, decode_tps, total_s, drafted, accepted, accept_rate, thermal_start, thermal_end, pressure_start, pressure_end, swap_start, swap_end`（`pressure_*` 为 `memory_pressure` 空闲百分比；两轮中位数：冷 TTFT 8K 19.45 vs 22.06 s、128K 401.73 vs 417.32 s，32K/64K 处于无风扇热漂移内） |
| `plan-b-atomicchat-v6-191-restart-128k.tsv` | 方案 B 同配置重启后的 128K 近失追问（同一 128K prompt 只改最后问题，重启服务后发送）：官方 1.9.1 启动恢复 6 restore points / 7464 KV blocks / 2948 MiB，但请求仍 `cached_tokens=0`（`KV matched 131,616 tokens past the last state`）；1.0.0 启动 `0 restore points`（`nothing matched`）；两者都做完整 Prefill（TTFT 430.52 / 427.88 s）；列 `engine, size_k, kind, prompt_tokens, cached_tokens, completion, ttft_s, prefill_tps, decode_tps, total_s, drafted, accepted, accept_rate, pressure_start, pressure_end, thermal_start, thermal_end` |
| `plan-a-191-cand-vs-100-abba.tsv` | 方案 A：`1.9.1-m4air.1-rc1`（官方 1.9.1 + PR #1308 + M4 钩子，`cand191`）vs `1.0.0`（`fast100`）；8K/32K/64K/128K，各 2 轮冷热，顺序 `cand191 r1 → fast100 r1 → fast100 r2 → cand191 r2`，512 输出、256K、24G、nvfp4、RadixArk DFlash2；冷 TTFT 中位数 −12.9% / −10.2% / −8.9% / −7.2% |
| `plan-a-191-official-vs-cand-abba.tsv` | 方案 A：官方 Splash 1.9.1（`official191`）vs `1.9.1-m4air.1-rc1`（`cand191`）；8K/32K/64K/128K，各 2 轮冷热，顺序 `official191 r1 → cand191 r1 → cand191 r2 → official191 r2`，512 输出、256K、24G、nvfp4、RadixArk DFlash2；候选无 Prefill 增益，128K 冷 Decode/接受率偏低（37.1 vs 44.8 tok/s，0.357 vs 0.456），据此移除 PR #1308 |
| `plan-a-191-rc2-128k-3r.tsv` | 方案 A：官方 Splash 1.9.1（`official191`）vs 去掉 #1308 的 `1.9.1-m4air.1-rc2`（`candrc2`，转正为 `1.0.1`）；128K 三轮对称 ABBA（`official r1 → candrc2 r1 → candrc2 r2 → official r2 → official r3 → candrc2 r3`），512 输出、256K、24G、nvfp4、RadixArk DFlash2；冷 TTFT 中位数 400.38 vs 410.69 s、冷 Decode 35.3 vs 36.3 tok/s、接受率 0.369 vs 0.363，无独立增益 |

列含义：`size_k, round, kind (cold/hot), prompt_tokens, cached_tokens, completion, ttft_s, prefill_tps, decode_tps, total_s, drafted, accepted, accept_rate, pressure, swap`。`plan-a-pr1233-ab.tsv` 和 `plan-a-activations-auto.tsv` 在最前面增加了 `variant` 列；`plan-a-activations-auto.tsv` 另有 `phase_round` 列。`plan-a-prefix-cache-practice.tsv` 使用：`label, prompt_tokens, cached_tokens, completion, ttft_s, total_s, decode_tps, out_sha`。

OXIL 原始行使用：`size_k, round, kind, prompt_tokens, cached_tokens, completion, reason_effort, client_ttft_s, server_ttft_s, prefill_tps, client_decode_tps, server_decode_tps, total_s, accept_rate, spec_al, hot_hit, cache_mode, phys_gib_after, gpu_active_gib_after, ssd_mb, pressure, swap, finish_reason, rc`。OXIL 0.1.10 的 `pressure` 列记录 health `memory_pressure`/内存空闲百分比；`oxil-0.1.10-qat5.2-24g.tsv` 中 64K/128K 行 `rc=1`、`prompt_tokens=0`，对应 SSE 错误 `memory ceiling reached (23.14 GiB / 24.00 GiB)`。

LiteRT 原始行使用：`size_k, round, kind, prompt_tokens, cached_tokens, completion, reasoning_tokens, finish_reason, ttft_s, prefill_tps, decode_tps, total_s, pressure, swap, rss_mb, rc`。

Anemll 原始行使用：`size_k, round, kind, prompt_tokens, completion, reasoning_tokens, ttft_s, prefill_tps, decode_tps, total_s, pressure, swap`（`pressure` 列为 `memory_pressure -Q` 的系统空闲百分比）。

Strata 原始行使用：`size_k, round, kind, prompt_tokens, cached_tokens, completion, ttft_s, prefill_tps, decode_tps, total_s, drafted, accepted, accept_rate, notes`；TTFT 来自直接 SSE 解析或引擎日志，原因见 `docs/zh-CN/alternatives.md` 第 6.1 节。

 - 128K/256K 长上下文样本和其他方案大多是用一次性脚本测的，数字记录在文档里，不在这些 TSV 中；OXIL、LiteRT、Anemll 的原始样本、ISTA Q3_K/IQ3_XXS、Unsloth 长上下文与 5 轮复测已列入上表。

2026-12-17 的方案 A 调查（Splash GPU busy/IO 分解、`decode-profile` 逐 kernel census、32K/64K 接受率三轮复测、MoE 表观带宽/线程组估算、C++ 调参扫描及 tokenizers 1.0.0 隔离测试）使用 `/status` 与 `decode-profile`，不是新的 `bench-daily.sh` TSV；汇总表格和结论记录在 [Splash 优化调查](../docs/zh-CN/splash-optimization-investigation.md) / [English](../docs/en/splash-optimization-investigation.md)。

2026-12-18/22 的 Splash-fast 结果（PR #1233 ABBA、`1.8.2-m4air.2`/`.3` 的 ABBA、`1.8.2-m4air.4` 的 QSA 内核基准、Prefix Cache 实践、`--activations auto` 负结果、1.9.1 候选与官方对照）见 [Splash-fast 说明](../docs/zh-CN/splash-fast-m4-air.md) / [English](../docs/en/splash-fast-m4-air.md)。方案 A 默认引擎现为 **`1.0.1`**（独立版本号，对应上游 Splash 1.9.1 + M4 测量钩子，不含 PR #1308；缓存格式 v3 首次需重建）；`1.0.0` 通过 `SPLASH_PROFILE=m4air100` 回退，旧版 `1.8.2-m4air.3`（`m4air3`）、`1.8.2-m4air.2`（`m4air2`）、`1.8.2-m4air.1`（`m4air1`）和官方 1.8.2（`stock`）继续保留。

2026-12-18 的 PolyStrata 测试（`strata-poly` Metal + Qwen4 UD-IQ2_XS + DFlash2，8K/16K/32K 两轮）见 [其他方案第 16 节](../docs/zh-CN/alternatives.md) / [English alternatives](../docs/en/alternatives.md)。Decode 28.2 / 27.4 / 24.8 tok/s 低于方案 A 的 49.6 / 45.7 / 34.7，判定 No-Go；PolyStrata 引擎、模型、DFlash2、缓存、`~/.config/polystrata` 和 `~/.local/state/polystrata` 已全部删除，方案 A 未改动。

2026-12-22 的方案 B（AtomicChat Uncensored v6 AD-IQ4_XS + Inco DFlash2）与官方 Splash 1.9.1 对照（当时的 `1.0.0` 对比）：256K、24G、nvfp4、独立缓存，ABBA 8K/32K/64K/128K 各 2 轮（512 输出）。官方 1.9.1 相对 Splash-fast 1.0.0 的冷 TTFT 为 8K 19.45 vs 22.06 s（−11.8%）、32K 92.80 vs 92.26 s（持平）、64K 190.66 vs 198.76 s（−4.1%）、128K 401.73 vs 417.32 s（−3.7%）；冷 Decode 为 50.6/47.3/39.9/36.4 vs 50.3/44.0/39.1/36.8 tok/s，热 TTFT 均 0.12–0.27 s。耗时处于无风扇 `nominal → fair` 热漂移中，仅 8K 冷 Prefill 有稳定优势。重启后 128K 改尾部追问两边都退化为完整 Prefill；1.9.1 恢复了 6 个 restore points，1.0.0 为 0，但都没有可用 state 边界。结论与适用边界详见 [其他方案第 17 节](../docs/zh-CN/alternatives.md) 和 [Splash-fast 说明第 3.5 节](../docs/zh-CN/splash-fast-m4-air.md)。原始行：`results/plan-b-atomicchat-v6-191-abba.tsv`、`results/plan-b-atomicchat-v6-191-restart-128k.tsv`。
