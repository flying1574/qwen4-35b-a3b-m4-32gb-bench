# Raw results / 原始结果

All TSVs are tab-separated and were produced by `scripts/bench-daily.sh` on the machine described in `docs/en/hardware-and-methodology.md` (中文：[硬件与测评方法](../docs/zh-CN/hardware-and-methodology.md)).

| File | Content |
|---|---|
| `plan-a-daily.tsv` | Plan A，2K–64K，3 轮，512 输出；文档中的中位数来源 |
| `plan-a-1.8.2-256k.tsv` | Plan A，Splash 1.8.2，256K 手动上下文，8K–64K，3 轮，512 输出；冷/热、TTFT、Prefill、Decode、接受率与内存压力 |
| `plan-a-kv-nvfp4.tsv` | Plan A，8K，`nvfp4` KV，3 轮 |
| `plan-a-kv-int8.tsv` | Plan A，8K，`int8` KV，3 轮 |
| `plan-a-tuning.tsv` | 256K A/B：基线 vs PLE 缓存 vs `--state-format bf16`；增加了 `config` 列 |

列含义：`size_k, round, kind (cold/hot), prompt_tokens, cached_tokens, completion, ttft_s, prefill_tps, decode_tps, total_s, drafted, accepted, accept_rate, pressure, swap`。

128K/256K 长上下文样本和其他方案是用单独的一次性脚本测的，数字记录在文档里，不在这些 TSV 中。
