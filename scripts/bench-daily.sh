#!/bin/bash
# Cold/hot benchmark: 2K/4K/8K/16K/32K/64K prompts, fixed 512 output tokens.
# Each round sends a cold request (unique nonce, no prefix match), then the same
# request immediately as hot (prefix cache). Results append to a TSV.
#
# Usage:
#   BASE=http://127.0.0.1:18800 MODEL=qwen4 SIZES="8 16 32" ROUNDS=3 \
#     ./scripts/bench-daily.sh
# Environment:
#   SPLASH_API_KEY (optional), BASE, MODEL, SIZES, ROUNDS, MAXTOK, TSV
# Requires: jq, perl, curl, macOS memory_pressure/sysctl.
set -uo pipefail
BASE=${BASE:-http://127.0.0.1:18800}
AUTH=()
[ -n "${SPLASH_API_KEY:-}" ] && AUTH=(-H "Authorization: Bearer $SPLASH_API_KEY")
MODEL=${MODEL:-qwen4}
SIZES=${SIZES:-"2 4 8 16 32 64"}
ROUNDS=${ROUNDS:-3}
MAXTOK=${MAXTOK:-512}
TSV=${TSV:-results/bench.tsv}
mkdir -p "$(dirname "$TSV")"

now() { perl -MTime::HiRes=time -e 'printf "%.3f", time'; }
metric() { curl -s -m 5 ${AUTH[@]+"${AUTH[@]}"} "$BASE/status" | jq -r "$1"; }
pressure() { memory_pressure 2>/dev/null | tail -1 | grep -o '[0-9]*%' || echo '?'; }

[ -s "$TSV" ] || printf 'size_k\tround\tkind\tprompt_tokens\tcached_tokens\tcompletion\tttft_s\tprefill_tps\tdecode_tps\ttotal_s\tdrafted\taccepted\taccept_rate\tpressure\tswap\n' >"$TSV"

gen_text() { # $1 chars, $2 output
  awk -v n="$1" 'BEGIN{
    while (c < n) {
      printf "2026-01-01T10:%02d:%02dZ INFO handler%d status=200 latency_ms=%d path=/api/v1/resources region=us-east-1 request_id=%08x\n", int(i/60)%60, i%60, i%7, 5+i%40, i, i; i++; c += 130
    }
  }' >"$2"
}

build_req() { # $1 text, $2 nonce, $3 request json
  jq -Rs --arg m "$MODEL" --arg n "$2" '{
    model: $m,
    messages: [{role: "user", content: ("会话编号 " + $n + "。下面是服务日志。\n" + . + "\n请基于这些日志写出 3 条运维改进建议，每条至少 4 句，并给出具体命令示例。")}],
    max_tokens: '"$MAXTOK"', temperature: 0,
    stream: true, stream_options: {include_usage: true}
  }' <"$1" >"$3"
}

run_once() { # $1 request, $2 output, $3 size, $4 round, $5 kind
  local req=$1 out=$2 k=$3 r=$4 kind=$5
  local d0 a0 p0 s0 t0 t1 tf pid rc usage pt ct ca
  d0=$(metric '.metrics.drafted_tokens // 0')
  a0=$(metric '.metrics.accepted_draft_tokens // 0')
  p0=$(pressure)
  s0=$(sysctl -n vm.swapusage 2>/dev/null | awk '{print $6}' || echo '?')

  : >"$out"
  t0=$(now)
  curl -sN --max-time 3600 ${AUTH[@]+"${AUTH[@]}"} -H 'Content-Type: application/json' \
    --data-binary @"$req" "$BASE/v1/chat/completions" >"$out" &
  pid=$!
  tf=""
  while kill -0 "$pid" 2>/dev/null; do
    if [ -z "$tf" ] && grep -qE '"(content|reasoning_content)":"[^"]' "$out"; then tf=$(now); fi
    sleep 0.02
  done
  wait "$pid"; rc=$?
  t1=$(now)
  [ -z "$tf" ] && tf=$t1

  usage=$(grep '^data: ' "$out" | sed 's/^data: //' | jq -c 'select(.usage)|.usage' 2>/dev/null | tail -1)
  pt=$(echo "$usage" | jq -r '.prompt_tokens // 0')
  ct=$(echo "$usage" | jq -r '.completion_tokens // 0')
  ca=$(echo "$usage" | jq -r '.prompt_tokens_details.cached_tokens // 0')

  local d1 a1 drafted accepted arate
  d1=$(metric '.metrics.drafted_tokens // 0'); a1=$(metric '.metrics.accepted_draft_tokens // 0')
  drafted=$((d1 - d0)); accepted=$((a1 - a0))
  arate=$(awk -v a="$accepted" -v d="$drafted" 'BEGIN{printf (d>0? "%.3f" : "0"), (d>0? a/d : 0)}')

  awk -v k="$k" -v r="$r" -v kind="$kind" -v pt="$pt" -v ca="$ca" -v ct="$ct" \
      -v t0="$t0" -v tf="$tf" -v t1="$t1" -v dr="$drafted" -v ac="$accepted" \
      -v ar="$arate" -v p="$p0" -v s="$s0" -v rc="$rc" 'BEGIN{
    ttft=tf-t0; tot=t1-t0;
    printf "%d\t%d\t%s\t%d\t%d\t%d\t%.2f\t%.0f\t%.1f\t%.2f\t%d\t%d\t%s\t%s\t%s\n",
      k, r, kind, pt, ca, ct, ttft, (ttft>0? pt/ttft:0), (ct>1 && tot>ttft? (ct-1)/(tot-ttft):0),
      tot, dr, ac, ar, p, s;
  }' >>"$TSV"
}

echo "[start] $(date '+%F %T') sizes=$SIZES rounds=$ROUNDS max_tokens=$MAXTOK"
for K in $SIZES; do
  chars=$((K * 1024 * 23 / 10))
  gen_text "$chars" "/tmp/bench-$K.txt"
  for r in $(seq 1 "$ROUNDS"); do
    nonce="k$K-r$r-$(date +%s%N)"
    build_req "/tmp/bench-$K.txt" "$nonce" "/tmp/bench-$K-$r.json"
    run_once "/tmp/bench-$K-$r.json" "/tmp/bench-$K-$r-cold.sse" "$K" "$r" cold
    run_once "/tmp/bench-$K-$r.json" "/tmp/bench-$K-$r-hot.sse" "$K" "$r" hot
    echo "[done] ${K}K round $r  $(date '+%T')"
  done
done
echo "[end] $(date '+%F %T') results: $TSV"
