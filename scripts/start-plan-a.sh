#!/bin/bash
# Plan A launcher: Unsloth Qwen4-35B-A3B UD-Q4_K_XL (GGUF) + Splash-fast + RadixArk DFlash2.
# Default engine: splash-fast 1.1.5 (1.1.4 / upstream Splash 1.9.3 + PR #1633 chained MoE, plus PM1 copy drafting from Sparrow;
# SPLASH_COPY_TRACK defaults to 2; default-off ANE GDN prefill kept; Glimmer/Pixtral support included).
# Set SPLASH_PROFILE=m4air114 for 1.1.4, m4air113 for 1.1.3, m4air112 for 1.1.2, m4air111 for 1.1.1, m4air101 for 1.0.1, m4air100 for 1.0.0, m4air3/m4air2/m4air1 for legacy builds, or SPLASH_PROFILE=stock for official Homebrew 1.8.2.
# 1.9.3 encrypts and upgrades the persistent cache format, so 1.1.4/1.1.5 rebuild the persistent cache once on first start.
#
# Usage:
#   ./scripts/start-plan-a.sh              # 128K daily context
#   ./scripts/start-plan-a.sh 256K         # temporary large context
#   ./scripts/start-plan-a.sh stop         # stop the listener
#   ./scripts/start-plan-a.sh --print-config
#
# Environment:
#   SPLASH_API_KEY=...   require Bearer auth on /v1/*
#   BIND=0.0.0.0 PORT=18800 MEM=24G
#   MODEL_DIR=... DRAFT_DIR=... MODEL_ID=local/qwen4-unsloth-ud-q4-k-xl SERVED=qwen4
#   SPLASH_PROFILE=m4air|m4air115|m4air114|m4air113|m4air112|m4air111|m4air101|m4air100|m4air3|m4air2|m4air1|stock   engine profile (default m4air -> 1.1.5, m4air115 -> 1.1.5, m4air114 / 1.1.4; m4air113 -> 1.1.3; m4air112 -> 1.1.2; m4air111 -> 1.1.1; m4air101 -> 1.0.1; m4air100 -> 1.0.0)
#   ANE=off|p1|p3                Neural Engine GDN prefill (1.1.1 and later), default off. p1 = serial (8K cold TTFT about -10%),
#                                p3 = pipelined across chunks (8K about -12%, 32K about -20%). Cost: resident KV about
#                                159,744 -> 114,688 tokens; outputs are not bit-identical to off (fp16 on the ANE)
#   SPLASH_ROOT=...              extracted splash-fast runtime directory
#   SPLASH_BIN=/path/to/splash   explicit launcher override
#   SPLASH_LORA=omp|pi|/path     optional runtime LoRA, off by default; omp/pi map to
#                                models/lora/qwen4-omp-adapted-xhigh-preview and models/lora/qwen4-pi-adapted.
#                                With a LoRA the default cache moves to cache/splash-lora-<name>.
#   Tuning flags below are not passed by default (engine defaults apply); none gave a stable gain here:
#   EXPERT_FILE_CACHE=on|off     --expert-file-cache (engine default off; on/off identical on 2026-12-23)
#   VERIFY_ROWS=auto|all         --verify-rows (engine default auto, fastest but output may vary run to run;
#                                all makes greedy output repeatable, for cross-version comparisons)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PATH="/opt/homebrew/bin:$PATH"

BIND=${BIND:-0.0.0.0}
PORT=${PORT:-18800}
MEM=${MEM:-24G}
MODEL_ID=${MODEL_ID:-local/qwen4-unsloth-ud-q4-k-xl}
SERVED=${SERVED:-qwen4}
MODEL_DIR=${MODEL_DIR:-$ROOT/models/unsloth-qwen4-35b-a3b-gguf/UD-Q4_K_XL}
DRAFT_DIR=${DRAFT_DIR:-$ROOT/models/dflash2-radixark}
# Optional LoRA. It changes the model layout hash, so the plain prefix cache cannot be reused;
# a separate default cache directory keeps the two from evicting each other under one quota.
SPLASH_LORA=${SPLASH_LORA:-}
LORA_DIR=""
case "$SPLASH_LORA" in
  ""|off|none) SPLASH_LORA="" ;;
  omp) LORA_DIR="$ROOT/models/lora/qwen4-omp-adapted-xhigh-preview" ;;
  pi) LORA_DIR="$ROOT/models/lora/qwen4-pi-adapted" ;;
  *) LORA_DIR="$SPLASH_LORA" ;;
esac
DEFAULT_CACHE_DIR="$ROOT/cache/splash"
if [ -n "$LORA_DIR" ]; then
  if [ ! -f "$LORA_DIR/adapter_config.json" ] || [ ! -f "$LORA_DIR/adapter_model.safetensors" ]; then
    echo "SPLASH_LORA=$SPLASH_LORA is not a PEFT adapter directory (needs adapter_config.json and adapter_model.safetensors): $LORA_DIR"
    exit 2
  fi
  DEFAULT_CACHE_DIR="$ROOT/cache/splash-lora-$(basename "$LORA_DIR")"
fi
CACHE_DIR=${CACHE_DIR:-$DEFAULT_CACHE_DIR}
CACHE_QUOTA=${CACHE_QUOTA:-24G}
KV=${KV:-nvfp4}
EXPERT_FILE_CACHE=${EXPERT_FILE_CACHE:-}
VERIFY_ROWS=${VERIFY_ROWS:-}

SPLASH_PROFILE=${SPLASH_PROFILE:-m4air}
case "$SPLASH_PROFILE" in
  m4air|m4air115|1.1.5) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.1.5" ;;
  m4air114|1.1.4) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.1.4" ;;
  m4air113|1.1.3) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.1.3" ;;
  m4air112|1.1.2) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.1.2" ;;
  m4air111|1.1.1) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.1.1" ;;
  m4air101|1.0.1) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.0.1" ;;
  m4air100|m4air4|1.0.0) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.0.0" ;;
  m4air3) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.8.2-m4air.3" ;;
  m4air2) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.8.2-m4air.2" ;;
  m4air1|pr1233) DEFAULT_SPLASH_ROOT="$ROOT/engines/splash-1.8.2-m4air.1" ;;
  stock) DEFAULT_SPLASH_ROOT="" ;;
  *) echo "SPLASH_PROFILE must be m4air, m4air115, m4air114, m4air113, m4air112, m4air111, m4air101, m4air100, m4air3, m4air2, m4air1 or stock, got: $SPLASH_PROFILE"; exit 2 ;;
esac
SPLASH_ROOT=${SPLASH_ROOT:-$DEFAULT_SPLASH_ROOT}
# The engine reads only SPLASH_ANE_GDN / SPLASH_ANE_GDN_PIPELINE. Clear any leaked values first so ANE=off is off;
# engines before 1.1.1 ignore both.
ANE=${ANE:-off}
unset SPLASH_ANE_GDN SPLASH_ANE_GDN_PIPELINE
case "$ANE" in
  off|0|"") ANE=off ;;
  p1|on|1) ANE=p1; export SPLASH_ANE_GDN=1 ;;
  p3) export SPLASH_ANE_GDN=1 SPLASH_ANE_GDN_PIPELINE=1 ;;
  *) echo "ANE must be off, p1 or p3, got: $ANE"; exit 2 ;;
esac
if [ -n "${SPLASH_BIN:-}" ]; then
  SPLASH_CMD=("$SPLASH_BIN")
elif [ "$SPLASH_PROFILE" = "stock" ]; then
  SPLASH_CMD=(/opt/homebrew/bin/splash)
else
  SPLASH_CMD=("$SPLASH_ROOT/python/bin/python3" -s -u "$SPLASH_ROOT/install/launcher.py")
fi

listener() { lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true; }

usage() {
  cat <<'EOF'
Usage:
  ./scripts/start-plan-a.sh [128K|256K|272K|...]   start (default 128K)
  ./scripts/start-plan-a.sh stop                 stop the server
  ./scripts/start-plan-a.sh --print-config       print parsed config
Environment: BIND PORT MEM MODEL_ID SERVED MODEL_DIR DRAFT_DIR CACHE_DIR KV
             SPLASH_PROFILE=m4air|m4air115|m4air114|m4air113|m4air112|m4air111|m4air101|m4air100|m4air3|m4air2|m4air1|stock  SPLASH_ROOT  SPLASH_BIN
             ANE=off|p1|p3 (Neural Engine GDN prefill, 1.1.1 and later, default off)
             SPLASH_API_KEY (optional Bearer auth)
              SPLASH_LORA=omp|pi|/path (optional LoRA, off by default)
              EXPERT_FILE_CACHE=on|off  VERIFY_ROWS=auto|all (optional, not passed by default)
EOF
}

MODE="${1:-}"
PRINT=0
case "$MODE" in
  -h|--help) usage; exit 0 ;;
  --print-config) PRINT=1; CTX="128K" ;;
  stop)
    pids=$(listener | awk 'NR>1{print $2}' | sort -u)
    [ -z "$pids" ] && { echo "No listener on port $PORT"; exit 0; }
    echo "Stopping listener(s) on port $PORT: $pids"
    kill $pids 2>/dev/null || true
    for _ in $(seq 1 30); do
      [ -z "$(listener)" ] && { echo "Stopped"; exit 0; }
      sleep 1
    done
    kill -9 $pids 2>/dev/null || true
    echo "Force-stopped"
    exit 0 ;;
  ""|128k|128K) CTX="128K" ;;
  *)
    if printf '%s' "$MODE" | grep -qE '^[0-9]+[KkMm]$'; then
      CTX="$(printf '%s' "$MODE" | tr '[:lower:]' '[:upper:]')"
    else
      echo "Unknown argument: $MODE"; usage; exit 2
    fi ;;
esac

if ! printf '%s' "$CTX" | grep -qE '^[0-9]+[KM]$'; then
  echo "CTX must look like 64K/128K/256K/1M, got: $CTX"; exit 2
fi
if [ "${CTX: -1}" = "K" ]; then TOKENS=$(( ${CTX%K} * 1024 )); else TOKENS=$(( ${CTX%M} * 1000000 )); fi
if [ "$TOKENS" -gt 1048576 ] || [ "$TOKENS" -lt 1024 ]; then
  echo "CTX out of range (1K..1M): $CTX"; exit 2
fi

if [ "$PRINT" = 1 ]; then
  echo "CTX=$CTX ($TOKENS tokens)"
  echo "BIND=$BIND PORT=$PORT MEM=$MEM"
  echo "MODEL_ID=$MODEL_ID SERVED=$SERVED"
  echo "MODEL_DIR=$MODEL_DIR"
  echo "DRAFT_DIR=$DRAFT_DIR"
  echo "KV=$KV CACHE_DIR=$CACHE_DIR CACHE_QUOTA=$CACHE_QUOTA"
  echo "SPLASH_PROFILE=$SPLASH_PROFILE SPLASH_ROOT=$SPLASH_ROOT SPLASH_BIN=${SPLASH_BIN:-}"
  echo "ANE=$ANE (SPLASH_ANE_GDN=${SPLASH_ANE_GDN:-} SPLASH_ANE_GDN_PIPELINE=${SPLASH_ANE_GDN_PIPELINE:-})"
  echo "LORA=${LORA_DIR:-off}"
  echo "TUNING=${EXPERT_FILE_CACHE:+--expert-file-cache $EXPERT_FILE_CACHE }${VERIFY_ROWS:+--verify-rows $VERIFY_ROWS}"
  [ -n "${SPLASH_API_KEY:-}" ] && echo "AUTH=enabled" || echo "AUTH=disabled"
  exit 0
fi

if [ -n "${SPLASH_BIN:-}" ]; then
  [ -x "$SPLASH_BIN" ] || { echo "SPLASH_BIN not executable: $SPLASH_BIN"; exit 1; }
elif [ "$SPLASH_PROFILE" = "stock" ]; then
  [ -x /opt/homebrew/bin/splash ] || { echo "Official Splash not found; run: brew install incoai/tap/splash"; exit 1; }
else
  { [ -x "$SPLASH_ROOT/python/bin/python3" ] && [ -f "$SPLASH_ROOT/install/launcher.py" ]; } || {
    echo "Splash-fast runtime missing: $SPLASH_ROOT"; echo "Download the matching release into $DEFAULT_SPLASH_ROOT (see docs/zh-CN/splash-fast-m4-air.md) or set SPLASH_PROFILE=stock"; exit 1;
  }
fi
for shard in \
  "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"; do
  [ -f "$MODEL_DIR/$shard" ] || { echo "Missing model shard: $MODEL_DIR/$shard"; exit 1; }
done
[ -f "$DRAFT_DIR/model.safetensors" ] || { echo "Missing draft weights: $DRAFT_DIR/model.safetensors"; exit 1; }
if [ -n "$(listener)" ]; then
  echo "Port $PORT is already in use:"
  listener
  echo "Stop it first: $0 stop"
  exit 1
fi

mkdir -p "$CACHE_DIR" "$ROOT/logs"
LOG="$ROOT/logs/serve-$(date +%Y%m%d-%H%M%S).log"

echo "[start] $(date '+%F %T') context=$CTX bind=$BIND:$PORT mem=$MEM log=$LOG"
if [ "$CTX" != "128K" ]; then
  echo "[note] Large-context mode. Cold prefill at 256K is ~16 minutes; keep prefixes stable and close memory-heavy apps."
fi
if [ -n "$LORA_DIR" ]; then
  echo "[lora] $LORA_DIR (cache: $CACHE_DIR; the first long session needs a cold prefill)"
fi
if [ "$ANE" != off ]; then
  echo "[ane]  $ANE: GDN input projections on the Neural Engine; resident KV about 114,688 tokens. Active only when /status shows ane_gdn.state: on."
fi

ARGS=(
  --model "$MODEL_ID"
  --model-dir "$MODEL_DIR"
  --draft-model "$DRAFT_DIR"
  --language-only
  --offline
  --host "$BIND"
  --port "$PORT"
  --max-memory "$MEM"
  --max-context "$CTX"
  --kv-format "$KV"
  --cached-states exact
  --persistent-cache
  --cache-dir "$CACHE_DIR"
  --max-cache-disk "$CACHE_QUOTA"
  --served-model-name "$SERVED"
  --announce-served-name
)
if [ -n "$EXPERT_FILE_CACHE" ]; then ARGS+=(--expert-file-cache "$EXPERT_FILE_CACHE"); fi
if [ -n "$VERIFY_ROWS" ]; then ARGS+=(--verify-rows "$VERIFY_ROWS"); fi
if [ -n "$LORA_DIR" ]; then ARGS+=(--lora "$LORA_DIR"); fi

"${SPLASH_CMD[@]}" serve "${ARGS[@]}" >"$LOG" 2>&1 &
SPID=$!
cleanup() {
  local pids
  pids=$(listener | awk 'NR>1{print $2}' | sort -u)
  [ -n "$pids" ] && kill -TERM $pids 2>/dev/null || true
  kill -TERM "$SPID" 2>/dev/null || true
}
trap cleanup INT TERM

ready=0
dead=0
for _ in $(seq 1 300); do
  if curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
  if [ -z "$(listener)" ] && ! kill -0 "$SPID" 2>/dev/null; then dead=$((dead + 1)); else dead=0; fi
  if [ "$dead" -ge 5 ]; then
    echo "[failed] process exited; last 20 log lines:"; tail -20 "$LOG"; exit 1
  fi
  sleep 1
done
if [ "$ready" != 1 ]; then echo "[failed] not ready in 300 s; see $LOG"; tail -20 "$LOG"; exit 1; fi

echo
echo "================ ready ================"
echo "model:  $MODEL_ID (API: $SERVED)"
echo "ctx:    $CTX    KV: $KV    mem: $MEM"
echo "lora:   ${LORA_DIR:-off}"
echo "ane:    $ANE"
echo "local:  http://127.0.0.1:$PORT"
echo "openai: http://127.0.0.1:$PORT/v1"
if [ -n "${SPLASH_API_KEY:-}" ]; then echo "auth:   enabled (Authorization: Bearer ...)"; else echo "auth:   disabled"; fi
echo "stop:   $0 stop"
echo "======================================="

wait "$SPID"
