#!/bin/bash
# Launch Pico v2 (spark-max) on 4x NVIDIA DGX Spark.
# Reads .env (copied from .env.example) and fleet.conf (copied from fleet.conf.example).
#
# Usage:
#   ./start.sh                    # Uses PROFILE from .env (default: max-speed)
#   PROFILE=lossless ./start.sh   # Override to strictly lossless mode
#   PICO_EXTRA="--setenv ..." ./start.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/ds41f-4xgx10-switchless"

# Variables from the caller's environment (irori's envExports, or `VAR=... ./start.sh`) win over .env:
# remember the caller's non-empty values for the keys .env assigns, source .env for defaults, then
# restore the caller's values.
declare -A CALLER_ENV=()
if [ -f "$ROOT/.env" ]; then
  while IFS= read -r line; do
    [[ $line =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)= ]] || continue
    name="${BASH_REMATCH[2]}"
    [ -n "${!name-}" ] && CALLER_ENV["$name"]="${!name}"
  done < "$ROOT/.env"
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  for name in "${!CALLER_ENV[@]}"; do
    printf -v "$name" '%s' "${CALLER_ENV[$name]}"
    # shellcheck disable=SC2163
    export "$name"
  done
fi
unset CALLER_ENV line name

PROFILE="${PROFILE:-max-speed}"
# MODEL_RELEASE (1214 or 1017) sets MODEL_NAME's default, the chat encoding and the weights expected
# shellcheck disable=SC1091
source "$ROOT/model-release.sh"
LISTEN_ADDR="${LISTEN_ADDR:-127.0.0.1 0.0.0.0}"
LISTEN_PORT="${LISTEN_PORT:-8888}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/api-key}"
DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
FLEET_CONF="${FLEET_CONF:-$ROOT/fleet.conf}"
USE_HAIRPIN="${USE_HAIRPIN:-1}"
DRAFT_WEIGHTS_TEMPLATE="${DRAFT_WEIGHTS_TEMPLATE:-}"
CF_MLP_FILE="${CF_MLP_FILE:-$ROOT/cfmlp_wave12.bin}"
CF_MLP_LOSSLESS_FILE="${CF_MLP_LOSSLESS_FILE:-$HOME/cfmlp_cml.bin}"
LOOP_ADAPTER_DIR="${LOOP_ADAPTER_DIR:-$DATA_DIR/adapters/r5a/checkpoints/r5a-000300}"
MAX_CTX="${MAX_CTX:-1048576}"
SLOTS="${SLOTS:-126}"
BIG_SLOTS="${BIG_SLOTS:-1}"
WIDE_ROWS="${WIDE_ROWS:-640}"
ENABLE_VISION="${ENABLE_VISION:-0}"
VISION_PORT="${VISION_PORT:-18950}"

# Under the irori agent with usage capture on, the agent's capture proxy owns the public port (0.0.0.0:<proxy>)
# and hands this script PORT=<a free loopback port> for the engine. Binding LISTEN_PORT from .env as well
# fails with "Address already in use" until the supervisor gives up. Follow the agent: loopback only, its port.
if [ -n "${PORT:-}" ]; then
  echo "PORT=$PORT given (irori capture proxy in front): dsfront on 127.0.0.1:$PORT, not ${LISTEN_ADDR// /,}:$LISTEN_PORT"
  LISTEN_ADDR=127.0.0.1
  LISTEN_PORT=$PORT
fi

TOKENIZER="$DATA_DIR/ckpt-official/tokenizer.json"
[ "$MODEL_VARIANT" = "abliterated" ] && [ -f "$DATA_DIR/ckpt-ablit/tokenizer.json" ] && TOKENIZER="$DATA_DIR/ckpt-ablit/tokenizer.json"

export FLEET="$FLEET_CONF"
test -f "$FLEET" || { echo "ERROR: Missing $FLEET (copy fleet.conf.example -> fleet.conf)"; exit 1; }
test -x "$SRC/engine/build/server/dsgb10_rank" || { echo "ERROR: Missing dsgb10_rank (run ./build.sh)"; exit 1; }
test -x "$SRC/frontend/target/release/dsfront" || { echo "ERROR: Missing dsfront (run ./build.sh)"; exit 1; }
test -f "$DATA_DIR/weights/rank0.dsw" || { echo "ERROR: Missing rank0.dsw (run ./prepare-weights.sh)"; exit 1; }
test -f "$DATA_DIR/engram/engram_hashmap.bin" || { echo "ERROR: Missing engram_hashmap.bin (run ./prepare-weights.sh)"; exit 1; }
test -f "$TOKENIZER" || { echo "ERROR: Missing tokenizer at $TOKENIZER"; exit 1; }
# 1017's and 1214's files have the same names and sizes: go by what prepare-weights.sh wrote beside them
for d in weights engram; do
  held="$(cat "$DATA_DIR/$d/RELEASE" 2>/dev/null || true)"
  if [ "$held" != "$MODEL_STAMP" ]; then
    echo "ERROR: $DATA_DIR/$d holds '${held:-an unmarked release}', and .env asks for '$MODEL_STAMP'."
    echo "       Run ./prepare-weights.sh, or set MODEL_RELEASE to what is there (to mark files you know: echo '<stamp>' > $DATA_DIR/$d/RELEASE on each node)."
    exit 1
  fi
done
held="$(cat "$DATA_DIR/ckpt-official/RELEASE" 2>/dev/null || true)"   # the tokenizer and the vision tensors
if [ "$held" != "$MODEL_REPO@$MODEL_REVISION" ]; then
  echo "ERROR: $DATA_DIR/ckpt-official holds '${held:-an unmarked release}', and .env asks for '$MODEL_REPO@$MODEL_REVISION'."
  echo "       Run ./prepare-weights.sh."
  exit 1
fi
test -s "$API_KEY_FILE" || { echo "ERROR: Missing API key at $API_KEY_FILE"; exit 1; }

# Common lossless core flags
ARGS=(
  "--max-ctx" "$MAX_CTX" "--slots" "$SLOTS" "--big-slots" "$BIG_SLOTS"
  "--setenv" "DSGB10_BUDGET=1" "--setenv" "DSGB10_DRAFT1=6" "--setenv" "DSGB10_WIDE=$WIDE_ROWS"
  "--setenv" "DSGB10_BATCH_PREFILL=1024,4" "--setenv" "DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35"
  "--draft-head4" "--draft-markov8" "--setenv" "DSGB10_HEAD4_C1=1"
  "--setenv" "DSGB10_CF_ALPHA=1.0" "--setenv" "DSGB10_CERT=2" "--setenv" "DSGB10_WIDE_MOE_BM=auto"
  "--setenv" "DSGB10_WIDE_SH=1" "--setenv" "DSGB10_WIDE_AR=2"
  "--setenv" "DSGB10_PF_TUNE=${PICO_PF_TUNE:-hc,small,down}"
  "--setenv" "DSGB10_PF_DP=1" "--setenv" "DSGB10_PF_SH=1"
  "--setenv" "DSGB10_PF_RSB=16,8,8"
  "--setenv" "DSGB10_DRAFT_MAX=7"
  "--setenv" "DSGB10_REUSE_EXACT=1" "--setenv" "DSGB10_HEADG=2" "--setenv" "DSGB10_HEAD_GEMM=1"
  "--setenv" "DSGB10_WIDE_PIPE=4" "--setenv" "DSGB10_WIDE_ATTN_PIPE=2" "--setenv" "DSGB10_WIDE_PIPE_BLOCKS=12"
  "--setenv" "DSGB10_WIDE_PIPE_MIN=32" "--setenv" "DSGB10_WIDE_ATTN_PIPE_MIN=32"
  "--setenv" "DSGB10_GSAMPLE=1" "--setenv" "DSGB10_GCOUPLE=0.8"
  "--setenv" "DSGB10_GCOUPLE_CF=0.835,-0.044" "--setenv" "DSGB10_CF_TAIL=0.355,0.473"
  "--setenv" "DSGB10_GATE_SEP=1"
  "--setenv" "DSGB10_DRAFT_FP4=79"
  "--setenv" "DSGB10_COPY=1" "--setenv" "DSGB10_COPY_ROWS=64" "--setenv" "DSGB10_COPY_SHARED=0"
  "--setenv" "DSGB10_COPY_ENTER=16" "--setenv" "DSGB10_COPY_SW=1" "--setenv" "DSGB10_COPY_DELTA=1"
  "--setenv" "DSGB10_EXACT_SOLO=136" "--setenv" "DSGB10_NORM_EXACT=1" "--setenv" "DSGB10_WIDE_EXACT=95"
  "--setenv" "DSGB10_WIDE_EXACT_MT=2"
  "--setenv" "DSGB10_END_EARLY=1"
)

# Optional lossless external self-distilled drafter
if [ -n "$DRAFT_WEIGHTS_TEMPLATE" ]; then
  ARGS+=("--draft-weights" "$DRAFT_WEIGHTS_TEMPLATE")
fi

# Optional lossless ConnectX-7 hardware ASIC hairpin
if [ "$USE_HAIRPIN" = "1" ]; then
  ARGS+=("--setenv" "DSGB10_RING_DIRECT=3" "--setenv" "DSGB10_RING_RSBAL=1")
  # The opposite-rank QPs need hairpin's host routes. Another stack on these Sparks (sparkglm) routes
  # some of the same addresses its own way, and then rank 3 fails with "qp rtr: Connection timed out"
  # and the others with "peer closed". Re-apply them on every start; `ip route replace` is idempotent.
  HAIRPIN_SH="$ROOT/networking/setup-nic-hairpin.sh"
  export HAIRPIN_CONF="${HAIRPIN_CONF:-$ROOT/networking/hairpin.conf}"
  test -f "$HAIRPIN_CONF" || { echo "ERROR: Missing $HAIRPIN_CONF (bash networking/generate-hairpin-conf.sh ./fleet.conf), or set USE_HAIRPIN=0"; exit 1; }
  check=$(bash "$HAIRPIN_SH" print-check)
  down=""
  for r in 0 1 2 3; do
    # shellcheck disable=SC1090
    host=$(. "$HAIRPIN_CONF"; eval echo "\$R${r}_HOST")
    cmds=$(bash "$HAIRPIN_SH" print-routes "$host")
    [ -n "$cmds" ] || { echo "ERROR: no hairpin routes for '$host' in $HAIRPIN_CONF"; exit 1; }
    if [ "$host" = "$(hostname -s)" ]; then
      run=(sudo -n sh -e)
    else
      # shellcheck disable=SC1090
      dest=$(. "$FLEET"; eval echo "\${RANK${r}_SSH:-}")
      run=(ssh -o BatchMode=yes -o ConnectTimeout=10 "${dest:-$host}" 'sudo -n sh -e')
    fi
    printf '%s\n' "$cmds" | "${run[@]}" ||
      { echo "ERROR: could not set the hairpin routes on $host (needs passwordless sudo for ip), or set USE_HAIRPIN=0"; exit 1; }
    # Routes alone are not enough: without the filters and the TX tagger every rank aborts (rc 134) on its
    # first transfer with "transport retry counter exceeded", after loading all the weights.
    if ! out=$(printf '%s\n' "$check" | "${run[@]}" 2>&1); then
      echo "ERROR: $host: ${out:-hairpin check failed}"
      down="$down $host"
    fi
  done
  if [ -n "$down" ]; then
    echo "ERROR: on each of:$down, run 'sudo systemctl restart cx7-hairpin' (or 'sudo bash networking/setup-nic-hairpin.sh up'), or set USE_HAIRPIN=0"
    exit 1
  fi
  echo "Hairpin routes set and forwarding up on all 4 Sparks"
fi

case "$PROFILE" in
  max-speed)
    test -f "$CF_MLP_FILE" || { echo "ERROR: Missing $CF_MLP_FILE"; exit 1; }
    ARGS+=(
      "--setenv" "DSGB10_CF_MLP=$CF_MLP_FILE"
      "--setenv" "DSGB10_WIDE_FP4=0"
      "--setenv" "DSGB10_WIDE_BF16RS=1"
      "--setenv" "DSGB10_WIDE_WOA_FP8=1"
      "--setenv" "DSGB10_WIDE_THRESH=0.12"
      "--setenv" "DSGB10_WIDE_COST=24,2.2,70,0.24"
      "--setenv" "DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35"
      "--setenv" "DSGB10_PF_ATTN32=3"
      "--setenv" "DSGB10_PF_WOA_FP8=1"
      "--setenv" "DSGB10_PF_DENSE_FP4=12"
      "--setenv" "DSGB10_PF_MOE_FP4=1"
      "--setenv" "DSGB10_PF_MHC_PARTS=1"
      "--setenv" "DSGB10_PF_MHC_R=16"
      "--setenv" "DSGB10_PF_MOE_AT=10"
      "--setenv" "DSGB10_PF_MOE_AT_BF16=1"
      "--setenv" "DSGB10_PF_MOE_BF16RS=1"
      "--setenv" "DSGB10_DEC_FP4=15"
      "--setenv" "DSGB10_DEC_FP4_SKIP=2"
      "--setenv" "DSGB10_DEC_GATE=1"
      "--setenv" "DSGB10_DRAFT_DYN=2"
      "--spec-gate" "ratio"
      "--spec-row-ms" "15.39,18.55,21.76,24.63,27.67,30.54,33.44,36.33"
      "--setenv" "DSGB10_THINK_EXACT=3"
      "--setenv" "DSGB10_THINK_OEA=2,24"
      "--setenv" "DSGB10_THINK_EXACT_WIDE_MAXR=0"
      "--setenv" "DSGB10_OEA=2,24,9"
    )
    ;;
  lossless)
    test -f "$CF_MLP_LOSSLESS_FILE" || { echo "ERROR: Missing $CF_MLP_LOSSLESS_FILE"; exit 1; }
    ARGS+=(
      "--setenv" "DSGB10_CF_MLP=$CF_MLP_LOSSLESS_FILE"
      "--setenv" "DSGB10_WIDE_COST=24,2.2,57,1.1"
      "--setenv" "DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60"
      "--setenv" "DSGB10_PF_ATTN32=1"
      "--setenv" "DSGB10_PF_MOE_AT=0"
      "--setenv" "DSGB10_DRAFT_DYN=5"
      "--setenv" "DSGB10_WIDE_BF16RS=0"
    )
    ;;
  *)
    echo "ERROR: Unknown PROFILE='$PROFILE' (expected: max-speed | lossless)"
    exit 2
    ;;
esac

if [ "$ENABLE_VISION" = "1" ]; then
  "$ROOT/vision-enc.sh" || echo "WARNING: vision sidecar failed to start; text serving continues."
fi

FRONT_LOOP_ARGS=""
if [ -f "$LOOP_ADAPTER_DIR/loop.json" ]; then
  ARGS+=("--setenv" "DSGB10_LOOP_ADAPTER=$LOOP_ADAPTER_DIR")
  FRONT_LOOP_ARGS="--loop-alias"
fi

export DSGB10_PROD=1
export DSGB10_ADDR="$LISTEN_ADDR"
export DSGB10_PORT="$LISTEN_PORT"
export DSGB10_KEY_FILE="$API_KEY_FILE"
export DSGB10_ENGINE_ARGS="${ARGS[*]} ${PICO_EXTRA:-}"
export DSGB10_FRONT_ARGS="--tokenizer $TOKENIZER --model-name $MODEL_NAME --encoding $MODEL_ENCODING --prediction --max-image-rows-in-flight 40000 --top-p 1.0 --thinking-reserve 8192 --thinking-reserve-min 2048 $FRONT_LOOP_ARGS ${PICO_FRONT_EXTRA:-}"
[ "$ENABLE_VISION" = "1" ] && DSGB10_FRONT_ARGS="$DSGB10_FRONT_ARGS --vision-addr 127.0.0.1:$VISION_PORT"

echo "Starting Pico v2 (spark-max) | model=$MODEL_NAME (encoding $MODEL_ENCODING) | profile=$PROFILE | hairpin=$USE_HAIRPIN | port=$LISTEN_PORT"
cd "$SRC"
exec engine/server/service.sh start
