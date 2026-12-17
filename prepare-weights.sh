#!/bin/bash
# Download a DeepSeek-V4.1-Flash release (MODEL_RELEASE in .env: 1214, or 1017 with its optional Keys
# abliterated wo_b L10-35 overlay), convert it into per-rank .dsw files, pack the Engram tables and
# the vision bundle, and distribute across all 4 DGX Sparks.
#
# Usage (from rank 0 after ./build.sh, with the service stopped: the converter needs rank 0's GPU):
#   ./prepare-weights.sh [--official | --abliterated] [--skip-distribute] [--keep-checkpoint]
#     --skip-distribute   prepare rank 0's files only (rerun without it for ranks 1..3)
#     --keep-checkpoint   leave the staged checkpoint in place at the end
#
# The checkpoint is 475 GiB and a Spark's disk is 1 TB, so it is never all here at once
# (tools/stage_ckpt.py). Two stages, each resumable:
#   weights : 46 shards (286 GiB) and stand-ins for the two Engram-table shards. Each rank file
#             (72 GiB) is converted, verified against the checkpoint, sent to its node, compared by
#             SHA-256 there and deleted here. The vision bundle (1 GiB) is packed from the same files.
#   engram  : those 46 shards are deleted; the two table shards (189 GiB) come in full. Each rank's
#             tables (47 GiB) are packed, sent and deleted here likewise.
# Peak use on rank 0 is about 430 GiB. The checkpoint is deleted at the end unless --keep-checkpoint.
#
# MODEL_CKPT_DIR (in .env or the environment) names a complete copy of the checkpoint's shards that
# is already somewhere this node can read, a NAS mount for one. They are read in place and never
# written or deleted: no shard is downloaded or staged, and rank 0 needs only the room for what it
# keeps (125 GiB). Only the shards are taken from there: the index, configs, tokenizer and reference
# code always come from the repository at the pinned revision. Every shard is hashed against the
# repository first (a full read of the 475 GiB). MODEL_CKPT_VERIFY=0 checks sizes only, which
# cannot tell one release's shards from another's (they have the same sizes): use it only for a
# copy something else has already verified.
#
# Every node's weights/ and engram/ carry a RELEASE file naming the repository and revision they
# hold; files of another release are replaced, and the kept sessions (spill/) cleared with them.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/ds41f-4xgx10-switchless"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

SKIP_DISTRIBUTE=0
KEEP_CKPT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --official) MODEL_VARIANT="official"; shift ;;
    --abliterated) MODEL_VARIANT="abliterated"; shift ;;
    --skip-distribute) SKIP_DISTRIBUTE=1; shift ;;
    --keep-checkpoint) KEEP_CKPT=1; shift ;;
    *) echo "Usage: $0 [--official | --abliterated] [--skip-distribute] [--keep-checkpoint]"; exit 2 ;;
  esac
done
# shellcheck disable=SC1091
source "$ROOT/model-release.sh"

DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
FLEET_CONF="${FLEET_CONF:-$ROOT/fleet.conf}"
if [ ! -f "$FLEET_CONF" ]; then
  echo "ERROR: $FLEET_CONF not found. Copy fleet.conf.example -> fleet.conf first."
  exit 1
fi
# shellcheck disable=SC1090
source "$FLEET_CONF"

CONVERT="$SRC/engine/build/weights/dsw_convert"
VERIFY="$SRC/engine/build/weights/dsw_verify"
PACK="$SRC/engine/build/engram/engram_pack"
STAGE="$ROOT/tools/stage_ckpt.py"
for bin in "$CONVERT" "$VERIFY" "$PACK"; do
  test -x "$bin" || { echo "Run ./build.sh first ($bin is missing)"; exit 1; }
done
HF_BIN="$(command -v hf || command -v huggingface-cli || true)"
if [ -z "$HF_BIN" ]; then
  echo "ERROR: Install huggingface_hub CLI first: pip install -U huggingface_hub"
  exit 1
fi
if pgrep -x dsgb10_rank >/dev/null; then
  echo "ERROR: the engine is running on this node. Stop the service first (./stop.sh): the converter needs the GPU,"
  echo "       and a running engine must not have its weights replaced under it."
  exit 1
fi

CKPT="$DATA_DIR/ckpt-src-$MODEL_RELEASE"      # the staged checkpoint, deleted at the end
LOCAL_CKPT=0
SHARDS_DIR=""
if [ -n "${MODEL_CKPT_DIR:-}" ]; then         # a complete copy's shards elsewhere, linked into $CKPT
  [ -d "$MODEL_CKPT_DIR" ] || { echo "ERROR: MODEL_CKPT_DIR=$MODEL_CKPT_DIR is not a directory"; exit 1; }
  SHARDS_DIR="$(cd "$MODEL_CKPT_DIR" && pwd)"
  LOCAL_CKPT=1
fi
BUNDLE_STAMP="$MODEL_REPO@$MODEL_REVISION"    # the bundle holds no weights the variant changes
BUNDLE="$DATA_DIR/ckpt-$MODEL_RELEASE"        # what rank 0 keeps: the vision tensors, tokenizer, configs
mkdir -p "$DATA_DIR/weights" "$DATA_DIR/engram-src" "$DATA_DIR/engram" \
         "$DATA_DIR/spill" "$DATA_DIR/logs" "$DATA_DIR/service" "$DATA_DIR/bin" "$CKPT"

# --- where each rank's files go -------------------------------------------------------------------
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=10)
target() {  # the ssh destination of rank $1: its ring address when that answers, else its SSH name
  local ssh_target ring_ip user_part=""
  case "$1" in
    1) ssh_target="$RANK1_SSH"; ring_ip="$RANK1_PREV_IP0" ;;
    2) ssh_target="$RANK2_SSH"; ring_ip="$RANK2_PREV_IP0" ;;
    3) ssh_target="$RANK3_SSH"; ring_ip="$RANK3_NEXT_IP0" ;;
  esac
  [[ "$ssh_target" == *"@"* ]] && user_part="${ssh_target%@*}@"
  if [ -n "$ring_ip" ] && "${SSH[@]}" -o ConnectTimeout=5 "${user_part}${ring_ip}" true >/dev/null 2>&1; then
    echo "${user_part}${ring_ip}"
  else
    echo "$ssh_target"
  fi
}
RANKS="1 2 3 0"   # rank 0 last: its files stay here, so the others pass through while there is most room
[ "$SKIP_DISTRIBUTE" -eq 1 ] && RANKS="0"
# shellcheck disable=SC2088  # the tilde is for the remote shell
base() {  # rank $1's data directory, as its own shell writes it
  if [ "$1" -eq 0 ]; then echo "$DATA_DIR"; else echo "~/dsgb10"; fi
}
on_rank() {  # run a command on rank $1 (rank 0 is here)
  local r="$1"; shift
  if [ "$r" -eq 0 ]; then bash -c "$*"; else "${SSH[@]}" "$(target "$r")" "$*"; fi
}
stamp_is() {  # does rank $1's directory $2 (weights|engram) hold this release?
  [ "$(on_rank "$1" "cat $(base "$1")/$2/RELEASE 2>/dev/null" || true)" = "$MODEL_STAMP" ]
}
stamp() {
  on_rank "$1" "echo '$MODEL_STAMP' > $(base "$1")/$2/RELEASE"
}
send() {  # copy files to rank $1's directory $2 and check each by SHA-256 there; rank 0's just move
  local r="$1" sub="$2" t f name here there
  shift 2
  if [ "$r" -eq 0 ]; then
    for f in "$@"; do
      [ "$(dirname "$f")" = "$DATA_DIR/$sub" ] && continue
      case "$f" in
        *engram_hashmap.bin) cp -f "$f" "$DATA_DIR/$sub/" ;;   # small, and the other ranks get it too
        *) mv -f "$f" "$DATA_DIR/$sub/" ;;                     # never two copies of a 25 GiB table here
      esac
    done
    return 0
  fi
  t="$(target "$r")"
  for f in "$@"; do
    name="$(basename "$f")"
    echo "  rank $r: $name -> $t"
    scp -q -o BatchMode=yes "$f" "$t:~/dsgb10/$sub/$name.part"
    here="$(sha256sum "$f" | cut -d' ' -f1)"
    there="$("${SSH[@]}" "$t" "sha256sum ~/dsgb10/$sub/$name.part | cut -d' ' -f1")"
    [ "$here" = "$there" ] || { echo "ERROR: $name arrived damaged on rank $r"; exit 1; }
    "${SSH[@]}" "$t" "mv ~/dsgb10/$sub/$name.part ~/dsgb10/$sub/$name"
  done
}
need_free() {  # at least $1 GiB free under DATA_DIR
  local free
  free=$(( $(df --output=avail -k "$DATA_DIR" | tail -1) / 1048576 ))
  if [ "$free" -lt "$1" ]; then
    echo "ERROR: $DATA_DIR has $free GiB free and this stage needs $1 GiB more. Free some space and rerun."
    exit 1
  fi
}
fetch_stage() {  # stage $1: stand-ins made, the shards it reads downloaded and checked
  local stage="$1" full
  [ "$LOCAL_CKPT" -eq 1 ] && return 0
  full="$(python3 "$STAGE" prepare "$MODEL_REPO" "$MODEL_REVISION" "$CKPT" --stage "$stage")"
  # shellcheck disable=SC2086
  "$HF_BIN" download "$MODEL_REPO" $full --revision "$MODEL_REVISION" --local-dir "$CKPT"
  python3 "$STAGE" verify "$MODEL_REPO" "$MODEL_REVISION" "$CKPT"
}

if [ "$SKIP_DISTRIBUTE" -eq 0 ]; then
  for r in 1 2 3; do
    t="$(target "$r")"
    "${SSH[@]}" "$t" "mkdir -p ~/dsgb10/weights ~/dsgb10/engram ~/dsgb10/spill ~/dsgb10/logs ~/dsgb10/service ~/dsgb10/bin" \
      || { echo "ERROR: cannot reach rank $r ($t)"; exit 1; }
    if "${SSH[@]}" "$t" "pgrep -x dsgb10_rank >/dev/null"; then
      echo "ERROR: the engine is running on rank $r. Stop the service first (./stop.sh)."; exit 1
    fi
  done
fi

echo "=== [1/5] $MODEL_STAMP: configs, tokenizer and reference code ==="
"$HF_BIN" download "$MODEL_REPO" --revision "$MODEL_REVISION" --exclude "*.safetensors" --local-dir "$CKPT"
if [ "$LOCAL_CKPT" -eq 1 ]; then
  echo "Reading the shards in place: $SHARDS_DIR"
  # the copy's own index, if it has one, must be this revision's
  if [ -f "$SHARDS_DIR/model.safetensors.index.json" ] \
     && ! cmp -s "$SHARDS_DIR/model.safetensors.index.json" "$CKPT/model.safetensors.index.json"; then
    echo "ERROR: $SHARDS_DIR/model.safetensors.index.json is not $MODEL_REPO@$MODEL_REVISION's"; exit 1
  fi
  python3 "$STAGE" link "$MODEL_REPO" "$MODEL_REVISION" "$CKPT" --shards "$SHARDS_DIR"
  if [ "${MODEL_CKPT_VERIFY:-1}" = "0" ]; then
    echo "WARNING: MODEL_CKPT_VERIFY=0: shard sizes only, their contents are not checked against the repository"
    python3 "$STAGE" verify "$MODEL_REPO" "$MODEL_REVISION" "$CKPT" --sizes
  else
    python3 "$STAGE" verify "$MODEL_REPO" "$MODEL_REVISION" "$CKPT" --complete
  fi
fi

# The abliterated variant (1017 only): a view of the checkpoint whose index sends wo_b L10-35 to the overlay.
CKPT_FOR_CONVERT="$CKPT"
make_ablit_view() {
  local dl="$DATA_DIR/ckpt-ablit-overlay" view="$DATA_DIR/ckpt-ablit"
  echo "=== [2b/5] Keys abliterated wo_b L10-35 overlay (drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) ==="
  mkdir -p "$dl" "$view"
  "$HF_BIN" download drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated wo_b_l10_35_1017.safetensors --local-dir "$dl"
  find "$CKPT" -mindepth 1 -maxdepth 1 ! -name '.*' ! -name '*.standin' -printf '%f\n' | while read -r name; do
    [ "$name" = "model.safetensors.index.json" ] && continue
    ln -sfn "$CKPT/$name" "$view/$name"
  done
  ln -sfn "$dl/wo_b_l10_35_1017.safetensors" "$view/wo_b_l10_35_1017.safetensors"
  python3 - "$CKPT/model.safetensors.index.json" "$view/model.safetensors.index.json" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
idx = json.load(open(src))
wm = idx["weight_map"]
changed = 0
for key in list(wm):
    parts = key.split(".")
    if len(parts) >= 4 and parts[0] == "layers" and parts[2] == "attn" and parts[3] == "wo_b":
        layer = int(parts[1])
        if 10 <= layer <= 35:
            wm[key] = "wo_b_l10_35_1017.safetensors"
            changed += 1
if changed != 52:
    raise SystemExit(f"Expected 52 wo_b redirects, got {changed}")
json.dump(idx, open(dst, "w"))
print(f"Created abliterated overlay index ({changed} wo_b L10-35 redirects)")
PY
  CKPT_FOR_CONVERT="$view"
}

echo "=== [2/5] Weights stage: 46 shards, per-rank .dsw files (~72 GiB each), the vision bundle ==="
todo=""
for r in $RANKS; do stamp_is "$r" weights || todo="$todo $r"; done
bundle_ok() { [ "$(cat "$BUNDLE/RELEASE" 2>/dev/null || true)" = "$BUNDLE_STAMP" ]; }
if [ -n "$todo" ] || ! bundle_ok; then
  if [ "$LOCAL_CKPT" -eq 1 ]; then
    need_free 80                                        # one rank file here at a time
  else
    have=$(( $(du -sk "$CKPT" | cut -f1) / 1048576 ))   # 286 GiB of shards, a rank file here and one in flight
    need_free $(( 290 - (have < 290 ? have : 290) + 150 ))
  fi
  fetch_stage weights
  [ "$MODEL_VARIANT" = "abliterated" ] && make_ablit_view
  if ! bundle_ok; then                          # none yet, or another revision's
    rm -rf "$BUNDLE"
    python3 "$SRC/tools/vision/pack_vision.py" "$CKPT" "$BUNDLE"
    echo "$BUNDLE_STAMP" > "$BUNDLE/RELEASE"
  fi
  for r in $todo; do
    echo "--- rank $r"
    # another release's file, or a half-written one: clear it and the sessions kept from it
    b="$(base "$r")"
    on_rank "$r" "rm -f $b/weights/RELEASE $b/weights/rank${r}.dsw $b/weights/*.part $b/weights/*.tmp; rm -rf $b/spill/*"
    out="$DATA_DIR/weights/rank${r}.dsw"
    "$CONVERT" --ckpt "$CKPT_FOR_CONVERT" --rank "$r" --out "$out" --threads 4 --mem-gib 8
    "$VERIFY" --ckpt "$CKPT_FOR_CONVERT" --file "$out" --threads 4
    send "$r" weights "$out"
    [ "$r" -eq 0 ] || rm -f "$out"
    stamp "$r" weights
  done
else
  echo "SKIP: every rank holds $MODEL_STAMP"
fi
ln -sfn "$BUNDLE" "$DATA_DIR/ckpt-official"   # start.sh's tokenizer and vision-enc.sh's model directory

echo "=== [3/5] Engram stage: the two table shards, per-rank tables (~47 GiB each), the hash map ==="
todo=""
for r in $RANKS; do stamp_is "$r" engram || todo="$todo $r"; done
if [ -n "$todo" ]; then
  # the weight shards still here (286 GiB) are deleted before the table shards come; else make sure of the room
  if [ "$LOCAL_CKPT" -eq 1 ]; then
    need_free 55                                        # one rank's tables here at a time
  else
    [ $(( $(du -sk "$CKPT" | cut -f1) / 1048576 )) -ge 190 ] || need_free 290
  fi
  fetch_stage engram
  python3 "$SRC/engine/engram/py/make_hashmap_stdlib.py" "$CKPT" "$DATA_DIR/engram-src/engram_hashmap.bin"
  for r in $todo; do
    echo "--- rank $r"
    b="$(base "$r")"
    on_rank "$r" "rm -f $b/engram/RELEASE $b/engram/engram-l*-r${r}of4.bin $b/engram/engram_hashmap.bin $b/engram/*.part"
    "$PACK" "$CKPT" "$DATA_DIR/engram-src" "$r"
    send "$r" engram "$DATA_DIR/engram-src/engram-l1-r${r}of4.bin" "$DATA_DIR/engram-src/engram-l14-r${r}of4.bin" \
      "$DATA_DIR/engram-src/engram_hashmap.bin"
    rm -f "$DATA_DIR/engram-src/engram-l1-r${r}of4.bin" "$DATA_DIR/engram-src/engram-l14-r${r}of4.bin"
    stamp "$r" engram
  done
  rm -f "$DATA_DIR/engram-src/engram_hashmap.bin"
else
  echo "SKIP: every rank holds $MODEL_STAMP"
fi

echo "=== [4/5] Confidence gates and the API key ==="
cp -f "$ROOT/cfmlp_wave3.bin" "$ROOT/cfmlp_wave12.bin" "$HOME/"
cp -f "$SRC/tools/stack4/cfmlp_cml.bin" "$HOME/cfmlp_cml.bin"
if [ "$SKIP_DISTRIBUTE" -eq 0 ]; then
  for r in 1 2 3; do
    scp -q -o BatchMode=yes "$HOME/cfmlp_wave3.bin" "$HOME/cfmlp_wave12.bin" "$HOME/cfmlp_cml.bin" "$(target "$r"):~/"
  done
fi
if [ ! -s "${API_KEY_FILE:-$HOME/api-key}" ]; then
  python3 -c 'import secrets; print("sk-pico-" + secrets.token_hex(24))' > "${API_KEY_FILE:-$HOME/api-key}"
  chmod 600 "${API_KEY_FILE:-$HOME/api-key}"
  echo "Generated API key at ${API_KEY_FILE:-$HOME/api-key}"
fi

echo "=== [5/5] The staged checkpoint ==="
if [ "$LOCAL_CKPT" -eq 1 ]; then
  rm -rf "$CKPT" "$DATA_DIR/engram-src"   # $CKPT held links to the shards, not the shards
  echo "Left $SHARDS_DIR as it was; $BUNDLE stays for the tokenizer and the vision sidecar"
elif [ "$KEEP_CKPT" -eq 1 ]; then
  echo "Kept $CKPT (the engram stage's view: two table shards in full, stand-ins for the rest)"
else
  rm -rf "$CKPT" "$DATA_DIR/engram-src" "$DATA_DIR/ckpt-ablit"   # the overlay's view linked into the checkpoint
  echo "Deleted $CKPT; $BUNDLE stays for the tokenizer and the vision sidecar"
fi
echo "=== Weight preparation & distribution complete: $MODEL_STAMP ==="
