#!/bin/bash
# Optional image & video encoder sidecar beside Pico v2. Text serving does not require this.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
MODEL_VARIANT="${MODEL_VARIANT:-official}"
VISION_PORT="${VISION_PORT:-18950}"
VISION_IMAGE="${VISION_IMAGE:-dsgx10-vision:v2}"

CKPT_DIR="$DATA_DIR/ckpt-official"
[ "$MODEL_VARIANT" = "abliterated" ] && [ -d "$DATA_DIR/ckpt-ablit" ] && CKPT_DIR="$DATA_DIR/ckpt-ablit"

# The checkpoint may be (or link into) a Hugging Face cache snapshot, whose files are relative
# symlinks to ../../blobs. Mount the resolved directory and the cache at their host paths so
# those links resolve inside the container as they do outside it.
HF_CACHE="$HOME/.cache/huggingface"
MODEL_DIR="$(readlink -f "$CKPT_DIR")"

if docker ps --format '{{.Names}}' | grep -qx dsgx10-vision; then
  echo "dsgx10-vision already running"
  exit 0
fi

docker rm -f dsgx10-vision >/dev/null 2>&1 || true
docker run -d --name dsgx10-vision --restart unless-stopped --gpus all --net=host --memory=6g \
  -e VISION_PRELOAD=1 \
  -v "$MODEL_DIR:$MODEL_DIR:ro" \
  -v "$HF_CACHE:$HF_CACHE:ro" \
  -v "$HF_CACHE:/root/.cache/huggingface:ro" \
  -v "$ROOT/ds41f-4xgx10-switchless/tools/vision:/app:ro" \
  --entrypoint python3 \
  "$VISION_IMAGE" \
  /app/vision_encoder.py --host 127.0.0.1 --port "$VISION_PORT" --model "$MODEL_DIR"

for _ in $(seq 1 90); do
  if docker logs dsgx10-vision 2>&1 | grep -q "loaded "; then
    docker logs dsgx10-vision 2>&1 | grep "loaded "
    echo "dsgx10-vision ready on 127.0.0.1:$VISION_PORT"
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx dsgx10-vision; then
    docker logs dsgx10-vision 2>&1 | tail -n 40
    exit 1
  fi
  sleep 2
done
echo "Timed out waiting for dsgx10-vision"
exit 1
