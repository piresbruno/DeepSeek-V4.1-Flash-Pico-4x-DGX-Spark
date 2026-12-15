# shellcheck shell=bash disable=SC2034
# Sourced by prepare-weights.sh, start.sh and smoke.sh after .env: which DeepSeek-V4.1-Flash release
# the cluster serves. MODEL_RELEASE picks the Hugging Face repository, the revision the kit was
# checked against, and the chat encoding of that release's encoding.py (dsfront --encoding).
#
#   1214 : deepseek-ai/DeepSeek-V4.1-Flash-1214. Same config, tokenizer and tensor names as 1017, new
#          weights in every shard, and an encoder under which a control token's spelling in a
#          message is plain text (ds41f-4xgx10-switchless/tools/vision/flash-1214.md).
#   1017 : deepseek-ai/DeepSeek-V4.1-Flash-1017, and the only one with the abliterated overlay.
#
# The two releases' files have the same names and sizes. Each node's weights and Engram directories
# carry a RELEASE file saying which one they hold; start.sh refuses a mismatch.
MODEL_RELEASE="${MODEL_RELEASE:-1214}"
case "$MODEL_RELEASE" in
  1214) MODEL_REPO="deepseek-ai/DeepSeek-V4.1-Flash-1214"
        MODEL_REVISION="${MODEL_REVISION:-8108c1f477ea07125394e8be834696f6f9b13cfe}" ;;
  1017) MODEL_REPO="deepseek-ai/DeepSeek-V4.1-Flash-1017"
        MODEL_REVISION="${MODEL_REVISION:-1bae0e1088993b9b82de08f59de5be5a34e42170}" ;;
  *) echo "ERROR: MODEL_RELEASE=$MODEL_RELEASE: 1214 or 1017" >&2; exit 2 ;;
esac
MODEL_ENCODING="$MODEL_RELEASE"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4.1-Flash-$MODEL_RELEASE}"
MODEL_VARIANT="${MODEL_VARIANT:-official}"
if [ "$MODEL_VARIANT" = "abliterated" ] && [ "$MODEL_RELEASE" != "1017" ]; then
  echo "ERROR: the abliterated overlay was made from 1017's weights; set MODEL_RELEASE=1017 or MODEL_VARIANT=official" >&2
  exit 2
fi
# What a node's RELEASE file says.
MODEL_STAMP="$MODEL_REPO@$MODEL_REVISION variant=$MODEL_VARIANT"
