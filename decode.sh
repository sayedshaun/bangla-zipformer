#!/usr/bin/env bash
# Score a model with beam search. Usage: ./decode.sh [bn_test|bn_dev]
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export BN_DECODE_SETS="${1:-bn_test}"
weights=$(realpath "${WEIGHTS:-final-avg3-end25.pt}")
exp=${EXP:-$PWD/zipformer/exp_released}
mkdir -p "$exp"
ln -sfn "$weights" "$exp/epoch-25.pt"
python zipformer/decode.py --epoch 25 --avg 1 --use-averaged-model 0 --exp-dir "$exp" \
    --manifest-dir "${MANIFESTS:-data/fbank}" --bpe-model "${LANG_DIR:-data/lang_bpe_500}/bpe.model" \
    --decoding-method modified_beam_search --beam-size 4 \
    --on-the-fly-feats 1 --max-duration 100 --num-workers 2
