#!/usr/bin/env bash
# The commands that trained final-avg3-end25.pt, then the averaging step.
# Arguments are copied from the run records of 2026-09-30 and 2026-10-01.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export WANDB_MODE="${WANDB_MODE:-disabled}"
PRETRAINED="${PRETRAINED:?Set PRETRAINED to the English LibriSpeech pretrained.pt (see README)}"
LANG_DIR="${LANG_DIR:-data/lang_bpe_500}"
EXP="${EXP:-zipformer/exp_ft}"
common=(--world-size 1 --exp-dir "$EXP" --manifest-dir "${MANIFESTS:-data/fbank}" --use-fp16 0 --use-bf16 1 --base-lr 0.003
    --bpe-model "$LANG_DIR/bpe.model" --use-mux 0 --on-the-fly-feats 1 --enable-musan 0
    --max-duration 400 --num-workers 6 --save-every-n 2000 --keep-last-k 5
    --average-period "${AVERAGE_PERIOD:-200}")  # lower it for small datasets, see README

# Stage 1, epochs 1-5: only the encoder starts from the English model.
python zipformer/finetune.py "${common[@]}" --num-epochs 5 --start-epoch 1 \
    --do-finetune 1 --init-modules encoder --finetune-ckpt "$PRETRAINED"

# Stage 2, epochs 6-25: faster learning-rate decay.
# The original was launched with --num-epochs 50 and stopped after epoch 25.
# That does not affect the learning-rate schedule.
python zipformer/finetune.py "${common[@]}" --num-epochs 25 --start-epoch 6 \
    --do-finetune 0 --lr-batches 30000 --lr-epochs 3

# Average of epochs 23-25, written to $EXP/epoch-25-avg-3.pt
python zipformer/generate_averaged_model.py --epoch 25 --avg 3 --exp-dir "$EXP" \
    --tokens "$LANG_DIR/tokens.txt"
