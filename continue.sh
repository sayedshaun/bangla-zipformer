#!/usr/bin/env bash
# Fine-tune the released weights on your own Bangla data. Usage: EPOCHS=10 ./continue.sh
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export WANDB_MODE="${WANDB_MODE:-disabled}"
python zipformer/finetune.py --world-size 1 --num-epochs "${EPOCHS:-10}" --start-epoch 1 \
    --exp-dir "${EXP:-zipformer/exp_continue}" --manifest-dir "${MANIFESTS:-data/fbank}" \
    --bpe-model data/lang_bpe_500/bpe.model \
    --do-finetune 1 --finetune-ckpt "${WEIGHTS:-final-avg3-end25.pt}" \
    --base-lr 0.0005 --lr-batches 30000 --lr-epochs 3 --use-fp16 0 --use-bf16 1 \
    --use-mux 0 --on-the-fly-feats 1 --enable-musan 0 \
    --max-duration 400 --num-workers 6 --save-every-n 2000 --keep-last-k 5
