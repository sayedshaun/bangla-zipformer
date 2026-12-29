# Bangla Zipformer

Bangla speech recognition with a 65.5M-parameter [Zipformer](https://arxiv.org/abs/2310.11230) transducer, fine-tuned from an English LibriSpeech model on about 1,210 hours of Bangla speech. This repository has the training code, tokenizer and training records. It builds on [icefall](https://github.com/k2-fsa/icefall).

## Results

Beam search, beam size 4:

| Set | Clips | WER % | CER % |
|---|---:|---:|---:|
| Dev | 5,282 | 14.17 | 4.29 |
| Test | 10,485 | 14.37 | 4.30 |

WER counts punctuation attached to words. CER ignores punctuation. Both sets are splits made after pooling the source datasets. The averaging window and beam size were chosen on dev.

## Setup

Trained with Python 3.12 on one RTX 5080 (16 GB).

```bash
git clone https://github.com/sayed-shaun/bangla-zipformer.git
cd bangla-zipformer
pip install -r requirements.txt
# Install a k2 build matching your torch and CUDA (we used 1.24.4):
# https://k2-fsa.github.io/k2/installation/index.html
./setup.sh    # fetches icefall at the pinned commit
```

## Weights

Download `final-avg3-end25.pt` (251 MB) from the [v1.0 release](https://github.com/sayed-shaun/bangla-zipformer/releases/tag/v1.0) into the project folder and check it:

```bash
wget https://github.com/sayed-shaun/bangla-zipformer/releases/download/v1.0/final-avg3-end25.pt
sha256sum -c SHA256SUMS
```

It is the average of epochs 23-25. Use it with the included tokenizer, `data/lang_bpe_500/unigram_500.model` (`bpe.model` is the same file).

## Data

Audio and transcripts are not included. To prepare your own:

1. Put `train_manifest.json`, `dev_manifest.json` and `test_manifest.json` in `$BN_DATA_ROOT/data/`. Each line is a JSON object with `audio_filepath` (relative to `BN_DATA_ROOT`), `text` and `duration` in seconds. Audio must be 16 kHz mono.
2. Run `BN_DATA_ROOT=/path/to/data python local/prepare_bn.py`. It writes `data/fbank/bn_cuts_{train,dev,test}.jsonl.gz`.

`training_records/data_stats.json` lists the hours per source used for this model.

## Train

Download `exp/pretrained.pt` from the [English model](https://huggingface.co/Zengwei/icefall-asr-librispeech-zipformer-2023-05-15), then:

```bash
PRETRAINED=/path/to/pretrained.pt ./train.sh
```

This runs 25 epochs and writes the final model to `zipformer/exp_ft/epoch-25-avg-3.pt`. On 1,210 hours of audio it took us about 4 days. Fast storage (NVMe) helps a lot. If you run out of GPU memory, lower `--max-duration` in the script.

**How much audio you need:** starting from the English model takes thousands of batches before it recognizes anything. In our run the loss only began to fall steadily after about 3,000 batches. In a test with 4 hours of audio, 25 epochs was just 750 batches and the model still scored 100% WER. With a small Bangla dataset, continue from the released weights instead (next section).

**Under about 10 hours of audio:** `train.sh` also needs `AVERAGE_PERIOD=10 ./train.sh`. Without it, the final averaging step can stop with `AssertionError: 0` after training finishes.

### Continue from the released weights

Best for adapting to your own Bangla data, especially a small dataset. It needs `final-avg3-end25.pt` and the included tokenizer:

```bash
EPOCHS=10 ./continue.sh
WEIGHTS=zipformer/exp_continue/epoch-10.pt ./decode.sh bn_dev
```

The learning rate is a starting point, not a tuned value. Compare with the released weights on your dev set.

### Train another language

The included tokenizer only covers Bangla, so train a new one. `prepare_bn.py` saves your training text in `data/lang_bpe_500/transcript_words.txt`:

```bash
mkdir -p data/lang_mine
python local/train_bpe_model.py --lang-dir data/lang_mine \
    --transcript data/lang_bpe_500/transcript_words.txt --vocab-size 500
LANG_DIR=data/lang_mine EXP=zipformer/exp_mine PRETRAINED=/path/to/pretrained.pt ./train.sh
LANG_DIR=data/lang_mine WEIGHTS=zipformer/exp_mine/epoch-25-avg-3.pt ./decode.sh bn_dev
```

`prepare_bn.py` also removes text inside `{...}`, which marks glosses in our data. The split names keep their `bn_` prefix.

## Evaluate

```bash
./decode.sh bn_test                                               # released weights
WEIGHTS=zipformer/exp_ft/epoch-25-avg-3.pt ./decode.sh bn_dev    # your own model
```

This scores the prepared `bn_test` or `bn_dev` split. Transcripts and WER are written to `zipformer/exp_released/modified_beam_search/`; set `EXP` to use another folder.

## Project layout

| Path | Contents |
|---|---|
| `zipformer/` | Model, training (`finetune.py`), data loading (`bn_datamodule.py`), decoding and the ONNX export |
| `local/` | Data preparation, tokenizer training and scoring |
| `data/lang_bpe_500/` | Tokenizer |
| `training_records/` | Run settings, per-epoch dev WER, averaging sweep and final scores |

## Reproducibility

The training and decoding scripts were restored to the versions used in October 2026 and checked against the original logs. Replaying the start of training gave the same first-batch loss (7.67) and first validation loss (7.533) as the original run. Decoding 263 test clips gave the original transcript for 260. A small difference in the data loader during epochs 1-5 could not be recovered. Expect close results from a retrain, not identical weights.

## License

Code is under Apache-2.0 (`LICENSE`), including the scripts adapted from icefall. The model weights are under CC BY-SA 4.0 (`LICENSE-WEIGHTS-CC-BY-SA-4.0`).
