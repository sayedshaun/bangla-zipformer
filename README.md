<div align="center">

# Bangla Zipformer

**Bangla (Bengali) speech recognition: training code, tokenizer and weights**

[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ONNX%20model-FFD21E)](https://huggingface.co/SayedShaun/bangla-zipformer-onnx)
[![Weights](https://img.shields.io/badge/PyTorch%20weights-v1.0-EE4C2C?logo=pytorch&logoColor=white)](https://github.com/sayedshaun/bangla-zipformer/releases/tag/v1.0)
[![Code license](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Weights license](https://img.shields.io/badge/weights-CC%20BY--SA%204.0-green)](LICENSE-WEIGHTS-CC-BY-SA-4.0)

[Quick start](#quick-start) · [Results](#results) · [Setup](#setup) · [Train](#train) · [Evaluate](#evaluate) · [Limitations](#limitations)

</div>

A 65.5M-parameter [Zipformer](https://arxiv.org/abs/2310.11230) transducer, fine-tuned from an English model on about 1,210 hours of Bangla speech. Built on [icefall](https://github.com/k2-fsa/icefall).

| I want to... | Go to |
|---|---|
| Transcribe Bangla audio | [Quick start](#quick-start), no training tools needed |
| Adapt the model to my own Bangla data | [Continue from the released weights](#continue-from-the-released-weights) |
| Train on a large Bangla dataset | [Train from the English model](#train-from-the-english-model) |
| Train another language | [Train another language](#train-another-language) |

## Quick start

The easiest way to use the model is the ONNX version on Hugging Face: **[SayedShaun/bangla-zipformer-onnx](https://huggingface.co/SayedShaun/bangla-zipformer-onnx)**. It runs on a CPU and doesn't need PyTorch, k2 or this repository.

```bash
pip install sherpa-onnx numpy soundfile huggingface_hub
```

```python
import sherpa_onnx
import soundfile as sf
from huggingface_hub import snapshot_download

d = snapshot_download("SayedShaun/bangla-zipformer-onnx", allow_patterns=["int8/*", "tokens.txt"])
asr = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=f"{d}/int8/encoder.onnx",
    decoder=f"{d}/int8/decoder.onnx",
    joiner=f"{d}/int8/joiner.onnx",
    tokens=f"{d}/tokens.txt",
    num_threads=4,
    decoding_method="modified_beam_search",
)

audio, sample_rate = sf.read("audio.wav", dtype="float32")
if audio.ndim > 1:
    audio = audio.mean(axis=1)  # stereo to mono

stream = asr.create_stream()
stream.accept_waveform(sample_rate, audio)
asr.decode_stream(stream)
print(stream.result.text)
```

Split audio longer than about 20 seconds first. The [model page](https://huggingface.co/SayedShaun/bangla-zipformer-onnx) covers GPU use, other precisions and speed.

## Results

| Version | Size | Test WER % | Test CER % | Dev WER % | Dev CER % |
|---|---:|---:|---:|---:|---:|
| PyTorch (this repository) | 262 MB | **14.37** | **4.30** | 14.17 | 4.29 |
| ONNX int8 (Hugging Face) | 71 MB | 14.44 | 4.32 | 14.30 | 4.31 |

Beam search with beam size 4, on 10,485 test and 5,282 dev clips. Lower is better. WER counts punctuation attached to words; CER ignores punctuation. Dev and test are held-out clips from the training sources. The averaging window and beam size were chosen on dev.

### Training data: 1,209.6 hours from nine sources

| Source | Hours | Share | Training clips | Test clips | Test WER % |
|---|---:|---:|---:|---:|---:|
| IndicVoices | 632.0 | 52.2% | 328,372 | 4,482 | 11.7 |
| OpenSLR-53 | 211.3 | 17.5% | 214,332 | 2,867 | 11.1 |
| Vaani | 159.1 | 13.2% | 114,634 | 1,638 | 24.7 |
| Kathbath | 82.3 | 6.8% | 46,459 | 634 | 10.0 |
| Common Voice | 73.2 | 6.1% | 43,892 | 539 | 14.4 |
| Shrutilipi | 27.6 | 2.3% | 17,554 | 219 | 20.2 |
| FLEURS | 15.3 | 1.3% | 4,240 | 60 | 14.6 |
| BEN10 (dialects) | 6.0 | 0.5% | 1,272 | 16 | 78.4 |
| OpenSLR-37 | 2.9 | 0.2% | 1,850 | 30 | 15.7 |
| **Total** | **1,209.6** | **100%** | **772,605** | **10,485** | **14.4** |

Training used only clips of 1-20 seconds, about 1,168 of these hours. Test WER is for the PyTorch model with beam search. BEN10 has only 16 test clips, so its score is a rough indication. References are on the [model page](https://huggingface.co/SayedShaun/bangla-zipformer-onnx).

## Setup

You need this for training or for decoding with PyTorch. Training needs an NVIDIA GPU that supports bf16. We used Python 3.12 and one RTX 5080 (16 GB).

**1. Get the code and install the packages**

```bash
git clone https://github.com/sayedshaun/bangla-zipformer.git
cd bangla-zipformer
pip install -r requirements.txt
```

**2. Install [k2](https://k2-fsa.github.io/k2/installation/index.html)**, choosing a build that matches your PyTorch and CUDA versions. We used 1.24.4.

**3. Fetch icefall at the pinned commit**

```bash
./setup.sh
```

**4. Download the weights (262 MB) and check them**

```bash
wget https://github.com/sayedshaun/bangla-zipformer/releases/download/v1.0/final-avg3-end25.pt
sha256sum -c SHA256SUMS
```

They are the average of epochs 23-25. Use them with the included tokenizer, `data/lang_bpe_500/unigram_500.model` (`bpe.model` is the same file).

## Prepare your data

Audio and transcripts are not included. Audio must be 16 kHz mono. Arrange yours like this:

```
/path/to/data/              # BN_DATA_ROOT
├── data/
│   ├── train_manifest.json
│   ├── dev_manifest.json
│   └── test_manifest.json
└── audio/...
```

Each manifest line is one JSON object. `audio_filepath` is relative to `BN_DATA_ROOT`, and `duration` is in seconds:

```json
{"audio_filepath": "audio/clip_0001.wav", "text": "আমি বাংলায় কথা বলি।", "duration": 2.4}
```

Then run:

```bash
BN_DATA_ROOT=/path/to/data python local/prepare_bn.py
```

This writes `data/fbank/bn_cuts_{train,dev,test}.jsonl.gz`. It also removes text inside `{...}`, which marks glosses in our data.

## Train

### Continue from the released weights

Best for adapting to your own Bangla data, especially a small dataset:

```bash
EPOCHS=10 ./continue.sh
WEIGHTS=zipformer/exp_continue/epoch-10.pt ./decode.sh bn_dev
```

The learning rate is a starting point, not a tuned value. Compare with the released weights on your dev set.

### Train from the English model

This is how the released model was trained. Download `exp/pretrained.pt` from the [English model](https://huggingface.co/Zengwei/icefall-asr-librispeech-zipformer-2023-05-15), then:

```bash
PRETRAINED=/path/to/pretrained.pt ./train.sh
```

It runs 25 epochs and writes the final model to `zipformer/exp_ft/epoch-25-avg-3.pt`. On 1,210 hours of audio it took us about 4 days. Fast storage (NVMe) helps a lot.

> [!IMPORTANT]
> **This needs a lot of audio.** In our run the loss only began to fall steadily after about 3,000 batches. In a test with 4 hours of audio, 25 epochs was just 750 batches and the model still scored 100% WER. With a small Bangla dataset, continue from the released weights instead.

### Train another language

The included tokenizer only covers Bangla, so train a new one first. `prepare_bn.py` saves your training text in `data/lang_bpe_500/transcript_words.txt`:

```bash
mkdir -p data/lang_mine
python local/train_bpe_model.py --lang-dir data/lang_mine \
    --transcript data/lang_bpe_500/transcript_words.txt --vocab-size 500

LANG_DIR=data/lang_mine EXP=zipformer/exp_mine PRETRAINED=/path/to/pretrained.pt ./train.sh
LANG_DIR=data/lang_mine WEIGHTS=zipformer/exp_mine/epoch-25-avg-3.pt ./decode.sh bn_dev
```

These steps run, but we have not trained a full model in another language. Split names keep their `bn_` prefix.

### Troubleshooting

| Problem | Fix |
|---|---|
| Out of GPU memory | Lower `--max-duration` in `train.sh` or `continue.sh` |
| `AssertionError: 0` after `train.sh` finishes training (under about 10 hours of audio) | Run `AVERAGE_PERIOD=10 ./train.sh` |

## Evaluate

```bash
# Released weights
./decode.sh bn_test

# Your own model
WEIGHTS=zipformer/exp_ft/epoch-25-avg-3.pt EXP=$PWD/zipformer/exp_eval ./decode.sh bn_dev
```

This scores your prepared `bn_test` or `bn_dev` split. Transcripts and WER are written to `modified_beam_search/` inside `EXP` (default `zipformer/exp_released`).

## Project layout

```
├── train.sh, continue.sh, decode.sh   training and scoring commands
├── setup.sh, env.sh                   icefall download and paths
├── zipformer/                         model, training, decoding, ONNX export
├── local/                             data preparation, tokenizer training, scoring
├── data/lang_bpe_500/                 tokenizer
└── training_records/                  run settings, WER per epoch, final scores
```

## Limitations

- Expect worse results on noisy phone audio, new domains and regional dialects.
- Speaker overlap between training and test clips was not checked, so scores may be optimistic for new speakers.
- The model is not streaming, and it was trained on clips of up to 20 seconds.

## Reproducibility

The training and decoding scripts were restored to the versions used in October 2026 and checked against the original logs. Replaying the start of training gave the same first-batch loss (7.67) and first validation loss (7.533) as the original run. Decoding 263 test clips gave the original transcript for 260. A small difference in the data loader during epochs 1-5 could not be recovered. Expect close results from a retrain, not identical weights.

## License

- **Code:** [Apache-2.0](LICENSE), including the scripts adapted from icefall.
- **Model weights:** [CC BY-SA 4.0](LICENSE-WEIGHTS-CC-BY-SA-4.0).

## Acknowledgements

Built with [icefall](https://github.com/k2-fsa/icefall), [k2](https://github.com/k2-fsa/k2), [Lhotse](https://github.com/lhotse-speech/lhotse) and [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), starting from Zengwei Yao's [English LibriSpeech Zipformer](https://huggingface.co/Zengwei/icefall-asr-librispeech-zipformer-2023-05-15). Thanks to the creators of the Bangla speech datasets listed above.
