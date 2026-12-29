#!/usr/bin/env python3
"""Convert NeMo-style JSON manifests (audio_filepath/text/duration) to lhotse cuts.

Audio paths are relative to the folder in the BN_DATA_ROOT environment variable. Files are a
mix of WAV and FLAC that all carry a .wav extension; soundfile sniffs the format.
"""
import gzip
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

from lhotse import CutSet, Recording, SupervisionSegment
from lhotse.audio import AudioSource

ROOT = Path(os.environ["BN_DATA_ROOT"])
SPLITS = {"train": "train_manifest.json", "dev": "dev_manifest.json", "test": "test_manifest.json"}


TAG = re.compile(r"\{[^{}]*\}")


def clean(text):
    """Drop {...} annotation tags (English/Bangla glosses, not spoken) and tidy spaces."""
    text = re.sub(r"\s+", " ", TAG.sub("", text)).strip()
    return re.sub(r"\s+([।,?!.\-])", r"\1", text)


def build(line):
    d = json.loads(line)
    text = clean(d["text"])
    if not text:
        return None
    path = str((ROOT / d["audio_filepath"]).resolve())
    # Trust the manifest duration (16 kHz mono throughout) rather than opening
    # ~800k files just to read headers, which is disk-bound on this machine.
    frames = round(d["duration"] * 16000)
    cid = Path(path).stem
    rec = Recording(
        id=cid,
        sources=[AudioSource(type="file", channels=[0], source=path)],
        sampling_rate=16000,
        num_samples=frames,
        duration=frames / 16000,
    )
    sup = SupervisionSegment(
        id=cid, recording_id=cid, start=0.0, duration=rec.duration,
        text=text, language="Bengali",
    )
    return _cut(rec, sup)


def _cut(rec, sup):
    cut = rec.to_cut()
    cut.supervisions = [sup]
    return cut


if __name__ == "__main__":
    out = Path("data/fbank")
    out.mkdir(parents=True, exist_ok=True)
    for split, fn in SPLITS.items():
        with open(ROOT / "data" / fn) as f:
            lines = [l for l in f if l.strip()]
        with Pool(16) as p:
            cuts = CutSet.from_cuts(c for c in p.imap(build, lines, chunksize=500) if c is not None)
        dst = out / f"bn_cuts_{split}.jsonl.gz"
        cuts.to_file(dst)
        print(split, len(cuts), "of", len(lines), dst, flush=True)
        if split == "train":
            lang = Path("data/lang_bpe_500")
            lang.mkdir(parents=True, exist_ok=True)
            with open(lang / "transcript_words.txt", "w") as f:
                for c in cuts:
                    f.write(c.supervisions[0].text + "\n")
