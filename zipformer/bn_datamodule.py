"""Bangla data module: lhotse cuts from local/prepare_bn.py, fbank computed on the fly."""
import logging
import os

from asr_datamodule import LibriSpeechAsrDataModule
from lhotse import CutSet, load_manifest_lazy


class BnAsrDataModule(LibriSpeechAsrDataModule):
    def _cuts(self, split: str) -> CutSet:
        path = self.args.manifest_dir / f"bn_cuts_{split}.jsonl.gz"
        logging.info(f"About to get Bangla {split} cuts from {path}")
        cuts = load_manifest_lazy(path)
        # Quick decodes: BN_DECODE_STRIDE=k keeps every k-th dev/test cut (spread over sources).
        stride = int(os.environ.get("BN_DECODE_STRIDE", "0"))
        if stride > 1 and split != "train":
            cuts = CutSet.from_cuts(c for i, c in enumerate(cuts) if i % stride == 0)
        return cuts

    def bn_train_cuts(self) -> CutSet:
        return self._cuts("train")

    def bn_dev_cuts(self) -> CutSet:
        return self._cuts("dev")

    def bn_test_cuts(self) -> CutSet:
        return self._cuts("test")
