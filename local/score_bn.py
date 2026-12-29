#!/usr/bin/env python3
"""Score icefall recogs files: WER, punctuation-stripped WER, punctuation-stripped CER.

usage: score_bn.py EXP_DIR TAG [--wandb-name NAME]   (TAG like epoch-1-avg-1)
Appends a row per split to epoch_wer.tsv and optionally logs to wandb.
"""
import argparse
import ast
import glob
import re
from pathlib import Path

P = re.compile(r"[।,?!.\"'“”‘’:;()\-–—]")


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def score(f):
    refs, hyps = {}, {}
    for l in open(f):
        k, rest = l.rstrip("\n").split(":\t", 1)
        t, v = rest.split("=", 1)
        (refs if t == "ref" else hyps)[k] = ast.literal_eval(v)
    W = E = Wp = Ep = C = CE = 0
    for k, r in refs.items():
        h = hyps[k]
        W += len(r); E += ed(r, h)
        rp = [w for w in (P.sub("", w) for w in r) if w]
        hp = [w for w in (P.sub("", w) for w in h) if w]
        Wp += len(rp); Ep += ed(rp, hp)
        rc, hc = "".join(rp), "".join(hp)
        C += len(rc); CE += ed(list(rc), list(hc))
    return dict(n=len(refs), wer=100 * E / W, wer_nopunct=100 * Ep / Wp, cer_nopunct=100 * CE / C)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir"); ap.add_argument("tag"); ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--splits", default="bn_dev,bn_test")
    ap.add_argument("--output", type=Path, default=Path("epoch_wer.tsv"))
    a = ap.parse_args()
    res = {}
    lines = []
    for split in a.splits.split(","):
        # tag like "epoch-1" / "iter-6000"; icefall joins "avg-1" with "_" or "-" depending on version
        cands = [g for sep in ("_", "-") for g in glob.glob(f"{a.exp_dir}/greedy_search/recogs-{split}-{a.tag}{sep}avg-1_*.txt")]
        assert len(cands) == 1, (split, a.tag, cands)
        f = cands[0]
        res[split] = score(f)
        r = res[split]
        line = f"{a.tag}\t{split}\tn={r['n']}\tWER={r['wer']:.2f}\tWER_nopunct={r['wer_nopunct']:.2f}\tCER_nopunct={r['cer_nopunct']:.2f}"
        lines.append(line)
    summary = "\n".join(lines) + "\n"
    with a.output.open("a", encoding="utf-8") as output:
        output.write(summary)
    print(summary, end="", flush=True)
    if a.wandb_name:
        import wandb
        run = wandb.init(project="zipformer-training-pipeline", group="bn-finetune-librispeech-enc-bf16-bs400",
                         name=a.wandb_name, job_type="eval", config={"tag": a.tag, "epoch": a.epoch})
        for split, r in res.items():
            for k in ("wer", "wer_nopunct", "cer_nopunct"):
                run.summary[f"{split}/{k}"] = r[k]
        run.log({f"{s}/{k}": r[k] for s, r in res.items() for k in ("wer", "wer_nopunct", "cer_nopunct")} | {"epoch": a.epoch})
        run.finish()
