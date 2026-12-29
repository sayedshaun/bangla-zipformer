#!/usr/bin/env python3
"""Decode bn_dev with averaged models for several window sizes; log to avg_sweep.tsv + wandb.

usage: avg_sweep.py END_EPOCH K1,K2,... [use_averaged_model: 1|0]
"""
import glob
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from score_bn import score

end, ks = int(sys.argv[1]), [int(k) for k in sys.argv[2].split(",")]
uam = sys.argv[3] if len(sys.argv) > 3 else "1"
env = dict(os.environ, BN_DECODE_SETS="bn_dev")
env.pop("BN_DECODE_STRIDE", None)
rows = []
for k in ks:
    t0 = time.time()
    log = f"decode_avg_e{end}_k{k}_uam{uam}.log"
    with open(log, "w") as lf:
        subprocess.run(
            [sys.executable, "zipformer/decode.py", "--epoch", str(end), "--avg", str(k),
             "--use-averaged-model", uam, "--exp-dir", "zipformer/exp_ft",
             "--bpe-model", "data/lang_bpe_500/bpe.model", "--decoding-method", "greedy_search",
             "--on-the-fly-feats", "1", "--max-duration", "100", "--num-workers", "2"],
            env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)
    files = [f for f in glob.glob("zipformer/exp_ft/greedy_search/recogs-bn_dev-*.txt") if os.path.getmtime(f) >= t0]
    if len(files) != 1:
        print(f"K={k}: expected 1 new recogs file, got {files} (see {log})", flush=True)
        continue
    r = score(files[0])
    line = f"end={end}\tK={k}\tuam={uam}\tWER={r['wer']:.2f}\tWER_nopunct={r['wer_nopunct']:.2f}\tCER_nopunct={r['cer_nopunct']:.2f}\t{os.path.basename(files[0])}"
    print(line, flush=True)
    open("avg_sweep.tsv", "a").write(line + "\n")
    rows.append((k, r))
if rows:
    import wandb
    run = wandb.init(project="zipformer-training-pipeline", group="bn-finetune-librispeech-enc-bf16-bs400",
                     name=f"avg-sweep-end{end}-uam{uam}", job_type="eval")
    for k, r in rows:
        run.log({"avg_window": k, "dev/wer": r["wer"], "dev/wer_nopunct": r["wer_nopunct"], "dev/cer_nopunct": r["cer_nopunct"]})
    run.finish()
print("SWEEP_DONE", flush=True)
