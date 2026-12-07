"""Round 1: check the runs and read the tables. Nothing is trained.

  python round1_check.py ROUND1_FOLDER PROJECT_SRC
"""
import glob, json, os, sys

R1, SRC = sys.argv[1], sys.argv[2]

import numpy as np
import pandas as pd
import torch

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
ORDER = ["paper (5 December)", "plain", "corr", "score3", "corr_score3"]

print("=" * 30, "A. the 8 runs")
rows = []
for d in sorted(glob.glob(os.path.join(R1, "runs_versions", "*_seed[0-9]*"))):
    name = os.path.basename(d)
    ck = torch.load(os.path.join(d, "generator_final.pt"), map_location="cpu", weights_only=True)
    cfg = dict(ck.get("configuration", {}))
    L = pd.read_csv(os.path.join(d, "loss_log.csv"), header=None, names=["step", "loss", "junction", "seconds"])
    log = open(os.path.join(d, "train_log.txt")).read()
    last = L.tail(50)
    rows.append(dict(run=name, variant=ck.get("variant"), steps=cfg.get("steps"), bias_corr=cfg.get("bias_correction"), jw=cfg.get("junction_weight"), jd=cfg.get("junction_days"),
                     augs="+".join(cfg.get("augmentations", [])) if isinstance(cfg.get("augmentations"), (list, tuple)) else cfg.get("augmentations"),
                     last_step=int(L.step.iloc[-1]), rows=len(L), step_goes_back=int((L.step.diff() < 0).sum()), minutes=round(L.seconds.iloc[-1] / 60, 1),
                     loss_last50=round(float(last.loss.mean()), 5), loss_min50=round(float(last.loss.min()), 5), junction_last50=round(float(last.junction.mean()), 4),
                     junction_first=round(float(L.junction.iloc[:5].mean()), 3), nan_in_log=int(L[["loss", "junction"]].isna().sum().sum()),
                     resumed=log.count("continu") + log.count("resum"), keys=len(ck["state_dict"])))
A = pd.DataFrame(rows); print(A.to_string(index=False))
print("\nconfiguration keys of one generator:", sorted(cfg.keys()))

print("\n" + "=" * 30, "B. day 1 from the saved lines, recomputed here (training years), against the table from the GPU run")
sys.path.insert(0, SRC)
S = pd.read_csv(os.path.join(R1, "results_versions", "round_summary.csv"))
z = np.load(os.path.join(R1, "results_versions", "idx_plain", "sock_lines.npz"), allow_pickle=False)
print("keys of sock_lines.npz:", {k: z[k].shape for k in z.files})
