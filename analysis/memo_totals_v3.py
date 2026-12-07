"""Has the generator learned the training years by heart? (the "by-heart test")

The test itself is the one of memo_totals.py, unchanged: for every real day, the generator is shown the 5 days before it
and writes M futures of 64 days. For horizons of 1, 5, 20 and 64 days we take the MIDDLE (mean) of the generated total
return and compare it with the total that really followed. If the middle follows the real total on TRAINING days (which
the generator has seen) but not on TEST days, the generator has stored what followed each 5 known days in the training
years, instead of the range of what could happen.

Added in this version: the middle and the real total of every day are also saved (one .npz per generator), so that
further statistics (the placebo check of memo_summary.py) need no new futures.

  python memo_totals_v3.py RESULTS_FOLDER RUNS_FOLDER PROJECT_SRC SOCK_REPO OUT_CSV M run1 run2 ...

v3: the generators are taken from RUNS_FOLDER (runs of changed versions, named <set>_<version>_seed<k>); data, markets
and days come from RESULTS_FOLDER as before. Nothing else differs from v2.
"""
import os, sys, time

NEW, RUNDIR, SRC, REPO, OUTCSV, M = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
RUNS = sys.argv[7:]
sys.path.insert(0, SRC)

import numpy as np
import pandas as pd
import torch

import jt_common as jc

torch.set_num_threads(2)
NC = jc.N_COND
HS = [1, 5, 20, 64]
ARRAYS = OUTCSV[:-4] + "_arrays"
os.makedirs(ARRAYS, exist_ok=True)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


rows = []
for run in RUNS:
    t0 = time.time()
    s = run.split("_")[0]
    z = np.load(os.path.join(NEW, "results", s, "sock_lines.npz"), allow_pickle=False)
    mk = [str(m) for m in z["markets"]]
    ret = pd.read_csv(os.path.join(NEW, "data", f"{s}_returns.csv")); ret = ret.set_index(ret.columns[0])
    R = ret[mk].values; ntr = int((ret.index <= "2016-12-31").sum())
    g, mean, scale, cfg = jc.load_gen(REPO, os.path.join(RUNDIR, run, "generator_final.pt"), device="cpu")
    g.settle = 0
    Z = torch.tensor((R - mean) / scale, dtype=torch.float32)
    origins = z["origins"]; te = z["is_test"]
    sc, mu = torch.tensor(scale, dtype=torch.float32), torch.tensor(mean, dtype=torch.float32)
    torch.manual_seed(20261206)
    cm = {h: [] for h in HS}; cv = {h: [] for h in HS}
    with torch.no_grad():
        for i in range(0, len(origins), 200):
            oo = origins[i:i + 200]
            ctx = torch.stack([Z[o - NC:o] for o in oo])
            x = g(ctx.repeat_interleave(M, dim=0), n_steps=64)[:, NC:]
            x = x.reshape(len(oo), M, 64, len(mk)) * sc + mu
            cs = x.cumsum(dim=2)
            for h in HS:
                tot = cs[:, :, h - 1]                       # [origin, future, market]
                cm[h].append(tot.mean(1).numpy()); cv[h].append(tot.var(1).numpy())
    keep = dict(origins=origins, is_test=te, markets=np.array(mk), ntr=np.array(ntr), n_days=np.array(len(R)))
    for h in HS:
        mid = np.concatenate(cm[h]); wv = np.concatenate(cv[h])
        csum = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(R, axis=0)])
        full = np.full(mid.shape, np.nan)                   # the real total after every day (NaN where the data end)
        inside = origins + h <= len(R)
        full[inside] = csum[origins[inside] + h] - csum[origins[inside]]
        keep[f"mid_h{h}"] = mid.astype(np.float32); keep[f"real_h{h}"] = full.astype(np.float32)
        for per, sel, end in (("training", ~te, ntr), ("test", te, len(R))):
            ok = sel & (origins + h <= end)
            real = csum[origins[ok] + h] - csum[origins[ok]]
            for mi, m in enumerate(mk):
                a, b = mid[ok, mi], real[:, mi]
                rows.append(dict(run=run, set=s, market=m, days=h, period=per, n=int(ok.sum()), middle_follows_real=corr(a, b),
                                 share_fixed_by_5_days=float(a.var() / (a.var() + wv[ok, mi].mean())),
                                 sd_middle_over_sd_real=float(a.std() / b.std())))
    np.savez_compressed(os.path.join(ARRAYS, run + ".npz"), **keep)
    print(f"{run}: {len(origins)} days x {M} futures x 64 days in {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(OUTCSV, index=False)

df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
q = df.groupby(["days", "period"]).middle_follows_real.agg(["mean", "min", "max"]).round(2)
print("\nall markets of these generators together:"); print(q.to_string())
