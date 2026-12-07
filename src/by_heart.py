"""The by-heart test: has a generator learned the training years by heart?

  python src/by_heart.py --runs-dir runs --out results/by_heart.csv idx_seed0 idx_seed1 ...
  python src/by_heart.py --runs-dir runs_versions --out results_versions/by_heart.csv idx_score3_narrow_seed0 ...

WHAT IT DOES
  For every real day, the generator is shown the 5 days before it and writes M futures of 64 days (M = 48). For horizons
  of 1, 5, 20 and 64 days the MIDDLE (mean) of the generated total return is compared with the total that really followed:
  the correlation of the two over all days of a period, once for the training years and once for the test years.

HOW IT IS READ
  Returns can hardly be foreseen, so the middle should hardly follow the real outcome, and equally little in both periods.
  If it follows the real outcome in the training years but not in the test years, the generator has stored what followed
  each 5 known days of the training years. The pass mark of round 2 and of the final round (SCORING.md) uses the
  correlation at 1 day in the training years: at most 0.20.

OUTPUT
  One row per generator, market, horizon and period: middle_follows_real (the correlation), share_fixed_by_5_days (share
  of the spread of the generated total that is fixed by the 5 known days) and sd_middle_over_sd_real.
  With --training-only the test years are left out (they contain the judging years 2019 to 2024).
  With --keep-days the middle and the real total of every day are also saved (one .npz per generator, next to the
  table), for the placebo check of by_heart_summary.py.

The data set of a run is the part of its name before the first "_". Markets and days are taken from the saved lines of
that data set (results/<set>/sock_lines.npz, written by score.py), so the days are the same as in every other check.
Random numbers are fixed (seed 20261206), so the test gives the same numbers again.
"""
import argparse, os, sys, time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import jt_common as jc

HS = [1, 5, 20, 64]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def run(names, runs_dir, out_csv, base_results=None, data_dir=None, repo=None, futures=48, keep_days=False, threads=2, train_end="2016-12-31", training_only=False):
    base_results = base_results or os.path.join(ROOT, "results"); data_dir = data_dir or os.path.join(ROOT, "data")
    repo = repo or os.path.join(ROOT, "third_party", "sock")
    torch.set_num_threads(threads)
    NC, M = jc.N_COND, futures
    arrays = out_csv[:-4] + "_arrays"
    if keep_days:
        os.makedirs(arrays, exist_ok=True)
    rows = []
    for name in names:
        t0 = time.time(); s = name.split("_")[0]
        z = np.load(os.path.join(base_results, s, "sock_lines.npz"), allow_pickle=False)
        mk = [str(m) for m in z["markets"]]
        ret = pd.read_csv(os.path.join(data_dir, f"{s}_returns.csv")); ret = ret.set_index(ret.columns[0])
        R = ret[mk].values; ntr = int((ret.index <= train_end).sum())
        g, mean, scale, cfg = jc.load_gen(repo, os.path.join(runs_dir, name, "generator_final.pt"), device="cpu")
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
                    tot = cs[:, :, h - 1]                       # [day, future, market]
                    cm[h].append(tot.mean(1).numpy()); cv[h].append(tot.var(1).numpy())
        keep = dict(origins=origins, is_test=te, markets=np.array(mk), ntr=np.array(ntr), n_days=np.array(len(R)))
        csum = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(R, axis=0)])
        for h in HS:
            mid = np.concatenate(cm[h]); wv = np.concatenate(cv[h])
            full = np.full(mid.shape, np.nan)                   # the real total after every day (NaN where the data end)
            inside = origins + h <= len(R)
            full[inside] = csum[origins[inside] + h] - csum[origins[inside]]
            keep[f"mid_h{h}"] = mid.astype(np.float32); keep[f"real_h{h}"] = full.astype(np.float32)
            for per, sel, end in ((("training", ~te, ntr),) if training_only else (("training", ~te, ntr), ("test", te, len(R)))):
                ok = sel & (origins + h <= end)
                real = csum[origins[ok] + h] - csum[origins[ok]]
                for mi, m in enumerate(mk):
                    a, b = mid[ok, mi], real[:, mi]
                    rows.append(dict(run=name, set=s, market=m, days=h, period=per, n=int(ok.sum()), middle_follows_real=corr(a, b),
                                     share_fixed_by_5_days=float(a.var() / (a.var() + wv[ok, mi].mean())),
                                     sd_middle_over_sd_real=float(a.std() / b.std())))
        if keep_days:
            np.savez_compressed(os.path.join(arrays, name + ".npz"), **keep)
        print(f"{name}: {len(origins)} days x {M} futures x 64 days in {time.time() - t0:.0f} s", flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="names of the runs (folders inside --runs-dir)")
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "runs")); ap.add_argument("--out", required=True)
    ap.add_argument("--base-results", default=None, help="folder with <set>/sock_lines.npz (default: results/)")
    ap.add_argument("--data-dir", default=None); ap.add_argument("--repo", default=None)
    ap.add_argument("--futures", type=int, default=48); ap.add_argument("--keep-days", action="store_true"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--training-only", action="store_true", help="compute and show the training years only (the test years contain the judging years)")
    a = ap.parse_args()
    df = run(a.names, a.runs_dir, a.out, a.base_results, a.data_dir, a.repo, a.futures, a.keep_days, a.threads, training_only=a.training_only)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print("\ncorrelation of the middle with the real total, all markets of these generators together:")
        print(df.groupby(["days", "period"]).middle_follows_real.agg(["mean", "min", "max"]).round(2).to_string())
