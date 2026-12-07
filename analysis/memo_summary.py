"""The by-heart test over all generators: tables, agreement of the three seeds, and a placebo check.

Reads the tables written by memo_totals.py / memo_totals_v2.py (one row per generator, market, horizon and period) and,
where they exist, the per-day numbers saved by memo_totals_v2.py.

The link: correlation between the MIDDLE of the generated total return over h days and the total that really followed,
over all starting days of a period. "By heart" = the link is clearly stronger in the training years than in the test years.

Placebo check (needs the per-day numbers): the middle written after day t is paired with the real total that followed a
DIFFERENT day of the same period (all days moved round by k places, k far larger than the horizon). This keeps the slow
movement of both series but cuts the tie between a start and what followed it. Repeated for many k, it shows which link
appears by chance alone. p = share of placebo links that are at least as large as the real one.

  python memo_summary.py OUT_FOLDER CSV1 CSV2 CSV3 ...
"""
import os, sys

import numpy as np
import pandas as pd

OUT = sys.argv[1]
CSVS = sys.argv[2:]
HS = [1, 5, 20, 64]
N_PLACEBO = 400


def corr_cols(a, b):
    """Correlation of every column of a with the same column of b."""
    a = a - a.mean(0); b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def placebo(mid, real, rng, n=N_PLACEBO):
    """Links after moving the real totals round by k places. Returns [n, markets]."""
    T = len(mid); lo = max(130, T // 10)                      # at least half a year away from the true start
    ks = rng.integers(lo, T - lo, size=n)
    return np.stack([corr_cols(mid, np.roll(real, k, axis=0)) for k in ks])


df = pd.concat([pd.read_csv(f) for f in CSVS], ignore_index=True)
df["seed"] = df.run.str.extract(r"seed(\d+)").astype(int)
df = df.drop_duplicates(["run", "market", "days", "period"])
os.makedirs(OUT, exist_ok=True)
df.to_csv(os.path.join(OUT, "by_heart_all_generators.csv"), index=False)
print(f"generators: {df.run.nunique()}, markets: {df[['set', 'market']].drop_duplicates().shape[0]}, seeds: {sorted(df.seed.unique())}")

w = df.pivot_table(index=["set", "market", "seed", "days"], columns="period", values="middle_follows_real").reset_index()
w["gap"] = w.training - w.test
print("\n1. Average link over the 22 markets, by horizon and seed (training | test | gap):")
t = w.groupby(["days", "seed"])[["training", "test", "gap"]].mean().round(2)
print(t.to_string())
print("\n   all seeds together:")
print(w.groupby("days")[["training", "test", "gap"]].mean().round(2).to_string())

print("\n2. Agreement of the three seeds, per market: in how many of the 22 markets is the link stronger in the training years")
print("   for ALL three seeds / for at least one seed / the gap larger than 0.05 for all three seeds:")
rows = []
for h, g in w.groupby("days"):
    a = g.groupby(["set", "market"]).gap
    rows.append(dict(days=h, all_three=int((a.min() > 0).sum()), at_least_one=int((a.max() > 0).sum()), gap_over_005_all_three=int((a.min() > 0.05).sum()),
                     markets=int(a.ngroups), smallest_gap=round(float(g.gap.min()), 2), largest_gap=round(float(g.gap.max()), 2)))
agree = pd.DataFrame(rows); print(agree.to_string(index=False))
agree.to_csv(os.path.join(OUT, "by_heart_agreement.csv"), index=False)

print("\n3. By data set (average over its markets and the three seeds), training | test:")
print(w.groupby(["set", "days"])[["training", "test"]].mean().round(2).unstack("days").to_string())

# ---------------------------------------------------------------- placebo check, where the per-day numbers were kept
rng = np.random.default_rng(20261206)
prow = []
for f in CSVS:
    adir = f[:-4] + "_arrays"
    if not os.path.isdir(adir):
        continue
    for run in sorted(pd.read_csv(f).run.unique()):
        p = os.path.join(adir, run + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        o, te, ntr, nd = z["origins"], z["is_test"], int(z["ntr"]), int(z["n_days"])
        mk = [str(m) for m in z["markets"]]
        for h in HS:
            mid, real = z[f"mid_h{h}"].astype(float), z[f"real_h{h}"].astype(float)
            res = {}
            for per, sel, end in (("training", ~te, ntr), ("test", te, nd)):
                ok = sel & (o + h <= end)
                r = corr_cols(mid[ok], real[ok]); pl = placebo(mid[ok], real[ok], rng)
                res[per] = (r, pl)
            gap = res["training"][0] - res["test"][0]; gpl = res["training"][1] - res["test"][1]
            for mi, m in enumerate(mk):
                prow.append(dict(run=run, set=run.split("_seed")[0], seed=int(run.split("_seed")[1]), market=m, days=h,
                                 link_training=res["training"][0][mi], link_test=res["test"][0][mi], gap=gap[mi],
                                 placebo_sd_training=res["training"][1][:, mi].std(), placebo_sd_test=res["test"][1][:, mi].std(),
                                 p_training=float((res["training"][1][:, mi] >= res["training"][0][mi]).mean()),
                                 p_test=float((res["test"][1][:, mi] >= res["test"][0][mi]).mean()),
                                 p_gap=float((gpl[:, mi] >= gap[mi]).mean())))
if prow:
    P = pd.DataFrame(prow); P.to_csv(os.path.join(OUT, "by_heart_placebo.csv"), index=False)
    chk = P.merge(w, on=["set", "market", "seed", "days"], how="left")
    print(f"\n4. Placebo check for {P.run.nunique()} generators ({N_PLACEBO} placebo pairings each). "
          f"Largest difference to the links of the tables above: {np.nanmax(np.abs(chk.link_training - chk.training)):.6f}")
    print("   how large a link is by chance alone (standard deviation of the placebo links, average over markets and generators):")
    print(P.groupby("days")[["placebo_sd_training", "placebo_sd_test"]].mean().round(3).to_string())
    print("\n   share of the generator-market pairs whose real link is beyond chance (p < 0.05):")
    s = P.groupby("days").agg(pairs=("run", "size"), training=("p_training", lambda x: (x < 0.05).mean()), test=("p_test", lambda x: (x < 0.05).mean()),
                              gap=("p_gap", lambda x: (x < 0.05).mean()))
    print(s.round(2).to_string())
    nseed = P.groupby(["set", "market"]).seed.nunique().max()
    print(f"\n   markets (of 22) where this holds for ALL {nseed} seeds that were checked:")
    rows = []
    for h, g in P.groupby("days"):
        a = g.groupby(["set", "market"])
        rows.append(dict(days=h, training=int((a.p_training.max() < 0.05).sum()), test=int((a.p_test.max() < 0.05).sum()), gap=int((a.p_gap.max() < 0.05).sum())))
    pa = pd.DataFrame(rows); print(pa.to_string(index=False))
    pa.to_csv(os.path.join(OUT, "by_heart_placebo_agreement.csv"), index=False)
    print("\n   by data set: markets where the GAP is beyond chance for all seeds checked (1 | 5 | 20 | 64 days):")
    for s_, g in P.groupby("set"):
        out = [int((g[g.days == h].groupby("market").p_gap.max() < 0.05).sum()) for h in HS]
        print(f"   {s_:>4}: {out}  of {g.market.nunique()}")
