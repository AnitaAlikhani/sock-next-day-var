"""Round 1: read the result tables. Nothing is trained.

  python round1_read.py ROUND1_FOLDER BASE_FOLDER(results of the 18 generators, for the data) OUT_FOLDER
"""
import glob, os, sys

R1, BASE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

import numpy as np
import pandas as pd
import torch

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
ORDER = ["paper (5 December)", "plain", "corr", "score3", "corr_score3"]
RV = os.path.join(R1, "results_versions")
os.makedirs(OUT, exist_ok=True)
LO, HI = 3.5, 6.5


def order(df, col="version"):
    df = df.copy(); df[col] = pd.Categorical(df[col], ORDER, ordered=True); return df


bd = order(pd.read_csv(os.path.join(RV, "all_by_day.csv")))
tm = order(pd.read_csv(os.path.join(RV, "all_tomorrow.csv")))
bp = order(pd.read_csv(os.path.join(RV, "all_by_period.csv")))
fs = order(pd.read_csv(os.path.join(RV, "all_fitting_start.csv")))
mem = order(pd.read_csv(os.path.join(RV, "all_memory.csv")))
fx = order(pd.read_csv(os.path.join(RV, "all_fixed_share.csv")))
lt = order(pd.read_csv(os.path.join(RV, "all_loss_test_summary.csv")))
st = pd.read_csv(os.path.join(RV, "steps_check.csv"))
S = order(pd.read_csv(os.path.join(RV, "round_summary.csv")))

print("=" * 20, "B. day 1 on training years, recomputed here from the saved lines (1,000 futures) | table from the GPU run (path futures)")
rows = []
for d in sorted(glob.glob(os.path.join(RV, "*_*", "sock_lines.npz"))):
    name = os.path.basename(os.path.dirname(d)); s, v = name.split("_", 1)
    z = np.load(d, allow_pickle=False)
    te = z["is_test"]; y = z["y"]; L = z["lines"]; mk = [str(m) for m in z["markets"]]; taus = [float(t) for t in z["taus"]]
    assert abs(taus[0] - 0.05) < 1e-9 and int(z["read_from_day"][0]) in (0, 1), (taus, z["read_from_day"])
    for mi, m in enumerate(mk):
        for per, sel in (("training", ~te), ("test", te)):
            ok = sel & np.isfinite(y[:, mi]) & np.isfinite(L[0, 0, :, 0, mi])
            rows.append(dict(data_set=s, version=v, market=m, period=per, n=int(ok.sum()),
                             lower=100 * float(np.mean(y[ok, mi] < L[0, 0, ok, 0, mi])), upper=100 * float(np.mean(y[ok, mi] > L[0, 0, ok, 1, mi])),
                             lower_silent10=100 * float(np.mean(y[ok, mi] < L[0, 1, ok, 0, mi]))))
B = order(pd.DataFrame(rows))
chk = B[B.period == "training"].merge(S[["data_set", "version", "market", "day1_breaks_training"]], on=["data_set", "version", "market"])
print(f"   {len(chk)} numbers; largest difference between the two sets of futures: {np.abs(chk.lower - chk.day1_breaks_training).max():.2f} points")
p = B.pivot_table(index=["data_set", "market"], columns=["period", "version"], values="lower", observed=True).round(1)
print(p.to_string())
print("\n   markets inside the band 3.5 to 6.5% on training years (of 7), by version, from the saved lines:")
print(B[B.period == "training"].assign(inside=lambda d: (d.lower >= LO) & (d.lower <= HI)).groupby("version", observed=True).inside.sum().to_string())

print("\n" + "=" * 20, "C. breaks of the 5% line by day of the path, average over the markets of a data set (5 is right)")
c = bd[np.isclose(bd.tau, 0.05)].groupby(["data_set", "period", "version", "day"], observed=True).breaks_pct.mean().unstack("day").round(1)
print(c.to_string())
print("\n   the 95% line (upper), day 1 only, average over markets:")
print(bd[np.isclose(bd.tau, 0.95) & (bd.day == 1)].groupby(["data_set", "version", "period"], observed=True).breaks_pct.mean().unstack("period").round(1).to_string())
print("\n   width of the futures and movement of their middle on day 1 and day 20 (in % return), training years, average over markets:")
w = bd[np.isclose(bd.tau, 0.05) & (bd.period == "training") & bd.day.isin([1, 2, 3, 5, 20])].groupby(["data_set", "version", "day"], observed=True)[["width_pct", "middle_moves_pct"]].mean().round(2)
print(w.unstack("day").to_string())

print("\n" + "=" * 20, "D. tomorrow's 5% line: breaks and 'better than replayed history' by period (average over the markets of a data set)")
d = bp[np.isclose(bp.tau, 0.05) & bp.method.isin(["SOCK", "SOCK, 10 silent days"])]
print(d.groupby(["data_set", "method", "version", "period"], observed=True)[["breaks_pct", "better_than_history_pct"]].mean().round(1).unstack("period").to_string())
print("\n   reference methods on the same periods (average over markets):")
r = bp[np.isclose(bp.tau, 0.05) & (bp.kind == "reference") & (bp.version == "plain")]
print(r.groupby(["data_set", "method", "period"], observed=True)[["breaks_pct", "better_than_history_pct"]].mean().round(1).unstack("period").to_string())

print("\n" + "=" * 20, "D2. fitting start (the library) for every version, 5% line")
print("   columns of the table:", list(fs.columns)); print("   starts:", fs.start.unique().tolist(), "| periods:", fs.period.unique().tolist())
f = fs[np.isclose(fs.tau, 0.05)]
print(f.groupby(["data_set", "start", "version", "period"], observed=True)[["breaks_pct", "better_than_history_pct"]].mean().round(1).unstack("period").to_string())
ft = f[f.period == "test"].assign(clearly_better=lambda x: x.better_lo > 0, clearly_worse=lambda x: x.better_hi < 0)
print("\n   test years: markets (of 7) where the line is clearly better / clearly worse than replayed history:")
print(ft.groupby(["start", "version"], observed=True)[["clearly_better", "clearly_worse"]].sum().to_string())
t = tm[np.isclose(tm.tau, 0.05) & (tm.period == "test") & tm.method.isin(["SOCK", "SOCK, 10 silent days"])].assign(clearly_better=lambda x: x.better_lo > 0, clearly_worse=lambda x: x.better_hi < 0)
print("\n   the same count for the line as trained and with 10 silent days:")
print(t.groupby(["method", "version"], observed=True)[["clearly_better", "clearly_worse"]].sum().to_string())

print("\n" + "=" * 20, "E. during training: day 1 on training days by step (average over the markets of a run)")
show = [5000, 10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000]
e = st[st.day == 1].groupby(["run", "step"])[["breaks_lower_pct", "breaks_upper_pct", "width_over_real", "middle_moves_over_real"]].mean().reset_index()
print("   steps in the table:", sorted(e.step.unique())[:3], "...", sorted(e.step.unique())[-3:], "| copies per run:", e.groupby("run").step.nunique().unique().tolist())
for col, lab in (("breaks_lower_pct", "breaks of the 5% line, % (5 is right)"), ("width_over_real", "width of the futures / size of real moves"), ("middle_moves_over_real", "movement of the middle / size of real moves")):
    print(f"\n   {lab}:")
    print(e[e.step.isin(show)].pivot(index="run", columns="step", values=col).round(2 if "over" in col else 1).to_string())
e5 = st[st.day == 5].groupby(["run", "step"]).breaks_lower_pct.mean().reset_index()
print("\n   day 5, breaks of the 5% line, %:")
print(e5[e5.step.isin(show)].pivot(index="run", columns="step", values="breaks_lower_pct").round(1).to_string())
e2 = st[st.day == 2].groupby(["run", "step"]).breaks_lower_pct.mean().reset_index()
print("\n   day 2, breaks of the 5% line, %:")
print(e2[e2.step.isin(show)].pivot(index="run", columns="step", values="breaks_lower_pct").round(1).to_string())

print("\n" + "=" * 20, "F. training-loss test (check 8)")
print(lt.sort_values(["data_set", "version"]).to_string(index=False))

print("\n" + "=" * 20, "G. first memory and share fixed by the 5 known days")
print(mem[(mem.silent_days == 0) & (mem.day == 0)].sort_values(["data_set", "version"])[["data_set", "version", "fixed_by_5_days", "distance_to_day40"]].round(2).to_string(index=False))
print(fx[fx.silent_days == 0].groupby(["data_set", "version"], observed=True)[["fixed_share_1day", "fixed_share_64days"]].mean().round(2).to_string())

print("\n" + "=" * 20, "H. the extra score of the first 3 days: where would an honest forecaster stand?")
for s in ("idx", "fi"):
    ck = torch.load(os.path.join(R1, "runs_versions", f"{s}_score3_seed0", "generator_final.pt"), map_location="cpu", weights_only=True)
    mean, scale = np.asarray(ck["mean"], float), np.asarray(ck["scale"], float)
    z = np.load(os.path.join(RV, f"{s}_plain", "sock_lines.npz"), allow_pickle=False); mk = [str(m) for m in z["markets"]]
    ret = pd.read_csv(os.path.join(BASE, "data", f"{s}_returns.csv")); ret = ret.set_index(ret.columns[0])
    Rr = ret[mk].values; ntr = int((ret.index <= "2016-12-31").sum())
    Z = (Rr[:ntr] - mean) / scale
    blocks = np.stack([Z[i:i + 3].ravel() for i in range(5, ntr - 3)])              # the 3 days after every 5 known days
    rng = np.random.default_rng(0); a = rng.integers(0, len(blocks), 200000); b = rng.integers(0, len(blocks), 200000)
    far = np.abs(a - b) > 10
    es_uncond = 0.5 * np.linalg.norm(blocks[a[far]] - blocks[b[far]], axis=1).mean()
    L = pd.read_csv(os.path.join(R1, "runs_versions", f"{s}_score3_seed0", "loss_log.csv"), header=None, names=["step", "loss", "junction", "seconds"])
    q = L.set_index("step").junction
    print(f"   {s}: a forecaster who knows only the overall spread of 3-day blocks would score {es_uncond:.2f} (lower is better; 0 = knows the outcome).")
    print(f"        the generator during training: step 0: {q.iloc[0]:.2f}, 5,000: {q.loc[5000]:.2f}, 10,000: {q.loc[10000]:.2f}, 20,000: {q.loc[20000]:.2f}, 50,000: {q.loc[50000]:.2f}, end: {q.iloc[-20:].mean():.2f}")
    below = q[q < 0.9 * es_uncond]
    print(f"        first logged step at which it is more than 10% below that level: {int(below.index[0]) if len(below) else 'never'}")
B.to_csv(os.path.join(OUT, "round1_day1_from_saved_lines.csv"), index=False)
