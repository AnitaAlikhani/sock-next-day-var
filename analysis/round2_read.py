"""Round 2: read the result tables. Nothing is trained.

Only training years and the choosing years 2017-2018 are shown for the versions of round 2: the judging years
(and the test years as a whole, which contain them) are left unread until the final version is fixed.

  python round2_read.py ROUND2_FOLDER BASE_FOLDER(results of the 18 generators, for the data) OUT_FOLDER
"""
import glob, os, sys

R1, BASE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

import numpy as np
import pandas as pd
import torch

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
ORDER = ["paper (5 December)", "plain", "score3", "pull", "score3_pull", "score3_narrow", "score3_blur"]
NEW = ["pull", "score3_pull", "score3_narrow", "score3_blur"]
SEEN = ["training", "choosing 2017-2018"]
RV = os.path.join(R1, "results_versions")
os.makedirs(OUT, exist_ok=True)
LO, HI = 3.5, 6.5


def order(df, col="version"):
    df = df[df[col].isin(ORDER)].copy(); df[col] = pd.Categorical(df[col], ORDER, ordered=True)
    if "period" in df.columns:                      # nothing of the judging years, and nothing of the test years as a whole
        df = df[df.period.isin(SEEN)]
    return df


bd = order(pd.read_csv(os.path.join(RV, "all_by_day.csv")))
tm = order(pd.read_csv(os.path.join(RV, "all_tomorrow.csv")))
bp = order(pd.read_csv(os.path.join(RV, "all_by_period.csv")))
fs = order(pd.read_csv(os.path.join(RV, "all_fitting_start.csv")))
mem = order(pd.read_csv(os.path.join(RV, "all_memory.csv")))
fx = order(pd.read_csv(os.path.join(RV, "all_fixed_share.csv")))
lt = order(pd.read_csv(os.path.join(RV, "all_loss_test_summary.csv")))
st = pd.read_csv(os.path.join(RV, "steps_check_round2.csv"))
S = order(pd.read_csv(os.path.join(RV, "round_summary.csv")))

print("=" * 20, "B. day 1 on training years, recomputed here from the saved lines (1,000 futures) | table from the GPU run (path futures)")
rows = []
for d in sorted(glob.glob(os.path.join(RV, "*_*", "sock_lines.npz"))):
    name = os.path.basename(os.path.dirname(d)); s, v = name.split("_", 1)
    z = np.load(d, allow_pickle=False)
    te = z["is_test"]; y = z["y"]; L = z["lines"]; mk = [str(m) for m in z["markets"]]; taus = [float(t) for t in z["taus"]]
    assert abs(taus[0] - 0.05) < 1e-9 and int(z["read_from_day"][0]) in (0, 1), (taus, z["read_from_day"])
    for mi, m in enumerate(mk):
        if v not in ORDER:
            continue
        for per, sel in (("training", ~te),):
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
r = bp[np.isclose(bp.tau, 0.05) & (bp.kind == "reference") & (bp.version == "score3_narrow")]
print(r.groupby(["data_set", "method", "period"], observed=True)[["breaks_pct", "better_than_history_pct"]].mean().round(1).unstack("period").to_string())

print("\n" + "=" * 20, "D2. fitting start (the library) for every version, 5% line")
print("   columns of the table:", list(fs.columns)); print("   starts:", fs.start.unique().tolist(), "| periods:", fs.period.unique().tolist())
f = fs[np.isclose(fs.tau, 0.05)]
print(f.groupby(["data_set", "start", "version", "period"], observed=True)[["breaks_pct", "better_than_history_pct"]].mean().round(1).unstack("period").to_string())
print("\n   (counts on the test years are not shown in round 2)")

print("\n" + "=" * 20, "E. during training: day 1 on training days by step (average over the markets of a run)")
show = [5000, 10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000]
st = st[st.version.isin(NEW)]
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

print("\n" + "=" * 20, "H. the extra score of the first 3 days and the pull, during training")
for s in ("idx", "fi"):
    for v in NEW:
        d = os.path.join(R1, "runs_versions", f"{s}_{v}_seed0")
        L = pd.read_csv(os.path.join(d, "loss_log.csv"), header=None, names=["step", "loss", "junction", "seconds"]).set_index("step")
        q = L.junction; l = L.loss
        line = f"   {s}_{v}: SOCK loss at 10,000: {l.loc[9500:10000].mean():.4f}, 50,000: {l.loc[49500:50000].mean():.4f}, end: {l.iloc[-50:].mean():.4f}"
        if q.abs().sum() > 0:
            line += f" | extra score at 5,000: {q.loc[5000]:.2f}, 10,000: {q.loc[10000]:.2f}, 20,000: {q.loc[20000]:.2f}, 50,000: {q.loc[50000]:.2f}, end: {q.iloc[-20:].mean():.2f}, lowest: {q.iloc[10:].min():.2f}"
        print(line)
        pf = os.path.join(d, "pull_log.csv")
        if os.path.exists(pf):
            P = pd.read_csv(pf, header=None, names=["step", "punished", "distance"]).set_index("step")
            print(f"        pull: distance of the first memory at step 0: {P.distance.iloc[0]:.1f}, 5,000: {P.distance.loc[5000]:.2f}, 20,000: {P.distance.loc[20000]:.2f}, 50,000: {P.distance.loc[50000]:.2f}, end: {P.distance.iloc[-20:].mean():.2f}; punished part at the end: {P.punished.iloc[-20:].mean():.4f}")
        print(f"        minutes: {L.seconds.iloc[-1] / 60:.1f}; last step {int(L.index[-1])}; NaN in log: {int(L[['loss', 'junction']].isna().sum().sum())}")
B.to_csv(os.path.join(OUT, "round2_day1_from_saved_lines.csv"), index=False)
