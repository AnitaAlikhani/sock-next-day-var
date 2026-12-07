"""Per-set ranges over markets and seeds, and exact values near the edges of the band."""
import os, sys
import numpy as np, pandas as pd
NEW = sys.argv[1]; R = os.path.join(NEW, "results")
tm = pd.read_csv(os.path.join(R, "all_tomorrow.csv")); bd = pd.read_csv(os.path.join(R, "all_by_day.csv")); ft = pd.read_csv(os.path.join(R, "all_fitting_start.csv"))
lo = lambda d: d[np.isclose(d.tau, 0.05)]
tm, bd, ft = lo(tm), lo(bd), lo(ft)
rows = []
for s in ["idx", "fx", "it", "fi", "ph", "st", "all"]:
    a = tm if s == "all" else tm[tm.dataset == s]; b = bd if s == "all" else bd[bd.dataset == s]; f = ft if s == "all" else ft[ft.dataset == s]
    r = lambda x: f"{x.min():.1f} to {x.max():.1f}"
    sock = a[a.method == "SOCK"]; s10 = a[a.method == "SOCK, 10 silent days"]; fit = f[f.start.str.contains("fitting")]
    rows.append(dict(set=s, day1_test=r(sock[sock.period == "test"].breaks_pct), day1_tr=r(b[(b.period == "training") & (b.day == 1)].breaks_pct),
                     day2_tr=r(b[(b.period == "training") & (b.day == 2)].breaks_pct), day5_tr=r(b[(b.period == "training") & (b.day == 5)].breaks_pct),
                     day10_tr=r(b[(b.period == "training") & (b.day == 10)].breaks_pct), day20_tr=r(b[(b.period == "training") & (b.day == 20)].breaks_pct),
                     silent10_tr=r(s10[s10.period == "training"].breaks_pct), fit_tr=r(fit[fit.period == "training"].breaks_pct),
                     better_trained_test=r(sock[sock.period == "test"].better_than_history_pct)))
print(pd.DataFrame(rows).to_string(index=False))
x = tm[(tm.method == "SOCK") & (tm.period == "test")].sort_values("breaks_pct").head(5)[["dataset", "market", "seed", "breaks_pct", "n"]]
print("\nsmallest day-1 breaks on test years (R1 needs all outside 3.5 to 6.5):"); print(x.round(3).to_string(index=False))
x = tm[(tm.method == "SOCK") & (tm.period == "test")].sort_values("better_than_history_pct", ascending=False).head(4)[["dataset", "market", "seed", "better_than_history_pct", "better_lo", "better_hi"]]
print("\nbest 'better than history' of SOCK as trained on test years:"); print(x.round(2).to_string(index=False))
m = pd.read_csv(os.path.join(R, "all_memory.csv")); m0 = m[(m.silent_days == 0) & (m.day == 0)]
print("\nfirst-memory distance at the start, per set (min to max over seeds):"); print(m0.groupby("dataset").distance_to_day40.agg(["min", "max"]).round(1).T.to_string())
print("\nupper line day-1 breaks, training, all markets and seeds:", end=" ")
bu = pd.read_csv(os.path.join(R, "all_by_day.csv")); bu = bu[np.isclose(bu.tau, 0.95) & (bu.period == "training") & (bu.day == 1)]
print(f"{bu.breaks_pct.min():.1f} to {bu.breaks_pct.max():.1f}")
