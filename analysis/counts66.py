"""How many of the market-seed cases are clearly better / clearly worse than replayed history on test years (lower line)."""
import os, sys
import numpy as np, pandas as pd
R = os.path.join(sys.argv[1], "results")
tm = pd.read_csv(os.path.join(R, "all_tomorrow.csv")); ft = pd.read_csv(os.path.join(R, "all_fitting_start.csv"))
tm = tm[np.isclose(tm.tau, 0.05) & (tm.period == "test")]; ft = ft[np.isclose(ft.tau, 0.05) & (ft.period == "test")]
def cnt(d, label):
    print(f"{label:28s} cases {len(d):3d}: clearly better {int((d.better_lo > 0).sum()):3d}, clearly worse {int((d.better_hi < 0).sum()):3d}, neither {int(((d.better_lo <= 0) & (d.better_hi >= 0)).sum()):3d}; "
          f"range {d.better_than_history_pct.min():.1f} to {d.better_than_history_pct.max():.1f}")
cnt(tm[tm.method == "SOCK"], "SOCK as trained")
cnt(tm[tm.method == "SOCK, 10 silent days"], "SOCK, 10 silent days")
cnt(ft[ft.start.str.contains("fitting")], "SOCK, fitting start")
cnt(ft[ft.start.str.contains("random")], "control (random memories)")
for m in ["GARCH", "CAViaR", "linear model on the 5 days", "small network on the 5 days", "replayed history, last 250 days"]:
    cnt(tm[tm.method == m], m)
print()
for lab, d in (("10 silent days", tm[tm.method == "SOCK, 10 silent days"]), ("fitting start", ft[ft.start.str.contains("fitting")])):
    g = d.assign(b=d.better_lo > 0, w=d.better_hi < 0).groupby("dataset")[["b", "w"]].sum().astype(int)
    print(lab, "clearly better / clearly worse per set (of markets x 3 seeds):", {k: f"{v.b}/{v.w}" for k, v in g.iterrows()})
