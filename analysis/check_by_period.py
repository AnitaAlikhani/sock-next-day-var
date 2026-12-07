"""by_period.csv against tomorrow.csv for the periods both have (training, test). python check_by_period.py FOLDER"""
import sys, os, numpy as np, pandas as pd
f = sys.argv[1]
bp = pd.read_csv(os.path.join(f, "by_period.csv")); tm = pd.read_csv(os.path.join(f, "tomorrow.csv"))
worst = 0; n = 0
for per in ("training", "test"):
    a = bp[(bp.period == per)]
    for _, r in a.iterrows():
        t = tm[(tm.market == r.market) & np.isclose(tm.tau, r.tau) & (tm.period == per) & (tm.method == r.method)]
        if r.kind == "generator":
            t = t[t.seed == int(str(r.gen).split("seed")[-1])]
        if r.method == "replayed history, last 250 days" and per == "training":
            continue                                   # tomorrow.csv leaves out the first 250 days for this method
        assert len(t) == 1, (r.market, r.tau, per, r.method, r.gen, len(t))
        for c in ("breaks_pct", "qs_bp", "better_than_history_pct"):
            worst = max(worst, abs(float(t[c].iloc[0]) - r[c])); n += 1
print(f"{f}: {n} numbers compared, largest difference {worst:.6f}")
c = bp[(bp.period == "choosing 2017-2018")].n.unique(), bp[(bp.period == "judging 2019-2024")].n.unique(), bp[(bp.period == "test")].n.unique()
print("days: choosing", c[0], "judging", c[1], "test", c[2])
