"""The final round, read with the statements F1 to F4 of SCORING.md. Nothing is trained.

  python final_read.py FINAL_FOLDER BASE_FOLDER PROJECT_SRC OUT_FOLDER VERSION [BY_HEART_CSV ...]

FINAL_FOLDER  the results folder of the final round (results_versions/<set>_<VERSION>/sock_lines.npz, ...)
BASE_FOLDER   the results of the 18 unchanged generators (results/<set>/sock_lines.npz)
BY_HEART_CSV  tables of the by-heart test (memo_totals_v3.py) that cover the generators of VERSION
"""
import glob, os, sys

FINAL, BASE, SRC, OUT, VERSION = sys.argv[1:6]
HEART = sys.argv[6:]
sys.path.insert(0, SRC)

import numpy as np
import pandas as pd

import risk_tools as rt
from by_period import period_masks

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
LO, HI, TAU = 3.5, 6.5, 0.05
os.makedirs(OUT, exist_ok=True)
RV = os.path.join(FINAL, "results_versions")
NAMES = {"hist250": "replayed history, last 250 days", "garch": "GARCH", "caviar": "CAViaR", "lin5": "linear model on the 5 days", "net5": "small network on the 5 days"}


def one_line(y, q, q0):
    """Breaks, 'better than history' and its bootstrap interval for one line on the days given."""
    ok = np.isfinite(y) & np.isfinite(q) & np.isfinite(q0)
    y, q, q0 = y[ok], q[ok], q0[ok]
    L0, Lm = rt.pinball(y, q0, TAU), rt.pinball(y, q, TAU)
    lo, hi = rt.block_bootstrap(rt.skill_vs, [L0, Lm])
    return dict(n=int(ok.sum()), breaks=100 * float(np.mean(y < q)), better=100 * rt.skill_vs(L0, Lm), lo=100 * lo, hi=100 * hi)


rows = []
sets = sorted(os.path.basename(os.path.dirname(f))[:-len(VERSION) - 1] for f in glob.glob(os.path.join(RV, f"*_{VERSION}", "sock_lines.npz")))
print("data sets of the final round:", sets)
for s in sets:
    for label, f in ((VERSION, os.path.join(RV, f"{s}_{VERSION}", "sock_lines.npz")), ("paper", os.path.join(BASE, "results", s, "sock_lines.npz"))):
        z = np.load(f, allow_pickle=False)
        mk = [str(m) for m in z["markets"]]; methods = [str(m) for m in z["methods"]]; gens = [str(g) for g in z["gens"]]
        assert abs(float(z["taus"][0]) - TAU) < 1e-9
        y, masks, L, ref = z["y"], period_masks(z["dates"], z["is_test"]), z["lines"], z["reference"]
        silent = [int(v) for v in z["read_from_day"]]
        for mi, m in enumerate(mk):
            for per in ("training", "choosing 2017-2018", "judging 2019-2024"):
                sel = masks[per]; q0 = ref[methods.index("hist0"), mi, 0, sel]
                for gi, g in enumerate(gens):
                    for si, sd in enumerate(silent):
                        rows.append(dict(data_set=s, market=m, period=per, what=label + ("" if si == 0 else ", 10 silent days"), gen=g, **one_line(y[sel, mi], L[gi, 0, sel, si, mi], q0)))     # lines: [generator, line (0 = 5%), day, read from (0 = as trained, 1 = 10 silent days), market]
                if label == VERSION:
                    for k, nm in NAMES.items():
                        rows.append(dict(data_set=s, market=m, period=per, what=nm, gen="", **one_line(y[sel, mi], ref[methods.index(k), mi, 0, sel], q0)))
D = pd.DataFrame(rows)
D["inside"] = (D.breaks >= LO) & (D.breaks <= HI); D["clearly_better"] = D.lo > 0; D["clearly_worse"] = D.hi < 0
D.to_csv(os.path.join(OUT, "final_lines_by_period.csv"), index=False)
n_markets = D[["data_set", "market"]].drop_duplicates().shape[0]
print(f"markets: {n_markets}; generators of the final version: {D[D.what == VERSION].gen.nunique()}; of the paper's method: {D[D.what == 'paper'].gen.nunique()}")


def per_market(what, period, col, how="all"):
    g = D[(D.what == what) & (D.period == period)].groupby(["data_set", "market"])[col]
    return g.all() if how == "all" else g.any()


print("\n" + "=" * 20, "F1, repaired: day-1 breaks of the 5% line on TRAINING years, per market and seed (inside 3.5 to 6.5 for all seeds?)")
for what in (VERSION, "paper"):
    t = D[(D.what == what) & (D.period == "training")].copy(); t["seed"] = t.gen.str.extract(r"seed(\d+)")
    p = t.pivot_table(index=["data_set", "market"], columns="seed", values="breaks").round(1); p["all inside"] = per_market(what, "training", "inside")
    print(f"\n   {what}:"); print(p.to_string()); print(f"   -> markets where F1 holds: {int(p['all inside'].sum())} of {len(p)}")

print("\n" + "=" * 20, "F3, right on new years: day-1 breaks of the 5% line on the JUDGING years 2019-2024, per market and seed")
for what in (VERSION, "paper"):
    t = D[(D.what == what) & (D.period == "judging 2019-2024")].copy(); t["seed"] = t.gen.str.extract(r"seed(\d+)")
    p = t.pivot_table(index=["data_set", "market"], columns="seed", values="breaks").round(1); p["all inside"] = per_market(what, "judging 2019-2024", "inside")
    print(f"\n   {what}:"); print(p.to_string()); print(f"   -> markets where F3 holds: {int(p['all inside'].sum())} of {len(p)}")
r = D[(D.period == "judging 2019-2024") & D.what.isin(NAMES.values())].pivot_table(index=["data_set", "market"], columns="what", values="breaks").round(1)
print("\n   reference methods on the same days (one line each):"); print(r.to_string())
print("   -> markets inside the band:", {c: int(((r[c] >= LO) & (r[c] <= HI)).sum()) for c in r.columns})

print("\n" + "=" * 20, "F4, useful on new years: 'better than replayed history' of the 5% line on the JUDGING years, % (clearly = interval on one side of 0)")
for what in (VERSION, VERSION + ", 10 silent days", "paper", "paper, 10 silent days"):
    t = D[(D.what == what) & (D.period == "judging 2019-2024")].copy(); t["seed"] = t.gen.str.extract(r"seed(\d+)")
    p = t.pivot_table(index=["data_set", "market"], columns="seed", values="better").round(1)
    p["all clearly better"] = per_market(what, "judging 2019-2024", "clearly_better"); p["all clearly worse"] = per_market(what, "judging 2019-2024", "clearly_worse")
    print(f"\n   {what}:"); print(p.to_string())
    print(f"   -> markets clearly better for all seeds: {int(p['all clearly better'].sum())} of {len(p)}; clearly worse for all seeds: {int(p['all clearly worse'].sum())}; "
          f"cases (market x seed) clearly better: {int(t.clearly_better.sum())} of {len(t)}, clearly worse: {int(t.clearly_worse.sum())}; average {t.better.mean():.1f}")
t = D[(D.period == "judging 2019-2024") & D.what.isin(NAMES.values())]
p = t.pivot_table(index=["data_set", "market"], columns="what", values="better").round(1)
print("\n   reference methods on the same days:"); print(p.to_string())
print("   -> markets clearly better than history:", t.groupby("what").clearly_better.sum().to_dict(), "| clearly worse:", t.groupby("what").clearly_worse.sum().to_dict())
print("   -> averages:", t.groupby("what").better.mean().round(1).to_dict())

print("\n" + "=" * 20, "the same on the choosing years 2017-2018 and on the training years (averages over markets and seeds)")
print(D.groupby(["what", "period"])[["breaks", "better"]].mean().round(1).unstack("period").to_string())

if HEART:
    H = pd.concat([pd.read_csv(f) for f in HEART], ignore_index=True).drop_duplicates(["run", "market", "days", "period"])
    H = H[H.run.str.contains(f"_{VERSION}_seed")]
    H["data_set"] = H.run.str.split("_").str[0]; H["seed"] = H.run.str.extract(r"seed(\d+)")
    print("\n" + "=" * 20, "F2, not by heart: correlation of the day-1 middle with the real return in the TRAINING years (limit 0.20), per market and seed")
    p = H[(H.days == 1) & (H.period == "training")].pivot_table(index=["data_set", "market"], columns="seed", values="middle_follows_real").round(2)
    p["all at most 0.20"] = (p <= 0.20).all(axis=1); print(p.to_string())
    print(f"   -> markets where F2 holds: {int(p['all at most 0.20'].sum())} of {len(p)}; largest value {np.nanmax(p.drop(columns='all at most 0.20').values):.2f}")
    print("\n   the same link in the test years (not part of F2), and for longer horizons, average over markets and seeds:")
    print(H.pivot_table(index="days", columns="period", values="middle_follows_real").round(2).to_string())

for name in ("all_by_day.csv", "all_fitting_start.csv", "steps_check_final.csv"):
    f = os.path.join(RV, name)
    if not os.path.exists(f):
        print(f"\n({name} is not in the zip)"); continue
    d = pd.read_csv(f)
    if name == "all_by_day.csv":
        print("\n" + "=" * 20, "breaks of the 5% line by day of the path (average over markets and seeds; 5 is right)")
        d = d[np.isclose(d.tau, 0.05) & d.version.isin([VERSION, "paper (5 December)"]) & d.data_set.isin(sets)]
        print(d.groupby(["version", "period", "day"]).breaks_pct.mean().round(1).unstack("day").to_string())
        print("   by data set, the final version:")
        print(d[d.version == VERSION].groupby(["data_set", "period", "day"]).breaks_pct.mean().round(1).unstack("day").to_string())
    elif name == "all_fitting_start.csv":
        print("\n" + "=" * 20, "fitting start (check 7), 5% line, test years as a whole")
        d = d[np.isclose(d.tau, 0.05) & d.version.isin([VERSION, "paper (5 December)"]) & d.data_set.isin(sets) & (d.period == "test")]
        d = d.assign(clearly_better=d.better_lo > 0, clearly_worse=d.better_hi < 0)
        print(d.groupby(["version", "start"]).agg(cases=("breaks_pct", "size"), breaks=("breaks_pct", "mean"), better=("better_than_history_pct", "mean"),
                                                   clearly_better=("clearly_better", "sum"), clearly_worse=("clearly_worse", "sum")).round(1).to_string())
    else:
        print("\n" + "=" * 20, "during training: day-1 breaks of the 5% line on training days by step (light check; average over the markets of a run)")
        e = d[(d.day == 1) & (d.version == VERSION)].groupby(["run", "step"]).breaks_lower_pct.mean().reset_index()
        show = [5000, 10000, 20000, 30000, 50000, 70000, 90000, 100000]
        print(e[e.step.isin(show)].pivot(index="run", columns="step", values="breaks_lower_pct").round(1).to_string())
