"""Verify the tables of a results folder and apply the readings R1 to R4, F1, F2, L1 over all seeds.

  python readings.py NEW_FOLDER OUT_FOLDER [OLD_FOLDER]
"""
import os, sys

import numpy as np
import pandas as pd

NEW, OUT = sys.argv[1], sys.argv[2]
OLD = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 80); pd.set_option("display.max_rows", 500)
R = os.path.join(NEW, "results")
T = {n: pd.read_csv(os.path.join(R, f"all_{n}.csv")) for n in ["tomorrow", "by_day", "memory", "fixed_share", "realism", "fitting_start", "loss_test", "loss_test_summary"]}
tm, bd, ft = T["tomorrow"].copy(), T["by_day"].copy(), T["fitting_start"].copy()
short = {"replayed history, training years": "hist0", "replayed history, last 250 days": "hist250", "GARCH": "garch", "CAViaR": "caviar",
         "linear model on the 5 days": "lin5", "small network on the 5 days": "net5", "SOCK": "SOCK", "SOCK, 10 silent days": "SOCK+10"}
tm["m"] = tm["method"].map(short); assert tm["m"].notna().all()
ft["s"] = ft["start"].map(lambda s: "as trained" if "trained" in s else "fitting" if "fitting" in s else "random")
SETS = {"idx": ["sp500", "vix", "gold"], "fx": ["eurusd", "jpyusd", "gbpusd"], "it": ["msft", "googl", "nvda", "aapl"],
        "fi": ["jpm", "db", "ubs", "hsbc"], "ph": ["pfe", "jnj", "azn", "nvs"], "st": ["pg", "nsrgy", "ko", "ul"]}
MK = [(s, m) for s in SETS for m in SETS[s]]
LO, HI = 3.5, 6.5
inside = lambda v: (v >= LO) & (v <= HI)


def pinball_bp(y, q, tau):
    return 1e4 * np.mean((tau - (y < q)) * (y - q))


# ------------------------------------------------------------------ A. tables against the saved lines
print("=== A. SOCK rows of the table for tomorrow, recomputed from the saved lines and the raw returns")
worst, n_cmp = {}, 0
for s in SETS:
    z = np.load(os.path.join(R, s, "sock_lines.npz"), allow_pickle=False)
    ret = pd.read_csv(os.path.join(NEW, "data", f"{s}_returns.csv")); ret = ret.set_index(ret.columns[0])
    mk = [str(m) for m in z["markets"]]; meth = [str(m) for m in z["methods"]]; gens = [str(g) for g in z["gens"]]
    assert np.nanmax(np.abs(ret.loc[[str(d) for d in z["dates"]], mk].values - z["y"])) == 0
    tr = ret[ret.index <= "2016-12-31"]
    for gi, gen in enumerate(gens):
        sd = int(gen.split("seed")[-1])
        for mi, m in enumerate(mk):
            for ki, tau in enumerate(z["taus"]):
                q0 = np.quantile(tr[m].dropna().values, tau)
                for per, sel in (("training", ~z["is_test"]), ("test", z["is_test"])):
                    y = z["y"][sel, mi]
                    L0 = pinball_bp(y, np.full(y.shape, q0), tau); Lg = pinball_bp(y, z["reference"][meth.index("garch"), mi, ki, sel], tau)
                    for c, lab in ((0, "SOCK"), (1, "SOCK+10")):
                        q = z["lines"][gi, ki, sel, c, mi]; Lm = pinball_bp(y, q, tau)
                        row = tm[(tm.dataset == s) & (tm.market == m) & np.isclose(tm.tau, tau) & (tm.period == per) & (tm.m == lab) & (tm.seed == sd)]
                        assert len(row) == 1, (s, m, tau, per, lab, sd, len(row)); row = row.iloc[0]
                        mine = dict(breaks_pct=100 * np.mean((y < q) if tau < 0.5 else (y > q)), qs_bp=Lm, better_than_history_pct=100 * (1 - Lm / L0))
                        if row.scale_exists:
                            mine["place_pct"] = 100 * (L0 - Lm) / (L0 - Lg)
                        for k, v in mine.items():
                            worst[k] = max(worst.get(k, 0), abs(v - row[k])); n_cmp += 1
print(f"   {n_cmp} numbers compared; largest absolute differences: " + ", ".join(f"{k} {v:.5f}" for k, v in worst.items()))

if OLD:
    print("\n=== B. seed 0 of IDX, FX, IT: this scoring against the earlier scoring")
    for name, keys, cols in (("tomorrow", ["dataset", "market", "tau", "period", "method", "seed"], ["breaks_pct", "qs_bp", "better_than_history_pct"]),
                             ("by_day", ["dataset", "market", "tau", "period", "gen", "day"], ["breaks_pct"]),
                             ("fitting_start", ["dataset", "market", "tau", "period", "gen", "start"], ["breaks_pct", "qs_bp"]),
                             ("memory", ["dataset", "gen", "silent_days", "day"], ["fixed_by_5_days", "distance_to_day40"]),
                             ("fixed_share", ["dataset", "gen", "silent_days", "market"], ["fixed_share_1day", "fixed_share_64days"])):
        old = pd.read_csv(os.path.join(OLD, "results", f"all_{name}.csv"))
        new = T[name]
        if "seed" in new.columns:
            new = new[(new.seed == 0) | new.seed.isna()]
        j = old.merge(new, on=keys, suffixes=("_old", "_new"))
        print(f"   {name}: {len(j)} of {len(old)} old rows matched; largest absolute difference: " +
              ", ".join(f"{c} {np.nanmax(np.abs(j[c + '_old'] - j[c + '_new'])):.4f}" for c in cols))

# ------------------------------------------------------------------ C. readings over the seeds
def rng(v, nd=1):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return "n/a"
    return f"{v.min():.{nd}f} to {v.max():.{nd}f}" if v.max() - v.min() >= 0.5 * 10 ** (-nd) else f"{v.mean():.{nd}f}"


rows = []
for s, m in MK:
    a = tm[(tm.dataset == s) & (tm.market == m) & np.isclose(tm.tau, 0.05)]
    b = bd[(bd.dataset == s) & (bd.market == m) & np.isclose(bd.tau, 0.05)]
    f = ft[(ft.dataset == s) & (ft.market == m) & np.isclose(ft.tau, 0.05)]
    g = lambda per, lab, col="breaks_pct": a[(a.period == per) & (a.m == lab)].sort_values("seed")[col].values
    d = lambda per, day: b[(b.period == per) & (b.day == day)].sort_values("seed").breaks_pct.values
    fs = lambda per, st, col="breaks_pct": f[(f.period == per) & (f.s == st)].sort_values("seed")[col].values
    scale = bool(a[(a.period == "test") & (a.m == "garch")].scale_exists.iloc[0])
    ref = lambda lab, col: float(a[(a.period == "test") & (a.m == lab)][col].iloc[0])
    d1te, d1tr, d10, d20 = g("test", "SOCK"), d("training", 1), d("training", 10), d("training", 20)
    s10 = g("training", "SOCK+10"); fit_tr = fs("training", "fitting")
    assert len(d1te) == 3 and len(d1tr) == 3 and len(s10) == 3 and len(fit_tr) == 3, (s, m)
    pl_tr, pl_s10 = g("test", "SOCK", "place_pct"), g("test", "SOCK+10", "place_pct")
    pl_fit, pl_ctl = fs("test", "fitting", "place_pct"), fs("test", "random", "place_pct")
    sig = lambda lo, hi: int(np.sum(lo > 0)) - int(np.sum(hi < 0))             # seeds clearly better minus seeds clearly worse
    rows.append(dict(set=s, market=m,
                     hist0_breaks_test=ref("hist0", "breaks_pct"), garch_better=ref("garch", "better_than_history_pct"), scale=scale,
                     day1_test=rng(d1te), R1=bool(np.all(~inside(d1te))),
                     day1_tr=rng(d1tr), day10_tr=rng(d10), day20_tr=rng(d20), R2=bool(np.all(~inside(d1tr)) and np.all(inside(d10)) and np.all(inside(d20))),
                     silent10_tr=rng(s10), R3=bool(np.all(inside(s10))),
                     fit_tr=rng(fit_tr), F1=bool(np.all(inside(fit_tr))),
                     better_trained=rng(g("test", "SOCK", "better_than_history_pct"), 0),
                     better_s10=rng(g("test", "SOCK+10", "better_than_history_pct"), 1),
                     s10_seeds_clearly_better=int(np.sum(g("test", "SOCK+10", "better_lo") > 0)), s10_seeds_clearly_worse=int(np.sum(g("test", "SOCK+10", "better_hi") < 0)),
                     better_fit=rng(fs("test", "fitting", "better_than_history_pct"), 1),
                     fit_seeds_clearly_better=int(np.sum(fs("test", "fitting", "better_lo") > 0)), fit_seeds_clearly_worse=int(np.sum(fs("test", "fitting", "better_hi") < 0)),
                     place_s10=rng(pl_s10, 0) if scale else "no scale", R4_trained=bool(np.all(pl_tr > 30)) if scale else None, R4_s10=bool(np.all(pl_s10 > 30)) if scale else None,
                     place_fit=rng(pl_fit, 0) if scale else "no scale", place_ctl=rng(pl_ctl, 0) if scale else "no scale",
                     F2=bool(np.all(pl_fit > 30) and np.all(pl_ctl < 15)) if scale else None))
rd = pd.DataFrame(rows)
rd.to_csv(os.path.join(OUT, "readings_by_market.csv"), index=False)

print("\n=== C1. counts of breaks, lower line (5% is right; band 3.5 to 6.5). Ranges over the 3 seeds")
print(rd[["set", "market", "day1_test", "R1", "day1_tr", "day10_tr", "day20_tr", "R2", "silent10_tr", "R3", "fit_tr", "F1"]].to_string(index=False))
print("\n=== C2. usefulness on test years: better than replayed history, in % (ranges over seeds); number of seeds clearly better / clearly worse")
print(rd[["set", "market", "hist0_breaks_test", "garch_better", "scale", "better_trained", "better_s10", "s10_seeds_clearly_better", "s10_seeds_clearly_worse",
          "better_fit", "fit_seeds_clearly_better", "fit_seeds_clearly_worse"]].round(1).to_string(index=False))
print("\n=== C3. place on the scale, test years (ranges over seeds)")
print(rd[["set", "market", "scale", "place_s10", "R4_trained", "R4_s10", "place_fit", "place_ctl", "F2"]].to_string(index=False))

print("\n=== C4. how many markets, per set and in all")
cnt = []
for s in list(SETS) + ["ALL"]:
    x = rd if s == "ALL" else rd[rd.set == s]
    yes = lambda c: f"{int(x[c].fillna(False).astype(bool).sum())} of {int(x[c].notna().sum())}"
    cnt.append(dict(set=s, markets=len(x), R1=yes("R1"), R2=yes("R2"), R3=yes("R3"), R4_trained=yes("R4_trained"), R4_silent10=yes("R4_s10"), F1=yes("F1"), F2=yes("F2")))
cnt = pd.DataFrame(cnt); cnt.to_csv(os.path.join(OUT, "readings_counts.csv"), index=False)
print(cnt.to_string(index=False))

# ------------------------------------------------------------------ D. generators themselves
print("\n=== D1. check 8, training-loss test (per generator)")
ls = T["loss_test_summary"].copy()
ls.columns = ["gen", "loss", "true_1_3", "true_30_32", "own_wide", "wrong_5", "replay"]
ls["L1"] = np.where(ls.true_1_3 <= ls.true_30_32, "does not see it", np.where(ls.true_1_3 > 2 * ls.true_30_32, "sees it", "mixed"))
print(ls.round(4).to_string(index=False))
ls.to_csv(os.path.join(OUT, "loss_test_by_generator.csv"), index=False)
ls["set"] = ls.gen.str.split("_").str[0]
print("L1 per set (all seeds 'does not see it'):", {s: bool((ls[ls.set == s].L1 == "does not see it").all()) for s in SETS})

print("\n=== D2. check 3, first memory: distance to the memories of day 40, by day (as trained), per generator; and with 10 silent days")
mem = T["memory"]
p = mem[mem.silent_days == 0].pivot_table(index=["dataset", "gen"], columns="day", values="distance_to_day40").round(1)
p["start_after_10_silent"] = mem[(mem.silent_days == 10) & (mem.day == 0)].set_index(["dataset", "gen"]).distance_to_day40.round(1)
print(p.to_string())
print("\nshare of the memory fixed by the 5 known days at the start / day 10 / day 64:")
q = mem[mem.silent_days == 0].pivot_table(index=["dataset", "gen"], columns="day", values="fixed_by_5_days")[[0, 10, 64]].round(2)
print(q.to_string())

print("\n=== D3. check 4: share of the spread of the 1-day return fixed by the 5 known days (range over seeds), as trained | with 10 silent days; and of the 64-day total")
fsr = T["fixed_share"]
out = []
for s, m in MK:
    x = fsr[(fsr.dataset == s) & (fsr.market == m)]
    out.append(dict(set=s, market=m, day1_trained=rng(x[x.silent_days == 0].fixed_share_1day, 2), day1_silent10=rng(x[x.silent_days == 10].fixed_share_1day, 2),
                    total64_trained=rng(x[x.silent_days == 0].fixed_share_64days, 2), total64_silent10=rng(x[x.silent_days == 10].fixed_share_64days, 2)))
print(pd.DataFrame(out).to_string(index=False))

print("\n=== D4. check 6: realism scores (as trained), ranges over seeds")
rl = T["realism"]
out = []
for s in SETS:
    for per in ("training", "test"):
        x = rl[(rl.dataset == s) & (rl.period == per) & (rl.silent_days == 0)]
        out.append(dict(set=s, period=per, acf=rng(x.acf, 3), ccf=rng(x.ccf, 3), es=rng(x.es, 3)))
print(pd.DataFrame(out).to_string(index=False))

print("\n=== E. upper line (95%), day-1 breaks on training years (range over seeds), and width / movement of the middle on day 1 and day 20 (lower-line rows, training, mean over seeds)")
bu = T["by_day"]
out = []
for s, m in MK:
    u = bu[(bu.dataset == s) & (bu.market == m) & np.isclose(bu.tau, 0.95) & (bu.period == "training")]
    l = bu[(bu.dataset == s) & (bu.market == m) & np.isclose(bu.tau, 0.05) & (bu.period == "training")]
    out.append(dict(set=s, market=m, upper_day1=rng(u[u.day == 1].breaks_pct), upper_day20=rng(u[u.day == 20].breaks_pct),
                    width_day1=round(l[l.day == 1].width_pct.mean(), 2), width_day20=round(l[l.day == 20].width_pct.mean(), 2),
                    middle_day1=round(l[l.day == 1].middle_moves_pct.mean(), 2), middle_day20=round(l[l.day == 20].middle_moves_pct.mean(), 2)))
print(pd.DataFrame(out).to_string(index=False))
