"""Round 3: apply the written rule (SCORING.md) and name the setting of the narrow start. Nothing is trained.

Only training years and the choosing years 2017-2018 are read. The judging years are not read.

  python round3_choose.py ROUND3_FOLDER OUT_FOLDER BY_HEART_CSV [BY_HEART_CSV ...]
"""
import glob, os, sys

R3, OUT = sys.argv[1], sys.argv[2]
HEART = sys.argv[3:]

import numpy as np
import pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
CAND = {"score3_narrow": 2, "score3_narrow3": 3, "score3_narrow4": 4, "score3_narrow6": 6, "score3_narrow8": 8}
SHOW = ["plain", "score3"] + list(CAND)
LO, HI, LIMIT, WITHIN = 3.5, 6.5, 0.20, 1.0
RV = os.path.join(R3, "results_versions")
os.makedirs(OUT, exist_ok=True)

S = pd.read_csv(os.path.join(RV, "round_summary.csv"))
S = S[S.version.isin(SHOW)][["data_set", "version", "market", "generators", "day1_breaks_training", "day1_inside_band", "day1_upper_line_breaks", "day2", "day5", "day20",
                               "width_day1_over_day20", "middle_moves_day1_over_width_day20", "better_than_history_choosing", "garch_better_than_history_choosing",
                               "share_of_day1_fixed_by_5_days", "first_memory_distance"]]
S["version"] = pd.Categorical(S.version, SHOW, ordered=True)

# day 1 on training years, recomputed here from the saved lines of every candidate
rows = []
for v in CAND:
    for f in sorted(glob.glob(os.path.join(RV, f"*_{v}", "sock_lines.npz"))):
        s = os.path.basename(os.path.dirname(f))[:-len(v) - 1]
        z = np.load(f, allow_pickle=False); te = z["is_test"]; y = z["y"]; L = z["lines"]
        assert abs(float(z["taus"][0]) - 0.05) < 1e-9 and L.shape[0] == 1
        for mi, m in enumerate(str(x) for x in z["markets"]):
            ok = ~te & np.isfinite(y[:, mi]) & np.isfinite(L[0, 0, :, 0, mi])            # lines: [generator, line, day, read from, market]
            rows.append(dict(data_set=s, version=v, market=m, recomputed=100 * float(np.mean(y[ok, mi] < L[0, 0, ok, 0, mi]))))
Rc = pd.DataFrame(rows).merge(S, on=["data_set", "version", "market"])
print(f"day-1 breaks on training years recomputed from the saved lines: {len(Rc)} numbers, largest difference to the table from the GPU run {np.abs(Rc.recomputed - Rc.day1_breaks_training).max():.2f} points")

H = pd.concat([pd.read_csv(f) for f in HEART], ignore_index=True)
H = H[(H.period == "training") & (H.days == 1)].drop_duplicates(["run", "market"])
H["version"] = H.run.str.replace(r"^[a-z0-9]+_", "", regex=True).str.replace(r"_seed\d+$", "", regex=True)
H["data_set"] = H.run.str.split("_").str[0]
S = S.merge(H[["data_set", "version", "market", "middle_follows_real"]].rename(columns={"middle_follows_real": "by_heart"}), on=["data_set", "version", "market"], how="left")
S["version"] = pd.Categorical(S.version, SHOW, ordered=True)
S.to_csv(os.path.join(OUT, "round3_per_market.csv"), index=False)

print("\nper market: day-1 breaks of the 5% line on training years (5 is right)")
print(S.pivot_table(index=["data_set", "market"], columns="version", values="day1_breaks_training", observed=True).round(1).to_string())
print("\nper market: by-heart correlation at 1 day, training years (limit 0.20)")
print(S.pivot_table(index=["data_set", "market"], columns="version", values="by_heart", observed=True).round(2).to_string())
print("\nper market: better than replayed history on 2017-2018, % (GARCH in the last column)")
p = S.pivot_table(index=["data_set", "market"], columns="version", values="better_than_history_choosing", observed=True).round(1)
p["GARCH"] = S[S.version == "score3_narrow"].set_index(["data_set", "market"]).garch_better_than_history_choosing.round(1)
print(p.to_string())

T = S.groupby("version", observed=True).agg(markets=("market", "size"), repaired=("day1_inside_band", "sum"), day1_breaks=("day1_breaks_training", "mean"),
                                           day2=("day2", "mean"), day5=("day5", "mean"), day20=("day20", "mean"), upper_day1=("day1_upper_line_breaks", "mean"),
                                           width_day1_over_day20=("width_day1_over_day20", "mean"), middle_moves=("middle_moves_day1_over_width_day20", "mean"),
                                           fixed_by_5_days=("share_of_day1_fixed_by_5_days", "mean"), by_heart_max=("by_heart", "max"),
                                           better_2017_2018=("better_than_history_choosing", "mean"))
bs = S.pivot_table(index="version", columns="data_set", values="better_than_history_choosing", observed=True)
for c in bs.columns:
    T[f"better_{c}"] = bs[c]
T["numbers"] = [CAND.get(v, np.nan) for v in T.index]
T["passes"] = (T.repaired >= 5) & (T.by_heart_max <= LIMIT) & T.index.isin(list(CAND))
print("\nthe candidates (and plain and score3 for comparison):")
print(T.round(2).to_string())
T.to_csv(os.path.join(OUT, "round3_candidates.csv"))

ok = T[T.passes]
print("\nTHE RULE")
print(f"1. settings that pass (repaired in at least 5 of 7 markets, by-heart at most {LIMIT}): {list(ok.index)}")
if len(ok) == 0:
    raise SystemExit("no setting passes. By the rule there is then nothing to choose; look at the tables above.")
top = ok[ok.repaired == ok.repaired.max()]
print(f"2. most markets repaired ({int(ok.repaired.max())}): {list(top.index)}")
best = top.better_2017_2018.max()
near = top[top.better_2017_2018 >= best - WITHIN].sort_values("numbers")
print(f"3. best 'better than history' on 2017-2018 among them: {best:.2f}% ({top.better_2017_2018.idxmax()}); within {WITHIN} point of it: {[(v, round(float(x), 2)) for v, x in near.better_2017_2018.items()]}")
print(f"   -> CHOSEN (the fewest numbers among these): {near.index[0]} ({int(near.numbers.iloc[0])} numbers)")
garch = S[S.version == "score3_narrow"].garch_better_than_history_choosing.mean()
print(f"\nfor comparison on 2017-2018, average over the 7 markets: GARCH {garch:.2f}%")
