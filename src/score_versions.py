"""Score CHANGED VERSIONS of the training with the same eight checks, and put them next to the unchanged method.
Nothing is trained.

  python src/score_versions.py                # every version found in runs_versions/, full size
  python src/score_versions.py --quick        # small size, only to see that everything works

A version run lives in runs_versions/<set>_<version>_seed<k>/ (written by train.py --variant ...).
For every data set and version: the reference methods and checks 1 to 6 (score.py), check 7 (fitting_start.py),
check 8 (loss_test.py) and tomorrow's line by period (by_period.py). The settings are those of the 18 generators.

Output, in results_versions/:
  <set>_<version>/...          the same tables as in results/<set>/
  all_<table>.csv              all versions joined, with a column `version`; the unchanged generators of results/<set>/
                               with the same seeds are added as version "paper (5 December)"
  round_summary.csv, .txt      one line per data set, market and version, read against the pass mark of SCORING.md
"""
import argparse, datetime, glob, json, os, re, shutil, sys, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import score, fitting_start, loss_test, by_period

TABLES = ["tomorrow", "by_day", "memory", "fixed_share", "realism", "fitting_start", "loss_test", "loss_test_summary", "by_period"]
PAPER = "paper (5 December)"
LO, HI = score.LO, score.HI


def find_versions(runs):
    """{(set, version): [run names]} for finished runs named <set>_<version>_seed<k>."""
    out = {}
    for f in sorted(glob.glob(os.path.join(runs, "*_seed[0-9]*", "generator_final.pt"))):
        name = os.path.basename(os.path.dirname(f))
        m = re.match(r"^([a-z0-9]+)_(.+)_seed(\d+)$", name)
        if m and not name.startswith("gputest"):
            out.setdefault((m.group(1), m.group(2)), []).append(name)
    return out


def seed_of(gen):
    m = re.search(r"seed_?(\d+)", str(gen))
    return int(m.group(1)) if m else -1


def joined(results, base_results, found):
    """One table per kind over all versions, plus the unchanged generators with the same seeds."""
    out = {}
    for t in TABLES:
        parts = []
        for (s, v), names in found.items():
            f = os.path.join(results, f"{s}_{v}", f"{t}.csv")
            if os.path.exists(f):
                d = pd.read_csv(f); d.insert(0, "version", v); d.insert(0, "data_set", s); parts.append(d)
        for s in sorted({s for s, _ in found}):
            f = os.path.join(base_results, s, f"{t}.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                seeds = {seed_of(n) for (ss, _), names in found.items() if ss == s for n in names}
                if "gen" in d.columns:
                    keep = d.gen.isna() | (d.gen.astype(str) == "") | d.gen.map(seed_of).isin(seeds)
                    if "kind" in d.columns:
                        keep = keep | (d.kind == "reference")
                    d = d[keep]
                elif "seed" in d.columns:
                    d = d[d.seed.isna() | d.seed.isin(seeds)]
                d.insert(0, "version", PAPER); d.insert(0, "data_set", s); parts.append(d)
        if parts:
            out[t] = pd.concat(parts, ignore_index=True)
            out[t].to_csv(os.path.join(results, f"all_{t}.csv"), index=False)
    return out


def round_summary(T, results):
    """One line per data set, market and version: the first day against the pass mark, and what else matters at a glance."""
    bd, tm = T["by_day"], T["tomorrow"]
    bp = T.get("by_period"); mem = T.get("memory"); fs = T.get("fixed_share")
    rows = []
    for (s, v, m), g in bd[np.isclose(bd.tau, 0.05)].groupby(["data_set", "version", "market"], sort=False):
        tr = g[g.period == "training"]
        up = bd[(bd.data_set == s) & (bd.version == v) & (bd.market == m) & np.isclose(bd.tau, 0.95) & (bd.period == "training") & (bd.day == 1)]
        day = lambda j, col="breaks_pct": tr[tr.day == j][col].values
        d1 = day(1)
        r = dict(data_set=s, version=v, market=m, generators=len(d1),
                 day1_breaks_training=round(float(d1.mean()), 2), day1_inside_band=bool(np.all((d1 >= LO) & (d1 <= HI))),
                 day1_upper_line_breaks=round(float(up.breaks_pct.mean()), 2) if len(up) else np.nan,
                 day2=round(float(day(2).mean()), 2), day5=round(float(day(5).mean()), 2), day10=round(float(day(10).mean()), 2), day20=round(float(day(20).mean()), 2),
                 width_day1_over_day20=round(float(day(1, "width_pct").mean() / day(20, "width_pct").mean()), 2),
                 middle_moves_day1_over_width_day20=round(float(day(1, "middle_moves_pct").mean() / day(20, "width_pct").mean()), 2))
        t = tm[(tm.data_set == s) & (tm.version == v) & (tm.market == m) & np.isclose(tm.tau, 0.05)]
        s10 = t[(t.method == "SOCK, 10 silent days") & (t.period == "training")].breaks_pct
        r["silent10_breaks_training"] = round(float(s10.mean()), 2) if len(s10) else np.nan
        if bp is not None:
            b = bp[(bp.data_set == s) & (bp.version == v) & (bp.market == m) & np.isclose(bp.tau, 0.05) & (bp.method == "SOCK")]
            for per, col in (("choosing 2017-2018", "better_than_history_choosing"), ("judging 2019-2024", "better_than_history_judging")):
                x = b[b.period == per].better_than_history_pct
                r[col] = round(float(x.mean()), 1) if len(x) else np.nan
            gq = bp[(bp.data_set == s) & (bp.market == m) & np.isclose(bp.tau, 0.05) & (bp.method == "GARCH") & (bp.period == "choosing 2017-2018")].better_than_history_pct
            r["garch_better_than_history_choosing"] = round(float(gq.iloc[0]), 1) if len(gq) else np.nan
        if fs is not None:
            x = fs[(fs.data_set == s) & (fs.version == v) & (fs.market == m) & (fs.silent_days == 0)]
            r["share_of_day1_fixed_by_5_days"] = round(float(x.fixed_share_1day.mean()), 2) if len(x) else np.nan
            r["share_of_64day_total_fixed_by_5_days"] = round(float(x.fixed_share_64days.mean()), 2) if len(x) else np.nan
        if mem is not None:
            x = mem[(mem.data_set == s) & (mem.version == v) & (mem.silent_days == 0) & (mem.day == 0)]
            r["first_memory_distance"] = round(float(x.distance_to_day40.mean()), 1) if len(x) else np.nan
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(results, "round_summary.csv"), index=False)
    lines = ["ROUND SUMMARY (lower line, 5%). Pass mark: the first day is RIGHT in a market if its breaks on training years lie",
             f"inside {LO} to {HI}% for every generator of the version. Versions are ranked by the number of markets where it is right;",
             "ties are broken by 'better than history' on the choosing years 2017-2018, averaged over the markets.", ""]
    rank = S.groupby("version", sort=False).agg(markets=("market", "count"), repaired=("day1_inside_band", "sum"),
                                                 day1_breaks_mean=("day1_breaks_training", "mean"),
                                                 better_choosing=("better_than_history_choosing", "mean") if "better_than_history_choosing" in S else ("day1_breaks_training", "size"))
    rank = rank.sort_values(["repaired", "better_choosing"], ascending=False).round(2)
    lines += ["Ranking of the versions:", rank.to_string(), ""]
    show = [c for c in ["data_set", "market", "version", "day1_breaks_training", "day1_inside_band", "day1_upper_line_breaks", "day2", "day5", "day10", "day20",
                        "width_day1_over_day20", "middle_moves_day1_over_width_day20", "share_of_day1_fixed_by_5_days", "first_memory_distance",
                        "better_than_history_choosing", "garch_better_than_history_choosing"] if c in S.columns]
    with pd.option_context("display.width", 260, "display.max_rows", 500, "display.max_columns", 40):
        lines += ["Per market:", S[show].sort_values(["data_set", "market", "version"]).to_string(index=False)]
    txt = "\n".join(lines)
    open(os.path.join(results, "round_summary.txt"), "w").write(txt + "\n")
    return txt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs_versions")); ap.add_argument("--results", default=os.path.join(ROOT, "results_versions"))
    ap.add_argument("--base-results", default=os.path.join(ROOT, "results"), help="results of the unchanged generators, for the comparison")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--device", default="auto")
    ap.add_argument("--gpu-paths", type=int, default=100_000)
    ap.add_argument("--only-join", action="store_true", help="do not score, only rebuild the joined tables and the summary")
    ap.add_argument("--skip-scored", action="store_true", help="do not score a version again whose tables are there already (they are still joined)")
    a = ap.parse_args()
    found = find_versions(a.runs)
    if not found:
        raise SystemExit(f"no finished version run was found in {a.runs}")
    for (s, v), names in found.items():
        print(f"   {s} / {v}: {', '.join(names)}")
    every, futures = (20, 200) if a.quick else (1, 1000)
    os.makedirs(a.results, exist_ok=True); t0 = time.time(); times = {}
    if not a.only_join:
        for (s, v), names in found.items():
            ts = time.time()
            ret = os.path.join(ROOT, "data", f"{s}_returns.csv"); ck = os.path.join(a.runs, f"{s}_{v}_seed[0-9]*", "generator_final.pt")
            out = os.path.join(a.results, f"{s}_{v}")
            if a.skip_scored and os.path.exists(os.path.join(out, "by_period.csv")):
                before = set(str(g) for g in pd.read_csv(os.path.join(out, "by_period.csv")).gen.dropna().unique())
                if before == set(names):                      # the same generators as last time: nothing new to score
                    print(f"   {s}, version {v}: scored before, its tables are kept", flush=True); continue
                print(f"   {s}, version {v}: scored before with {len(before)} generators, now there are {len(names)}: scored again", flush=True)
            print(f"\n================ {s}, version {v}: {len(names)} generators ================", flush=True)
            os.makedirs(out, exist_ok=True)
            for f in ("reference_lines.npz", "reference_fits.json"):         # the reference methods do not depend on the version:
                src = os.path.join(a.base_results, s, f)                     # take the lines that were computed for the unchanged generators
                if os.path.exists(src) and not os.path.exists(os.path.join(out, f)):
                    shutil.copyfile(src, os.path.join(out, f))
            score.run(ret, ck, out, futures=futures, every=every, device=a.device, net_seeds=1 if a.quick else 5, gpu_paths=a.gpu_paths)
            print(f"\n---------------- {s}, version {v}: check 7, fitting start ----------------", flush=True)
            fitting_start.run(ret, ck, out, device=a.device, every=every, gpu_paths=a.gpu_paths)
            print(f"\n---------------- {s}, version {v}: check 8, training-loss test ----------------", flush=True)
            loss_test.run(ret, ck, out, device=a.device, draws=3 if a.quick else 6, stride=8 if a.quick else 1)
            by_period.run(out)
            times[f"{s}_{v}"] = round(time.time() - ts)
    for s in sorted({s for s, _ in found}):                                  # the unchanged generators by period, if their lines are there
        b = os.path.join(a.base_results, s)
        if os.path.exists(os.path.join(b, "sock_lines.npz")):
            by_period.run(b)
        else:
            print(f"NOTE: no results of the unchanged generators for {s} in {a.base_results}; the comparison lines will be missing")
    T = joined(a.results, a.base_results, found)
    txt = round_summary(T, a.results)
    print("\n" + txt)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    json.dump(dict(when=datetime.datetime.now().isoformat(timespec="seconds"), quick=a.quick, versions={f"{s}_{v}": n for (s, v), n in found.items()},
                   seconds=times, device=dev, device_name=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=str(torch.__version__)),
              open(os.path.join(a.results, "scoring_run.json"), "w"), indent=1)
    print(f"\nALL DONE in {(time.time() - t0) / 60:.1f} minutes. Tables: {a.results}" + ("  (QUICK size: for a look only)" if a.quick else ""))
