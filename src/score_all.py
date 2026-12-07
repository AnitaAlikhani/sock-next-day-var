"""Score every data set that has finished generators. Nothing is trained.

  python src/score_all.py                 # all data sets found in runs/, full size
  python src/score_all.py --quick         # the same at a small size, to see in a few minutes that everything works
  python src/score_all.py --sets idx fx   # only these data sets
  python src/score_all.py --gpu-paths 20000   # take only a small share of the GPU (for scoring while training is running)

For every data set: the reference methods (baselines.py) and checks 1 to 6 (score.py).
For the data sets named by --deep (default: idx): also check 7 (fitting_start.py) and check 8 (loss_test.py).
All tables go to results/<set>/; the tables of all sets are also joined in results/all_<table>.csv,
and the plain-text readings in results/overview.txt.
"""
import argparse, datetime, glob, json, os, sys, time
import pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import score, fitting_start, loss_test

TABLES = ["tomorrow", "by_day", "memory", "fixed_share", "realism", "fitting_start", "loss_test", "loss_test_summary"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=None); ap.add_argument("--deep", nargs="*", default=["idx"])
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--device", default="auto")
    ap.add_argument("--gpu-paths", type=int, default=100_000, help="futures handled at once on a GPU; use a small number while training runs on the same GPU")
    ap.add_argument("--results", default=os.path.join(ROOT, "results")); ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    a = ap.parse_args()
    found = sorted({os.path.basename(os.path.dirname(f)).rsplit("_seed", 1)[0] for f in glob.glob(os.path.join(a.runs, "*_seed[0-9]*", "generator_final.pt"))})
    sets = [s for s in (a.sets or found) if s in found and os.path.exists(os.path.join(ROOT, "data", f"{s}_returns.csv"))]
    skipped = [s for s in (a.sets or found) if s not in sets]
    if skipped:
        print(f"skipped (no finished generator or no data file): {skipped}")
    if not sets:
        raise SystemExit("no data set with finished generators was found in runs/")
    every, futures = (20, 200) if a.quick else (1, 1000)
    os.makedirs(a.results, exist_ok=True); t0 = time.time(); times = {}
    for s in sets:
        ts = time.time()
        ret = os.path.join(ROOT, "data", f"{s}_returns.csv"); ck = os.path.join(a.runs, f"{s}_seed[0-9]*", "generator_final.pt")
        out = os.path.join(a.results, s)
        print(f"\n================ {s}: {len(glob.glob(ck))} generators ================", flush=True)
        score.run(ret, ck, out, futures=futures, every=every, device=a.device, net_seeds=1 if a.quick else 5, gpu_paths=a.gpu_paths)
        if s in a.deep:
            print(f"\n---------------- {s}: check 7, fitting start ----------------", flush=True)
            fitting_start.run(ret, ck, out, device=a.device, every=every, gpu_paths=a.gpu_paths)
            print(f"\n---------------- {s}: check 8, training-loss test ----------------", flush=True)
            loss_test.run(ret, ck, out, device=a.device, draws=3 if a.quick else 6, stride=8 if a.quick else 1)
        times[s] = round(time.time() - ts)
    for t in TABLES:                                                         # one joined table per kind, over all data sets
        parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.results, "*", f"{t}.csv")))]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(os.path.join(a.results, f"all_{t}.csv"), index=False)
    with open(os.path.join(a.results, "overview.txt"), "w") as fh:
        for f in sorted(glob.glob(os.path.join(a.results, "*", "summary.txt"))):
            fh.write(open(f).read() + "\n\n")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    json.dump(dict(when=datetime.datetime.now().isoformat(timespec="seconds"), quick=a.quick, sets=sets, seconds_per_set=times, device=dev,
                   device_name=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=str(torch.__version__)),
              open(os.path.join(a.results, "scoring_run.json"), "w"), indent=1)
    print(f"\nALL DONE in {(time.time() - t0) / 60:.1f} minutes. Tables: {a.results}" + ("  (QUICK size: for a look only, not for the report)" if a.quick else ""))
