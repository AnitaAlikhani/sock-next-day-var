"""How does the first day develop DURING training? Nothing is trained.

  python src/steps_check.py                   # every run in runs_versions/ that kept copies of its generator

A run started with --keep-every 5000 keeps a copy of its generator every 5,000 steps (folder steps/). For each copy
this script repeats a light form of check 2 on the training years: the generator is shown the 5 real days before
every 4th training day, writes 300 futures of 20 days, and the 5% and 95% lines of day 1, 2, 3, 5, 10 and 20 are
compared with the real return of that day. It also notes how wide the futures of a day are and how much their middle
moves from day to day. Every copy gets the same random numbers, so the copies can be compared with each other.

Output: results_versions/steps_check.csv (one row per run, step, market and day) and a small table on the screen.
A difference that is small early and grows late would mean that stopping the training earlier helps.
"""
import argparse, glob, os, re, sys, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import jt_common as jc
import baselines as bl
import score

NC = jc.N_COND


def run(runs, results, every=4, futures=300, device="auto", gpu_paths=100_000, train_end="2016-12-31", repo=None, versions=None, out_name="steps_check.csv"):
    repo = repo or os.path.join(ROOT, "third_party", "sock")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    rows, t0, data = [], time.time(), {}
    for run_dir in sorted(glob.glob(os.path.join(runs, "*_seed[0-9]*"))):
        name = os.path.basename(run_dir)
        m = re.match(r"^([a-z0-9]+)_(.+)_seed(\d+)$", name)
        copies = sorted(glob.glob(os.path.join(run_dir, "steps", "generator_step*.pt")))
        final = os.path.join(run_dir, "generator_final.pt")
        if not m or name.startswith("gputest") or not copies:
            continue
        s, v, sd = m.group(1), m.group(2), int(m.group(3))
        if versions and v not in versions:
            continue
        if s not in data:
            data[s] = bl.load_dataset(os.path.join(ROOT, "data", f"{s}_returns.csv"), train_end)
        dates, names, R, ntr, origins = data[s]
        o_tr = origins[origins < ntr][::every]
        files = [(int(re.search(r"step(\d+)", os.path.basename(f)).group(1)), f) for f in copies]
        for step, f in files + ([(None, final)] if os.path.exists(final) else []):
            g, mean, scale, cfg = jc.load_gen(repo, f, device=dev)
            step = int(cfg.get("steps", 0)) if step is None else step
            Z = torch.tensor((R - mean) / scale, dtype=torch.float32)
            torch.manual_seed(1234)
            Q, C, W = score.path_lines(g, Z, o_tr, mean, scale, futures, dev, gpu_paths)        # Q [tau, day, position, market]
            for mi, mk in enumerate(names):
                real_sd = float(np.nanstd(R[:ntr, mi]))
                for j in score.DAYS:
                    c = score.POS.index(j); tgt = o_tr + j - 1; ok = tgt < ntr
                    y = R[tgt[ok], mi]; fin = np.isfinite(y)
                    rows.append(dict(run=name, data_set=s, version=v, seed=sd, step=step, market=mk, day=j, n=int(fin.sum()),
                                     breaks_lower_pct=100 * float(np.mean(y[fin] < Q[0, ok, c, mi][fin])),
                                     breaks_upper_pct=100 * float(np.mean(y[fin] > Q[1, ok, c, mi][fin])),
                                     width_over_real=float(W[ok, c, mi].mean() / real_sd), middle_moves_over_real=float(C[ok, c, mi].std() / real_sd)))
        print(f"   {name}: {len(files) + int(os.path.exists(final))} copies checked (total {time.time() - t0:.0f} s)", flush=True)
    if not rows:
        print("no run with kept copies was found"); return None
    df = pd.DataFrame(rows); os.makedirs(results, exist_ok=True)
    df.to_csv(os.path.join(results, out_name), index=False)
    d1 = df[df.day == 1].groupby(["run", "step"]).agg(lower=("breaks_lower_pct", "mean"), upper=("breaks_upper_pct", "mean"),
                                                        width=("width_over_real", "mean"), middle=("middle_moves_over_real", "mean")).reset_index()
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
        print("\nDay 1, breaks of the 5% line in % on training days (5 is right), average over the markets, by training step:")
        print(d1.pivot(index="run", columns="step", values="lower").round(1).to_string())
        print("\nDay 1, width of the futures against the size of real moves (about 1 is right):")
        print(d1.pivot(index="run", columns="step", values="width").round(2).to_string())
        print("\nDay 1, how much the middle of the futures moves from day to day, against the size of real moves (near 0 is right):")
        print(d1.pivot(index="run", columns="step", values="middle").round(2).to_string())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs_versions")); ap.add_argument("--results", default=os.path.join(ROOT, "results_versions"))
    ap.add_argument("--every", type=int, default=4); ap.add_argument("--futures", type=int, default=300)
    ap.add_argument("--device", default="auto"); ap.add_argument("--gpu-paths", type=int, default=100_000)
    ap.add_argument("--versions", nargs="*", default=None, help="only these versions (default: every run that kept copies)")
    ap.add_argument("--out-name", default="steps_check.csv")
    a = ap.parse_args()
    run(a.runs, a.results, a.every, a.futures, a.device, a.gpu_paths, versions=a.versions, out_name=a.out_name)
