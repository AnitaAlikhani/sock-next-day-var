"""Start the training runs (data sets x seeds) and spread them over the GPUs of this machine.

  python src/run_all.py                                  # IDX, FX, IT with seeds 0, 1, 2 on every GPU of the machine
  python src/run_all.py --sets idx fx it fi ph st        # all six daily data sets of the paper
  python src/run_all.py --test                           # two-minute check: 300 steps of one run

  --gpus      GPU numbers to use (as shown by nvidia-smi). Default: all GPUs of the machine.
  --per-gpu   how many runs share one GPU at the same time (default 3; the model is small)
  --extra     extra options handed to train.py, in quotes (for example "--compile")
  --stop-pod  RunPod only: stop this pod about a minute after the last run has finished, so it no longer costs money.
              The files in /workspace stay. Nothing is stopped if no run was started.
  --dry-run   only print the commands, start nothing

Changed versions of the training (SCORING.md, "Round 1"):
  --variants plain corr score3 corr_score3   one run per data set, seed and version; the folder is <set>_<version>_seed<k>
  --runs-dir runs_versions                   keep these runs apart from the 18 generators in runs/
  --keep-every 5000                          also keep a copy of the generator every 5,000 steps
  --pods 3 --this-pod 1                      several machines share one project folder: the list of runs is dealt out in
                                             turn (run 1 to pod 1, run 2 to pod 2, ...), so no run is started twice

Order: seed 0 of every data set first, then seed 1, then seed 2. If time runs short, every set still has a generator.
Runs that already have a finished generator are skipped, and interrupted runs continue where they stopped, so the
command can be repeated safely. Each run writes <runs folder>/<name>/train_log.txt.
If a run fails, the others continue and the failure is listed at the end.
"""
import argparse, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def find_gpus():
    """GPU numbers of this machine, or ['cpu'] if there is none."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True, stderr=subprocess.DEVNULL)
        ids = [line.strip() for line in out.splitlines() if line.strip()]
        if ids:
            return ids
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return [str(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return ["cpu"]


def stop_pod():
    """Ask RunPod to stop this pod (the GPU is released, files in /workspace stay). Uses RunPod's own command line tool,
    which is on every pod: `runpodctl pod stop <pod>`, or `runpodctl stop pod <pod>` on older versions of the tool.
    A stop that works ends this program, so every line printed after a try means that the try did not work."""
    pod, exe = os.environ.get("RUNPOD_POD_ID"), shutil.which("runpodctl")
    if not pod or not exe:
        print("THE POD WAS NOT STOPPED: " + ("this machine has no pod number (RUNPOD_POD_ID)" if not pod else "the tool runpodctl was not found")
              + ". Stop it by hand.", flush=True)
        return False
    wait = float(os.environ.get("SOCK_STOP_WAIT", "90"))
    for cmd in ([exe, "pod", "stop", pod], [exe, "stop", "pod", pod]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            print(f"runpodctl {cmd[1]} {cmd[2]}: exit code {r.returncode}. {(r.stdout + r.stderr).strip()[:300]}", flush=True)
            if r.returncode == 0:
                time.sleep(wait)                                    # a pod that is stopping ends this program within this time
                print("the pod is still running after that command", flush=True)
        except Exception as e:
            print(f"runpodctl {cmd[1]} {cmd[2]}: {type(e).__name__}: {e}", flush=True)
    print("THE POD COULD NOT BE STOPPED AUTOMATICALLY. Stop it by hand.", flush=True)
    return False


def last_speed(log_file):
    """Seconds per step between the last two lines of a loss_log.csv (columns: step, loss, junction, seconds)."""
    try:
        rows = [line.strip().split(",") for line in open(log_file) if line.strip()]
        rows = [r for r in rows if len(r) >= 4]
        a, b = rows[-2], rows[-1]
        return (float(b[3]) - float(a[3])) / max(1, int(b[0]) - int(a[0]))
    except Exception:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["idx", "fx", "it"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--variants", nargs="*", default=None, help="changed versions of the training (see train.py); default: the unchanged method")
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"), help="folder that holds the runs")
    ap.add_argument("--keep-every", type=int, default=0, help="keep a copy of the generator every this many steps (0 = none)")
    ap.add_argument("--pods", type=int, default=1, help="number of machines that share this project folder")
    ap.add_argument("--this-pod", type=int, default=1, help="number of this machine, 1 to --pods")
    ap.add_argument("--gpus", nargs="+", default=["auto"]); ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--test", action="store_true")
    ap.add_argument("--extra", default="", help="extra options passed to train.py, in quotes")
    ap.add_argument("--stop-pod", action="store_true", help="RunPod only: stop this pod when the last run has finished")
    a = ap.parse_args()
    if not 1 <= a.this_pod <= a.pods:
        raise SystemExit("--this-pod must be a number from 1 to --pods")
    gpus = find_gpus() if a.gpus == ["auto"] else a.gpus
    train = [sys.executable, os.path.join(HERE, "train.py")]
    RUNS = os.path.abspath(a.runs_dir)
    variants = a.variants or [None]

    jobs = []
    if a.test:
        s = a.sets[0]; v = variants[-1]                                        # the last version named is the one with the most changes
        name = f"gputest_{s}" + (f"_pod{a.this_pod}" if a.pods > 1 else "")      # one test folder per pod
        cmd = train + ["--returns", os.path.join(ROOT, "data", f"{s}_returns.csv"), "--seed", "0", "--steps", "300", "--name", name, "--out", RUNS]
        cmd += (["--variant", v] if v not in (None, "base") else []) + (["--save-every", "100", "--keep-every", "100"] if a.keep_every else [])
        jobs.append((name, cmd + a.extra.split()))
        gpus = gpus[:1]
    else:
        every = []
        for seed in a.seeds:                       # seed 0 of every set first, then seed 1, ...
            for s in a.sets:
                for v in variants:
                    every.append((f"{s}_seed{seed}" if v in (None, "base") else f"{s}_{v}_seed{seed}", s, seed, v))
        mine = [j for k, j in enumerate(every) if k % a.pods == a.this_pod - 1]
        if a.pods > 1:
            print(f"pod {a.this_pod} of {a.pods}: {len(mine)} of the {len(every)} runs belong to this pod: {', '.join(m[0] for m in mine)}", flush=True)
        for name, s, seed, v in mine:
            data = os.path.join(ROOT, "data", f"{s}_returns.csv")
            if not os.path.exists(data):
                print(f"skip {name}: {data} is missing (download the data first)", flush=True); continue
            if os.path.exists(os.path.join(RUNS, name, "generator_final.pt")):
                print(f"skip {name}: already finished", flush=True); continue
            cmd = train + ["--returns", data, "--seed", str(seed), "--resume", "--out", RUNS]
            cmd += (["--variant", v] if v not in (None, "base") else []) + (["--keep-every", str(a.keep_every)] if a.keep_every else [])
            jobs.append((name, cmd + a.extra.split()))
    if a.dry_run:
        print(f"GPUs: {gpus}, {a.per_gpu} runs per GPU at the same time")
        for name, cmd in jobs:
            print(name + ":  " + " ".join(cmd))
        sys.exit(0)

    slots = [g for g in gpus for _ in range(1 if a.test else a.per_gpu)]      # one entry per run that may be active
    running, failed, done, t0, n_jobs = {}, [], [], time.time(), len(jobs)
    print(f"{len(jobs)} runs to do, at most {len(slots)} at the same time, on GPUs {gpus}", flush=True)
    while jobs or running:
        for slot in range(len(slots)):
            if slot not in running and jobs:
                name, cmd = jobs.pop(0)
                os.makedirs(os.path.join(RUNS, name), exist_ok=True)
                env = dict(os.environ)
                if slots[slot] != "cpu":
                    env["CUDA_VISIBLE_DEVICES"] = str(slots[slot])
                else:
                    cmd = cmd + ["--device", "cpu"]
                log = open(os.path.join(RUNS, name, "train_log.txt"), "a")
                running[slot] = (name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log, time.time())
                print(f"[{(time.time() - t0) / 60:6.1f} min] started {name} on GPU {slots[slot]}", flush=True)
        time.sleep(2 if a.test else 15)
        for slot, (name, proc, log, ts) in list(running.items()):
            code = proc.poll()
            if code is not None:
                log.close(); del running[slot]
                (done if code == 0 else failed).append(name)
                print(f"[{(time.time() - t0) / 60:6.1f} min] {'finished' if code == 0 else 'FAILED'} {name} after {(time.time() - ts) / 60:.1f} min"
                      + ("" if code == 0 else f" (see {os.path.join(os.path.basename(RUNS), name, 'train_log.txt')})"), flush=True)
    print(f"\nfinished {len(done)} runs, failed {len(failed)}" + (f": {failed}" if failed else ""), flush=True)
    if a.test:
        name = (done + failed)[0]
        tail = open(os.path.join(RUNS, name, "train_log.txt")).read().strip().splitlines()[-6:]
        if done:
            sp = last_speed(os.path.join(RUNS, name, "loss_log.csv"))
            print("THE TEST RUN WORKED.")
            if sp:
                print(f"Speed: {sp:.4f} seconds per step. One full run of 100,000 steps, alone on this machine, takes about {sp * 100000 / 60:.0f} minutes.")
        else:
            print("THE TEST RUN FAILED. Last lines of its log:")
        print("\n".join("   " + t for t in tail))
        sys.exit(0 if done else 1)
    if a.stop_pod:
        if n_jobs == 0:
            print("no run was started this time, so the pod is left on", flush=True)
        else:
            print("the last run has finished: this pod is stopped in 60 seconds (files in /workspace stay)", flush=True)
            time.sleep(float(os.environ.get("SOCK_STOP_DELAY", "60")))
            stop_pod()
    sys.exit(1 if failed else 0)
