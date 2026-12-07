"""Checks on a results folder from the GPU runs. Pass the folders as arguments.

  python check_zip.py NEW_FOLDER [OLD_FOLDER]
"""
import hashlib, json, os, re, sys

import numpy as np
import pandas as pd

NEW = sys.argv[1]
OLD = sys.argv[2] if len(sys.argv) > 2 else None
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]


print("=== 1. training logs")
rows = []
RUNS = os.path.join(NEW, "runs")
for run in sorted(os.listdir(RUNS)):
    d = os.path.join(RUNS, run)
    if not os.path.isdir(d):
        continue
    df = pd.read_csv(os.path.join(d, "loss_log.csv"), header=None, names=["step", "loss", "junction", "seconds"])
    step = df.step.values
    back = np.where(np.diff(step) <= 0)[0]
    fin = df.iloc[(back[-1] + 1) if len(back) else 0:]
    log = open(os.path.join(d, "train_log.txt")).read().split("\n")
    cont = [int(re.search(r"(\d+)", l).group(1)) for l in log if l.startswith("continuing at step")]
    rows.append(dict(run=run, finished=os.path.exists(os.path.join(d, "generator_final.pt")), max_step=int(step.max()), distinct_steps=int(df.step.nunique()),
                     repeated_lines=int(df.step.duplicated().sum()), continued_at=cont, done_line=any(l.startswith("done:") for l in log),
                     loss_last50=round(float(fin.loss.tail(50).mean()), 5), gen_MB=round(os.path.getsize(os.path.join(d, "generator_final.pt")) / 1e6, 3)
                     if os.path.exists(os.path.join(d, "generator_final.pt")) else None))
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== 2. notebooks as run: settings and flagged output lines")
for nbname in ("01_train_on_gpu.ipynb", "02_score_on_gpu.ipynb"):
    p = os.path.join(NEW, "notebooks_as_run", nbname)
    if not os.path.exists(p):
        print(nbname, "missing"); continue
    nb = json.load(open(p))
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        out = ""
        for o in c.get("outputs", []):
            if "text" in o:
                out += "".join(o["text"])
            elif o.get("output_type") == "error":
                out += "ERROR " + o.get("ename", "") + ": " + o.get("evalue", "")
        if re.search(r"^(SETS|DEEP_SETS) *=", src, re.M):
            print(f"{nbname}: settings:")
            for l in src.strip().split("\n")[:7]:
                if re.match(r"^[A-Z_]+ *=", l):
                    print("     ", l.split("#")[0].strip())
        flag = [l for l in out.split("\n") if re.search(r"NOTE|Warning|warning|WARN|Error|ERROR|Traceback|CHECK|FAILED|differs|could not|COULD NOT", l)]
        if flag:
            print(f"{nbname} cell {i} [exec {c.get('execution_count')}]: {len(flag)} flagged lines")
            for l in flag[:10]:
                print("        ", l[:200])
        if "score_all.py" in src and "--quick" not in src:
            L = [l for l in out.split("\n") if l.strip()]
            print(f"{nbname} full scoring cell [exec {c.get('execution_count')}]: last lines:", L[-2:] if L else "NO OUTPUT")
        if "run_all.py" in src and "--test" in src:
            L = [l for l in out.split("\n") if "TEST RUN" in l or "Speed" in l]
            print(f"{nbname} test cell: {L}")

print("\n=== 3. scoring info per set")
for s in sorted(os.listdir(os.path.join(NEW, "results"))):
    p = os.path.join(NEW, "results", s, "scoring_info.json")
    if os.path.exists(p):
        j = json.load(open(p))
        print(f"{s}: markets {j['markets']}; generators {j['generators']}; futures {j['futures']}; every {j['every']}; days {j['days']}; silent {j['silent_days']}; "
              f"training days {j['scored_training_days']}, test days {j['scored_test_days']} ({j['first_test_day']} to {j['last_test_day']})")

if OLD:
    print("\n=== 4. same data and same seed-0 generators as in the earlier results?")
    for f in sorted(os.listdir(os.path.join(NEW, "data"))):
        a, b = os.path.join(NEW, "data", f), os.path.join(OLD, "data", f)
        print(f"   data/{f}: {'same' if os.path.exists(b) and sha(a) == sha(b) else 'DIFFERENT OR MISSING IN OLD'}")
    for r in ("idx_seed0", "fx_seed0", "it_seed0"):
        a, b = os.path.join(NEW, "runs", r, "generator_final.pt"), os.path.join(OLD, "runs", r, "generator_final.pt")
        print(f"   runs/{r}/generator_final.pt: {'same' if sha(a) == sha(b) else 'DIFFERENT'}")
