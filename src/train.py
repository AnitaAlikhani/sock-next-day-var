"""Train the SOCK generator on one data set, with the settings of the paper.

  python src/train.py --returns data/idx_returns.csv --seed 0

The data file comes from get_data.py: first column dates, then one column of daily log returns per market.
Rows up to --train-end (default 2016-12-31) are the training years. Each market is centred and scaled with its
training-year mean and standard deviation (paper, Appendix C.3.1). The training paths are all stretches of
5 known days + 64 following days inside the training years.

Settings (all from the paper and the public code at commit 6459b1c): 100,000 steps, batch 1,024, hidden size 128,
4,096 random convolution features re-drawn every 100 steps, cumulative-sum and positive/negative-part augmentation,
AdamW with learning rate 3e-4 (5% warm-up, linear decay over the last 70%), weight decay 0.01, gradient clipping 1.

The training loop is a copy of scripts/train.py of the public code. With the same seed and data it gives the same
loss to 8 digits (checked on CPU at steps 100 and 200).

Output: runs/<set>_seed<k>/generator_final.pt (weights + the mean and scale of every market + all settings),
loss_log.csv (training loss every 100 steps). A stopped run continues with --resume.

Changed versions of the training (not used for the 18 generators of the paper's method; see SCORING.md, "Round 1").
Each changes ONE thing, except the last, which has both changes:
  --variant plain         nothing is changed (the method of the paper, in a folder of its own)
  --variant corr          the option bias_correction of the public script is switched on: the part of the loss that
                          comes from chance alone (variance of the paired differences / batch size) is subtracted
  --variant score3        the first 3 generated days are also scored against the 3 days that really followed
                          (energy score, weight 0.01)
  --variant corr_score3   both
  older names, kept: settle10, biascorr (= corr), jscore (= score3), noise32
A changed version writes to <set>_<variant>_seed<k>.
  --keep-every 5000       also keep a copy of the generator every 5,000 steps (folder steps/), to see how day 1 develops during training
"""
import argparse, json, os, subprocess, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jt_common as jc
import sock_variants as sv

VARIANTS = {
    "base": {},
    "settle10": {"settle": 10},
    "biascorr": {"bias_correction": True},
    "jscore": {"junction_weight": 0.01, "junction_days": 3},
    "noise32": {"initial_noise_dim": 32},
    "plain": {},
    "corr": {"bias_correction": True},
    "score3": {"junction_weight": 0.01, "junction_days": 3},
    "corr_score3": {"bias_correction": True, "junction_weight": 0.01, "junction_days": 3},
    # round 2: versions against learning the training days by heart
    "pull": {"pull_weight": 0.01},
    "score3_pull": {"junction_weight": 0.01, "junction_days": 3, "pull_weight": 0.01},
    "score3_narrow": {"junction_weight": 0.01, "junction_days": 3, "bottleneck": 2, "bottleneck_noise": 0.25},
    "score3_blur": {"junction_weight": 0.01, "junction_days": 3, "context_noise": 1.0},
    # round 3: how wide the narrow start should be (score3_narrow lets 2 numbers through)
    "score3_narrow3": {"junction_weight": 0.01, "junction_days": 3, "bottleneck": 3, "bottleneck_noise": 0.25},
    "score3_narrow4": {"junction_weight": 0.01, "junction_days": 3, "bottleneck": 4, "bottleneck_noise": 0.25},
    "score3_narrow6": {"junction_weight": 0.01, "junction_days": 3, "bottleneck": 6, "bottleneck_noise": 0.25},
    "score3_narrow8": {"junction_weight": 0.01, "junction_days": 3, "bottleneck": 8, "bottleneck_noise": 0.25},
}

ap = argparse.ArgumentParser()
ROOT = os.path.dirname(HERE)
ap.add_argument("--repo", default=os.path.join(ROOT, "third_party", "sock")); ap.add_argument("--returns", default=None)
ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
ap.add_argument("--variant", default="base", choices=list(VARIANTS)); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train-end", default="2016-12-31"); ap.add_argument("--columns", nargs="+", default=None)
ap.add_argument("--steps", type=int, default=100_000); ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--augs", default="cumsum,posneg"); ap.add_argument("--device", default="auto")
ap.add_argument("--compile", action="store_true", help="torch.compile the feature map (faster on GPU)")
ap.add_argument("--save-every", type=int, default=5000); ap.add_argument("--resume", action="store_true")
ap.add_argument("--keep-every", type=int, default=0, help="keep a copy of the generator every this many steps (0 = keep none)")
ap.add_argument("--pt", default=None, help="for checks only: a data file in the public repo's own format (already scaled)")
ap.add_argument("--name", default=None)
a = ap.parse_args()

V = dict(settle=0, bias_correction=False, junction_weight=0.0, junction_days=3, initial_noise_dim=None,
         pull_weight=0.0, pull_limit=2.0, context_noise=0.0, bottleneck=0, bottleneck_noise=0.0); V.update(VARIANTS[a.variant])
NC, NG = jc.N_COND, jc.N_GEN
cfg = dict(steps=a.steps, batch_size=a.batch, hidden_dim=128, mix_dim=256, kernels_per_group=8, kernel_width=2, kernel_length=9,
           resample_every=100, pooling="soft_std", augmentations=a.augs.split(","), temperature=0.1, learning_rate=3e-4,
           warmup_steps=int(a.steps * 0.05), warmdown_steps=int(a.steps * 0.7), weight_decay=0.01, max_gradient_norm=1.0,
           context_length=NC, future_length=NG, dtype="float32", variant=a.variant, **V)
dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
dataset = os.path.basename(a.returns).replace("_returns.csv", "").replace(".csv", "") if a.returns else "check"
tag = dataset if a.variant == "base" else f"{dataset}_{a.variant}"
run_dir = os.path.join(a.out, a.name or f"{tag}_seed{a.seed}"); os.makedirs(run_dir, exist_ok=True)

jc.add_repo(a.repo)
from sock.utils import lr_schedule, seed_all
seed_all(a.seed)
if dev == "cuda":
    torch.backends.cudnn.benchmark = True          # as in scripts/train.py of the public code

# ---------------------------------------------------------------- data
if a.pt:
    path = torch.load(a.pt, map_location="cpu")["train/path"].to(torch.float32)
    mean, scale, names = np.zeros(path.size(1)), np.ones(path.size(1)), [f"channel{i}" for i in range(path.size(1))]
    paths = path.unfold(0, NC + NG, 1).permute(0, 2, 1).contiguous()
else:
    df = pd.read_csv(a.returns, parse_dates=[0], index_col=0)
    names = a.columns or list(df.select_dtypes("number").columns)
    tr = df.loc[:a.train_end, names]
    mean, scale = tr.mean().values, tr.std(ddof=0).values
    w, _ = jc.complete_windows(((tr.values - mean) / scale), NC + NG)
    paths = torch.tensor(w, dtype=torch.float32)
paths = paths.to(dev); N, dim = paths.size(0), paths.size(2)
print(f"{dataset} ({a.variant}) seed {a.seed} on {dev}: {N} training paths of {NC}+{NG} days, {dim} markets {names}; {a.steps} steps, batch {a.batch}", flush=True)

# ---------------------------------------------------------------- feature map, generator (same order as the public script)
D = jc.make_sock(a.repo, cfg, dim=dim, device=dev)
Dm = torch.compile(D) if a.compile else D
G = sv.make_class(a.repo)(dim=dim, hidden_dim=128, n_cond_steps=NC, initial_noise_dim=V["initial_noise_dim"], settle=V["settle"],
                           context_noise=V["context_noise"], bottleneck=V["bottleneck"], bottleneck_noise=V["bottleneck_noise"]).to(dev)
opt = torch.optim.AdamW(G.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_schedule(s, up=cfg["warmup_steps"], down=cfg["warmdown_steps"], total=a.steps))
start, state_file, log_file = 0, os.path.join(run_dir, "state.pt"), os.path.join(run_dir, "loss_log.csv")
if a.resume and os.path.exists(state_file):
    st = torch.load(state_file, map_location=dev, weights_only=False)
    G.load_state_dict(st["G"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start = st["step"]
    D.resample()
    print(f"continuing at step {start}", flush=True)
elif os.path.exists(log_file):
    os.remove(log_file)
    if os.path.exists(os.path.join(run_dir, "pull_log.csv")):
        os.remove(os.path.join(run_dir, "pull_log.csv"))


def commit():
    """Version of the public SOCK code that was used: the COMMIT file written at set-up, or git inside that folder."""
    f = os.path.join(a.repo, "COMMIT")
    if os.path.exists(f):
        return open(f).read().strip()
    if os.path.exists(os.path.join(a.repo, ".git")):
        try:
            return subprocess.check_output(["git", "-C", a.repo, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            pass
    return "unknown"


def safe_save(obj, file):
    """Write to a spare name first and then rename, so that a machine that is switched off in the middle leaves no
    half-written file. If the file system refuses the rename, write directly."""
    try:
        torch.save(obj, file + ".part"); os.replace(file + ".part", file)
    except OSError:
        torch.save(obj, file)


def save_generator(step, file):
    """The generator after `step` training steps, with everything needed to use it."""
    ck = dict(state_dict={k: v.detach().cpu() for k, v in G.state_dict().items()}, mean=[float(v) for v in mean], scale=[float(v) for v in scale],
              feature_names=[str(n) for n in names], upstream_commit=commit(), hidden_dim=128, n_cond_steps=NC, n_gen_steps=NG,
              completed_steps=int(step), configuration=cfg, variant=a.variant, dataset=dataset, settle=int(V["settle"]),
              initial_noise_dim=V["initial_noise_dim"], training_seed=int(a.seed), training_paths=int(N), train_end=a.train_end,
              context_noise=float(V["context_noise"]), bottleneck=int(V["bottleneck"]), bottleneck_noise=float(V["bottleneck_noise"]),
              pull_weight=float(V["pull_weight"]), pull_limit=float(V["pull_limit"]),
              environment=dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"))
    safe_save(ck, file)


def save_final(step):
    save_generator(step, os.path.join(run_dir, "generator_final.pt"))


# ---------------------------------------------------------------- training loop (mirrors scripts/train.py)
G.train(); f_real = None; t0 = time.time(); J = V["junction_days"]; mark_t, mark_step = t0, start
for step in range(start, a.steps):
    opt.zero_grad()
    if step > 0 and step % cfg["resample_every"] == 0:
        D.resample(); f_real = None
    if f_real is None:
        f_real = D.forward_and_fit_scales(paths)
    idx = torch.randint(0, N, (a.batch,), device=dev)
    x0 = paths[idx, :NC]
    x_fake = G(x0, n_steps=NG)
    f_fake = Dm(x_fake)
    f_rb = f_real[idx]
    if V["bias_correction"]:
        delta = f_fake - f_rb
        loss = delta.mean(0).square().mean() - (delta.var(dim=0, correction=1).mean() / delta.size(0))
    else:
        loss = F.mse_loss(f_fake.mean(0), f_rb.mean(0))
    sock_t, junc_t = loss.detach(), None
    if V["junction_weight"] > 0:
        x2 = G(x0, n_steps=J)[:, NC:]                               # a second, independent set of first days
        X, X2, Y = x_fake[:, NC:NC + J].flatten(1), x2.flatten(1), paths[idx, NC:NC + J].flatten(1)
        es = (X - Y).norm(dim=1).mean() - 0.5 * (X - X2).norm(dim=1).mean()
        loss = loss + V["junction_weight"] * es; junc_t = es.detach()
    if V["pull_weight"] > 0:
        # the pull: the first memory has to stay inside the range of normal memories (those of generated days 25 to 40).
        # d2 is the squared distance from their centre, measured with their own spread, per number of the memory:
        # about 1 for a normal memory. Only the part above pull_limit is punished.
        h0, hh = G.memories(x0[:256], n_steps=40)
        late = hh[:, 24:].reshape(-1, hh.size(-1)).detach()
        mu = late.mean(0); cov = torch.cov(late.T)
        cov = cov + 1e-3 * cov.diagonal().mean() * torch.eye(cov.size(0), device=dev)
        dlt = h0 - mu
        d2 = (torch.linalg.solve(cov, dlt.T).T * dlt).sum(1) / h0.size(1)
        pull = F.relu(d2 - V["pull_limit"]).mean()
        loss = loss + V["pull_weight"] * pull; pull_t = (pull.detach(), d2.detach().mean())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(G.parameters(), cfg["max_gradient_norm"])
    opt.step(); sched.step()
    if step % 100 == 0 or step == a.steps - 1:
        sock_part, junc = sock_t.item(), (junc_t.item() if junc_t is not None else 0.0)
        with open(log_file, "a") as fh:
            fh.write(f"{step},{sock_part:.8f},{junc:.6f},{time.time() - t0:.1f}\n")
        if V["pull_weight"] > 0:                                      # its own small file, so that loss_log.csv keeps its four columns
            with open(os.path.join(run_dir, "pull_log.csv"), "a") as fh:
                fh.write(f"{step},{pull_t[0].item():.6f},{pull_t[1].item():.4f}\n")
    if step == 100 or (step > 0 and step % 1000 == 0):
        now = time.time(); per = (now - mark_t) / max(1, step - mark_step); mark_t, mark_step = now, step
        print(f"step {step}: loss {sock_part:.5f}" + (f", score of the first days {junc:.4f}" if junc else "") +
              f"; {per:.4f} s per step, about {(a.steps - step) * per / 3600:.2f} h left", flush=True)
    if step > 0 and step % a.save_every == 0:
        safe_save(dict(G=G.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1), state_file)
    if a.keep_every > 0 and (step + 1) % a.keep_every == 0 and step + 1 < a.steps:
        os.makedirs(os.path.join(run_dir, "steps"), exist_ok=True)
        save_generator(step + 1, os.path.join(run_dir, "steps", f"generator_step{step + 1:06d}.pt"))
save_final(a.steps)
print(f"done: {os.path.join(run_dir, 'generator_final.pt')}", flush=True)
