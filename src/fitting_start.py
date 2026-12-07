"""Check 7: does a FITTING START bring tomorrow's loss line into the band? No training, the generator's weights are not changed.

  python src/fitting_start.py --returns data/idx_returns.csv --ckpt "runs/idx_seed*/generator_final.pt"
  (writes results/idx/fitting_start.csv)

THE IDEA
  As trained, a small side network turns the 5 known days into the generator's first memory (hidden state). Check 3
  shows that this first memory lies far from the memories the generator uses later in a path. Here the side network is
  left out: the path starts from memories the generator has reached by itself, chosen so that they fit the 5 known days.

HOW
  1. Library. From every training day the generator writes 8 paths of 64 days. Every memory after day 25 to 64 is kept,
     together with the 5 days the generator had just written before it ("its own last 5 days").
  2. Fitting start. For a real day, take the 50 memories of the library whose own last 5 days are closest to the real
     last 5 days (plain distance on the 5 x markets numbers, in the generator's units). From each, write tomorrow 20 times.
     These 1,000 values give tomorrow's line.
  3. Control. The same with 50 memories picked at random (it ignores the 5 known days).
  4. For comparison: the generator as trained (1,000 futures from the side network's start).

SETTINGS (fixed before the generators of this project were scored)
  8 paths per training day, days 25 to 64, 50 nearest memories, 20 draws each, plain distance; tau 5% and 95%.

HOW THE NUMBERS WILL BE READ (written before the new generators were scored)
  F1  "A fitting start brings the count into the band" for a market if its breaks on TRAINING years lie inside 3.5% to 6.5% in every seed.
  F2  "The core of the generator carries usable information about tomorrow" for a market if the place on the scale of the
      fitting start on TEST years is above 30% in every seed, and the control stays below 15%.
"""
import argparse, os, re, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import jt_common as jc
import risk_tools as rt
import baselines as bl
from score import line_row

NC, NG, TAUS = jc.N_COND, jc.N_GEN, bl.TAUS
RUNS, FIRST_DAY, NEAREST, DRAWS, FUTURES = 8, 25, 50, 20, 1000


@torch.no_grad()
def one_step(g, h_prev):
    """One generated day from a given memory. h_prev [B, H] -> returns [B, markets] in the generator's units."""
    z = torch.randn((h_prev.size(0), 1, g.noise_dim), device=h_prev.device)
    zin, zskip = g.proj_in(z).chunk(2, dim=-1)
    h, _ = g.rnn(F.silu(zin), h_prev.unsqueeze(0))
    h = h[:, 0]
    return g.proj_out(h + g.alpha * g.gate(h) * zskip[:, 0])


@torch.no_grad()
def lines_from_memories(g, states, taus, sc, mu, draws, chunk=100_000):
    """states [Q, K, H]: K start memories per day. Returns the lines [tau, Q, market] of K*draws values of tomorrow."""
    Q, K, H = states.shape
    out = []
    per = max(1, chunk // (K * draws))
    for i in range(0, Q, per):
        hh = states[i:i + per].reshape(-1, H).repeat_interleave(draws, dim=0)
        x = one_step(g, hh).view(-1, K * draws, sc.numel()) * sc + mu
        out.append(torch.quantile(x, taus, dim=1).cpu())
    return torch.cat(out, 1).numpy()


def run(returns_csv, ckpt_glob, out_dir=None, repo=None, device="auto", train_end="2016-12-31", every=1, seed=0, gpu_paths=100_000):
    name = bl.dataset_name(returns_csv)
    out_dir = out_dir or os.path.join(ROOT, "results", name); os.makedirs(out_dir, exist_ok=True)
    repo = repo or os.path.join(ROOT, "third_party", "sock")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    dates, names, R, ntr, origins_all = bl.load_dataset(returns_csv, train_end)
    ref_file = os.path.join(out_dir, "reference_lines.npz")
    if not os.path.exists(ref_file):
        bl.run(returns_csv, out_dir, train_end)
    ref = np.load(ref_file)["lines"].astype(float)
    keep = np.zeros(len(origins_all), bool)
    for part in (np.where(origins_all < ntr)[0], np.where(origins_all >= ntr)[0]):
        keep[part[::every]] = True
    origins, ref = origins_all[keep], ref[..., keep]
    is_test = origins >= ntr; y1 = R[origins]
    periods = {"training": ~is_test, "test": is_test}
    i0, i1 = bl.METHODS.index("hist0"), bl.METHODS.index("garch")
    o_lib = origins_all[origins_all < ntr]                                   # the library is built from all training days
    rows, t00 = [], time.time()
    for fi, f in enumerate(jc.ckpts(ckpt_glob)):
        gen = os.path.basename(os.path.dirname(f))
        sd = re.search(r"seed_?(\d+)", gen); sd = int(sd.group(1)) if sd else fi
        g, mean, scale, cfg = jc.load_gen(repo, f, device=dev); g.settle = 0
        Z = torch.tensor((R - mean) / scale, dtype=torch.float32)
        sc, mu = torch.tensor(scale, dtype=torch.float32, device=dev), torch.tensor(mean, dtype=torch.float32, device=dev)
        taus = torch.tensor(TAUS, dtype=torch.float32, device=dev)
        torch.manual_seed(4242 + seed + fi)
        # ---- 1. the library of memories
        keys, states = [], []
        with torch.no_grad():
            for i in range(0, len(o_lib), 100):
                ctx = torch.stack([Z[o - NC:o] for o in o_lib[i:i + 100]]).to(dev)
                out = jc.run(g, ctx.repeat_interleave(RUNS, dim=0), NG)
                for t in range(FIRST_DAY, NG + 1):                           # memory after generated day t, and the 5 days before it
                    keys.append(out["x"][:, t - NC:t].reshape(out["x"].size(0), -1)); states.append(out["h"][:, t - 1])
        keys, states = torch.cat(keys), torch.cat(states)
        kn = (keys ** 2).sum(1)
        # ---- 2. to 4. the three starts
        Qctx = torch.stack([Z[o - NC:o] for o in origins]).to(dev)
        q_flat = Qctx.reshape(len(Qctx), -1)
        lines = {}
        with torch.no_grad():
            asis = []
            per = max(1, (gpu_paths if dev == "cuda" else 25_000) // FUTURES)
            for i in range(0, len(Qctx), per):
                x = jc.run(g, Qctx[i:i + per].repeat_interleave(FUTURES, dim=0), 1)["x"][:, 0].view(-1, FUTURES, sc.numel()) * sc + mu
                asis.append(torch.quantile(x, taus, dim=1).cpu())
            lines["as trained"] = torch.cat(asis, 1).numpy()
            idx_all = []
            for i in range(0, len(q_flat), 256):                             # nearest memories, in pieces to limit memory use
                q = q_flat[i:i + 256]
                best_d = torch.full((len(q), NEAREST), float("inf"), device=dev); best_i = torch.zeros((len(q), NEAREST), dtype=torch.long, device=dev)
                for j in range(0, len(keys), 100_000):
                    dist = (q ** 2).sum(1, keepdim=True) + kn[None, j:j + 100_000] - 2 * q @ keys[j:j + 100_000].T
                    dd = torch.cat([best_d, dist], 1)
                    ii = torch.cat([best_i, torch.arange(j, j + dist.size(1), device=dev).expand(len(q), -1)], 1)
                    top = dd.topk(NEAREST, dim=1, largest=False)
                    best_d, best_i = top.values, ii.gather(1, top.indices)
                idx_all.append(best_i)
            idx_all = torch.cat(idx_all)
            lines[f"fitting start ({NEAREST} nearest memories)"] = lines_from_memories(g, states[idx_all], taus, sc, mu, DRAWS, chunk=gpu_paths if dev == "cuda" else 100_000)
            rnd = torch.randint(0, len(keys), (len(q_flat), NEAREST), device=dev)
            lines["random memories (control)"] = lines_from_memories(g, states[rnd], taus, sc, mu, DRAWS, chunk=gpu_paths if dev == "cuda" else 100_000)
        for m, mk in enumerate(names):
            for k, tau in enumerate(TAUS):
                for per_name, sel in periods.items():
                    y = y1[sel, m]
                    L0, L1 = rt.pinball(y, ref[i0, m, k, sel], tau), rt.pinball(y, ref[i1, m, k, sel], tau)
                    okd = np.isfinite(L0) & np.isfinite(L1)
                    lo, _ = rt.block_bootstrap(lambda a, b: a.mean() - b.mean(), [L0[okd], L1[okd]])
                    for start, Q in lines.items():
                        rows.append(dict(dataset=name, market=mk, tau=tau, period=per_name, gen=gen, seed=sd, start=start, scale_exists=bool(lo > 0),
                                         **line_row(y, Q[k, sel, m], tau, L0, L1, bool(lo > 0))))
        print(f"   {gen}: library of {len(keys):,} memories; done (total {time.time() - t00:.0f} s)", flush=True)
        del keys, states
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "fitting_start.csv"), index=False)
    T = pd.DataFrame(rows)
    low = T[T.tau < 0.5]
    pd.set_option("display.width", 220)
    print("\nlower line (5%): breaks in % on training years / on test years, and place on the scale on test years")
    for mk in names:
        a = low[low.market == mk].pivot_table(index=["gen", "start"], columns="period", values=["breaks_pct", "place_pct"], sort=False).round(1)
        print(f"--- {mk} ---"); print(a.to_string())
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--returns", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--repo", default=None); ap.add_argument("--device", default="auto"); ap.add_argument("--train-end", default="2016-12-31")
    ap.add_argument("--every", type=int, default=1, help="for quick tests: score only every k-th day"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-paths", type=int, default=100_000)
    a = ap.parse_args()
    run(a.returns, a.ckpt, a.out, a.repo, a.device, a.train_end, a.every, a.seed, a.gpu_paths)
