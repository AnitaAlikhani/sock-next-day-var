"""Check 8: does the TRAINING LOSS notice whether the first generated days are right? No training.

  python src/loss_test.py --returns data/idx_returns.csv --ckpt "runs/idx_seed*/generator_final.pt"
  (writes results/idx/loss_test.csv)

THE IDEA
  SOCK is trained to make the average of 4,096 features of its 69-day paths equal to that of real paths. If the first
  generated days are off (checks 1 and 2), does this loss see it? The test: take the generator's paths and swap three
  days for something else, at the start (days 1 to 3) and in the middle (days 30 to 32), and see what the loss says.

SETS OF PATHS (all start with the same real 5 known days)
  G           the generator's own 64 days
  TRUE@p      the same, with days p..p+2 replaced by what really happened             (p = 1 and p = 30)
  OWN2@p      the same, with days p..p+2 replaced by those of a second, independent run of the generator
  OWN_WIDE@1  the generator's own days 1 to 3, stretched around their middle to the width of the real days
  WRONG       the generator shown the 5 known days of another period
  REPLAY      the real 64 days of another period (what replayed history would give)

  benefit of true days at p = loss(OWN2@p) - loss(TRUE@p), as a share of loss(G): how much better the loss rates true
  days than the generator's own days at that place, when both are cut loose from the rest of the path.

SETTINGS (fixed before the generators of this project were scored)
  all training paths (every second one with --stride 2), 6 independent draws, one draw of the random kernels (seed 2024),
  the loss as in training: squared gap of the feature averages plus spread / 1,024; the squared gap is estimated without
  bias from pairs of draws.

HOW THE NUMBERS WILL BE READ (written before the new generators were scored)
  L1  "The loss does not see the difference at the start" if the benefit of true days at days 1 to 3 is not larger than at
      days 30 to 32 in every seed. "It sees it" if it is more than twice as large in every seed. Otherwise: mixed.
"""
import argparse, os, re, sys, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import jt_common as jc
import baselines as bl

NC, NG = jc.N_COND, jc.N_GEN


def run(returns_csv, ckpt_glob, out_dir=None, repo=None, device="auto", train_end="2016-12-31", draws=6, stride=1, kernel_seed=2024):
    name = bl.dataset_name(returns_csv)
    out_dir = out_dir or os.path.join(ROOT, "results", name); os.makedirs(out_dir, exist_ok=True)
    repo = repo or os.path.join(ROOT, "third_party", "sock")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    dates, names, R, ntr, _ = bl.load_dataset(returns_csv, train_end)
    rows, t00 = [], time.time()
    for fi, f in enumerate(jc.ckpts(ckpt_glob)):
        gen = os.path.basename(os.path.dirname(f))
        sd = re.search(r"seed_?(\d+)", gen); sd = int(sd.group(1)) if sd else fi
        g, mean, scale, cfg = jc.load_gen(repo, f, device=dev); g.settle = 0
        Xall, starts_all = jc.complete_windows((R[:ntr] - mean) / scale, NC + NG)
        X = torch.tensor(Xall[::stride], dtype=torch.float32, device=dev); starts = starts_all[::stride]
        N = len(X); ctx, fut = X[:, :NC], X[:, NC:]
        torch.manual_seed(31337 + fi)

        def far_perm():                                                      # for every path, another one at least 69 days away
            out = np.empty(N, int)
            for i in range(N):
                ok = np.where(np.abs(starts - starts[i]) >= NC + NG)[0]
                if len(ok) == 0:
                    raise SystemExit("too few paths: no other path lies 69 or more trading days away")
                out[i] = ok[torch.randint(0, len(ok), (1,)).item()]
            return torch.tensor(out, device=dev)

        with torch.no_grad():
            mids, wids = [], []
            for i in range(0, N, 100):                                       # middle and width of the generator's days 1 to 3
                e = jc.run(g, ctx[i:i + 100].repeat_interleave(200, dim=0), 3)["x"].view(-1, 200, 3, X.size(-1))
                mids.append(e.mean(1)); wids.append(e.std(1))
            mid, wid = torch.cat(mids), torch.cat(wids)
            real_w = fut[:, :3].std(0, keepdim=True)
            D = jc.make_sock(repo, cfg, dim=X.size(-1), device=dev); D.fit_input_scales(X)
            torch.manual_seed(kernel_seed); D.resample()
            fr = torch.cat([D._forward(X[i:i + 512], scale=False) for i in range(0, N, 512)])
            D.fit_feature_scales(fr); fr = D._scale_output(fr)
            torch.manual_seed(4000 + fi)
            acc = {}
            for _ in range(draws):
                fg = jc.run(g, ctx, NG)["x"]; fg2 = jc.run(g, ctx, NG)["x"]; pm = far_perm(); fw = jc.run(g, ctx[pm], NG)["x"]
                G = torch.cat([ctx, fg], 1)

                def put(days3, p):
                    o = G.clone(); o[:, NC + p - 1:NC + p + 2] = days3; return o

                sets = {"G": G, "TRUE@1": put(fut[:, 0:3], 1), "OWN2@1": put(fg2[:, 0:3], 1), "TRUE@30": put(fut[:, 29:32], 30),
                        "OWN2@30": put(fg2[:, 29:32], 30),
                        "OWN_WIDE@1": put(mid + (fg[:, :3] - mid) * (real_w / wid.mean(0, keepdim=True)), 1),
                        "WRONG": torch.cat([ctx, fw], 1), "REPLAY": torch.cat([ctx, fut[pm]], 1)}
                for key, A in sets.items():
                    dd = torch.cat([D(A[i:i + 512]) for i in range(0, N, 512)]) - fr
                    acc.setdefault(key, []).append((dd.mean(0).cpu(), dd.var(0, correction=1).cpu()))
        for key, st in acc.items():
            ms = torch.stack([m for m, _ in st]); vs = torch.stack([v for _, v in st]); Dn = len(st)
            gap = float(((ms.sum(0) ** 2 - (ms ** 2).sum(0)) / (Dn * (Dn - 1))).mean())          # squared gap, without bias
            loo = [float((((ms.sum(0) - ms[j]) ** 2 - ((ms ** 2).sum(0) - ms[j] ** 2)) / ((Dn - 1) * (Dn - 2))).mean()) for j in range(Dn)]
            spread = float(vs.mean() / 1024)
            rows.append(dict(dataset=name, gen=gen, seed=sd, paths=N, set=key, gap=gap, spread=spread, loss=gap + spread, gap_min=min(loo), gap_max=max(loo)))
        print(f"   {gen}: {N} training paths, {draws} draws; done (total {time.time() - t00:.0f} s)", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "loss_test.csv"), index=False)
    T = pd.DataFrame(rows); P = T.pivot(index="gen", columns="set", values="loss")
    S = pd.DataFrame({"loss of the generator's paths": P["G"],
                      "benefit of true days 1-3, % of loss": 100 * (P["OWN2@1"] - P["TRUE@1"]) / P["G"],
                      "benefit of true days 30-32, % of loss": 100 * (P["OWN2@30"] - P["TRUE@30"]) / P["G"],
                      "own days 1-3 at real width, % change of loss": 100 * (P["OWN_WIDE@1"] / P["G"] - 1),
                      "wrong 5 known days, % change of loss": 100 * (P["WRONG"] / P["G"] - 1),
                      "replayed real paths, % change of loss": 100 * (P["REPLAY"] / P["G"] - 1)})
    S.to_csv(os.path.join(out_dir, "loss_test_summary.csv"))
    pd.set_option("display.width", 250)
    print("\n" + S.round(4).to_string())
    a, b = S["benefit of true days 1-3, % of loss"], S["benefit of true days 30-32, % of loss"]
    verdict = "the loss does not see the difference at the start" if (a <= b).all() else ("the loss sees it" if (a > 2 * b).all() else "mixed")
    print(f"L1: {verdict}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--returns", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--repo", default=None); ap.add_argument("--device", default="auto"); ap.add_argument("--train-end", default="2016-12-31")
    ap.add_argument("--draws", type=int, default=6); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--kernel-seed", type=int, default=2024)
    a = ap.parse_args()
    run(a.returns, a.ckpt, a.out, a.repo, a.device, a.train_end, a.draws, a.stride, a.kernel_seed)
