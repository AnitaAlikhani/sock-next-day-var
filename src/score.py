"""Score the trained generators of ONE data set. Nothing is trained and no generator is changed.

  python src/score.py --returns data/idx_returns.csv --ckpt "runs/idx_seed*/generator_final.pt"
  (writes results/idx/*.csv, sock_lines.npz and summary.txt; the reference methods are computed first if missing)

WHAT IS ASKED OF EVERY GENERATOR, FOR EVERY MARKET OF THE SET
  For every real day: show the generator the 5 real days before it, let it write 1,000 possible futures of 20 days,
  and read off the 5% loss line (and the 95% line on the other side) of day 1, 2, 3, 5, 10 and 20 of those futures.

  check 1  TOMORROW'S LINE. Day 1 of the futures against tomorrow's real return: share of breaks (5% is right),
           quantile score, and the place between two reference methods
           (0% = replayed history of the training years, 100% = frozen GARCH). Other reference methods next to it.
  check 2  BY DAY OF THE PATH. The line of day j against the real return of that day, j = 1, 2, 3, 5, 10, 20.
           A generator that starts well has 5% breaks on every day.
  check 3  THE FIRST MEMORY. The generator's memory (hidden state) at the start and after day 1, 2, 3, 5, 10, 20, 40, 64:
           how much of it is fixed by the 5 known days, and how far it lies from the memories of day 40.
  check 4  WHAT THE 5 KNOWN DAYS FIX. Share of the spread of the 1-day return and of the 64-day total that is already
           decided by the 5 known days (the rest comes from the random draws).
  check 5  TEN SILENT DAYS. Let the generator run 10 days after the 5 known days, throw them away, and read tomorrow's
           line off the next day it writes. No retraining. Scored like check 1. Checks 4 and 6 are repeated with it.
  check 6  REALISM. The three scores of the public code on 69-day paths (return autocorrelation, cross-market
           correlation, expected shortfall), on training and test years.

SETTINGS (fixed before any of the generators was scored)
  tau 5% and 95%; 1,000 futures per day; days of the path 1, 2, 3, 5, 10, 20; 10 silent days;
  intervals from a moving-block bootstrap over days (blocks of 20 days, 2,000 draws);
  check 4: every training day, 96 runs of 64 days each (earlier 400 days; raised before the
  generators were scored, because repeated draws of 400 days differed by up to 0.1 for the same generator);
  check 3: the memories of 400 of these days, chosen at random (seed 5); check 6: 5 repetitions.

HOW THE NUMBERS WILL BE READ (written before the new generators were scored)
  R1  "The first day lies outside the band" for a market if the breaks of day 1 on TEST years lie outside 3.5% to 6.5% in every seed.
  R2  "The difference sits at the start" for a market if, in every seed, day 1 is outside 3.5% to 6.5% and day 10 and
      day 20 are inside, on TRAINING years (where the lines of a good generator must be right by construction).
  R3  "Ten silent days bring the count into the band" for a market if the breaks on training years are inside 3.5% to 6.5% in every seed.
  R4  "The generator carries usable information about tomorrow" for a market if its place on the scale on test years
      is above 30% in every seed (as trained, and separately with 10 silent days). Only read where the scale exists,
      that is, where GARCH is better than replayed history beyond the bootstrap interval.
  Anything else is reported as it is: which markets, which seeds. A data set where a statement does not hold is
  reported as plainly as one where it holds.
"""
import argparse, json, os, re, sys, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import jt_common as jc
import risk_tools as rt
import baselines as bl

NC, NG = jc.N_COND, jc.N_GEN
TAUS = bl.TAUS
DAYS = [1, 2, 3, 5, 10, 20]                       # day of the generated path (checks 1 and 2)
SILENT = 10                                       # silent days (check 5)
POS = sorted(set(DAYS) | {SILENT + 1})            # positions read from one set of futures
MEM_DAYS = [0, 1, 2, 3, 5, 10, 20, 40, 64]        # 0 = the starting memory, t = the memory after generated day t
LO, HI = 3.5, 6.5                                 # band for "the count is right" (5% expected)


def breaks(y, q, tau):
    return (y < q) if tau < 0.5 else (y > q)


@torch.no_grad()
def path_lines(g, Z, origins, mean, scale, M, dev, gpu_paths=100_000):
    """M futures of max(POS) days for every origin. Returns the lines Q [tau, origin, position, market] and, per origin,
    position and market, the middle C and the width W (mean and standard deviation of the futures), in return units."""
    d = Z.size(1)
    per = max(1, min((gpu_paths if dev == "cuda" else 25_000) // M, 8_000_000 // (M * len(POS) * d)))    # days handled at once
    pos = torch.tensor([p - 1 for p in POS], device=dev)
    taus = torch.tensor(TAUS, device=dev, dtype=torch.float32)
    sc, mu = torch.tensor(scale, dtype=torch.float32, device=dev), torch.tensor(mean, dtype=torch.float32, device=dev)
    Q, C, W = [], [], []
    for i in range(0, len(origins), per):
        oo = origins[i:i + per]
        ctx = torch.stack([Z[o - NC:o] for o in oo]).to(dev)
        x = g(ctx.repeat_interleave(M, dim=0), n_steps=max(POS))[:, NC:].index_select(1, pos)
        x = x.reshape(len(oo), M, len(POS), d) * sc + mu
        Q.append(torch.quantile(x, taus, dim=1).cpu()); C.append(x.mean(1).cpu()); W.append(x.std(1).cpu())
    return torch.cat(Q, 1).numpy(), torch.cat(C).numpy(), torch.cat(W).numpy()


def line_row(y, q, tau, L0, L1, scale_ok):
    """Scores of one line against the outcomes y. L0, L1: quantile scores of the 0% and the 100% reference on the same days."""
    ok = np.isfinite(y) & np.isfinite(q)
    y, q, L0, L1 = y[ok], q[ok], L0[ok], L1[ok]
    Lm = rt.pinball(y, q, tau); hits = breaks(y, q, tau)
    row = dict(n=int(ok.sum()), breaks_pct=100 * hits.mean(), count_p=rt.kupiec_p(hits, min(tau, 1 - tau)),
               qs_bp=1e4 * Lm.mean(), better_than_history_pct=100 * rt.skill_vs(L0, Lm))
    lo, hi = rt.block_bootstrap(rt.skill_vs, [L0, Lm])
    row.update(better_lo=100 * lo, better_hi=100 * hi)
    if scale_ok:
        lo, hi = rt.block_bootstrap(rt.skill, [L0, Lm, L1])
        row.update(place_pct=100 * rt.skill(L0, Lm, L1), place_lo=100 * lo, place_hi=100 * hi)
    else:
        row.update(place_pct=np.nan, place_lo=np.nan, place_hi=np.nan)
    return row


@torch.no_grad()
def memory_and_shares(g, Z, o_tr, scale, dev, rng_seed=5, n_mem=400, runs=96, gpu_paths=100_000):
    """Checks 3 and 4 from the same runs: 96 runs of 64 days from EVERY scored training day (check 4);
    the memories of 400 of these days, chosen at random, are kept for check 3."""
    keep_mem = np.zeros(len(o_tr), bool)
    keep_mem[np.random.default_rng(rng_seed).permutation(len(o_tr))[:n_mem]] = True
    sc = torch.tensor(scale, dtype=torch.float32)
    d1, d64, mem = [], [], []
    chunk = max(1, min(100, gpu_paths // (10 * runs))) if dev == "cuda" else 25
    for i in range(0, len(o_tr), chunk):
        ctx = torch.stack([Z[o - NC:o] for o in o_tr[i:i + chunk]]).to(dev)
        out = jc.run(g, ctx.repeat_interleave(runs, dim=0), NG)
        x = (out["x"].cpu() * sc).view(-1, runs, NG, sc.numel())
        d1.append(x[:, :, 0]); d64.append(x.sum(2))
        km = torch.tensor(keep_mem[i:i + chunk])
        if km.any():
            h = torch.cat([out["h0"][:, None], out["h"]], 1)[:, MEM_DAYS].cpu()
            mem.append(h.view(-1, runs, len(MEM_DAYS), h.size(-1))[km])
    d1, d64, mem = torch.cat(d1), torch.cat(d64), torch.cat(mem)            # [day, runs, market], ..., [day, runs, path day, H]

    def share(c):                                                           # c [day, runs]: share of the spread that lies between days
        within = c.var(1).mean(); between = (c.mean(1).var() - within / runs).clamp_min(0)
        return float(between / (between + within))

    shares = [(m, share(d1[:, :, m]), share(d64[:, :, m])) for m in range(d1.size(-1))]
    ref = mem[:, :, MEM_DAYS.index(40)].reshape(-1, mem.size(-1))
    mu = ref.mean(0); icov = torch.linalg.inv(torch.cov(ref.T) + 1e-6 * torch.eye(ref.size(1)))
    rows = []
    for j, t in enumerate(MEM_DAYS):
        h = mem[:, :, j]
        within = h.var(1).mean(0); between = (h.mean(1).var(0) - within / runs).clamp_min(0)
        dlt = h.reshape(-1, h.size(-1)) - mu
        rows.append(dict(day=t, fixed_by_5_days=float(between.sum() / (between + within).sum()),
                         distance_to_day40=float(((dlt @ icov) * dlt).sum(1).mean() / h.size(-1))))
    return shares, rows


@torch.no_grad()
def realism(g, Zp, dev, compute_metrics, reps=5):
    """The public code's three scores on joined 69-day paths, one continuation per real path, generator's own units."""
    w, _ = jc.complete_windows(Zp.numpy(), NC + NG)
    w = torch.tensor(w); acc = {}
    for _ in range(reps):
        fake = torch.cat([g(w[i:i + 4096, :NC].to(dev), n_steps=NG).cpu() for i in range(0, len(w), 4096)])
        for k, v in compute_metrics(x_real=w, x_fake=fake).items():
            acc.setdefault(k, []).append(float(v))
    return dict(acf=float(np.mean(acc["acf_diff"])), ccf=float(np.mean(acc["cross_corr_diff"])), es=float(np.mean(acc["rel_es_diff"])), paths=len(w))


def run(returns_csv, ckpt_glob, out_dir=None, repo=None, futures=1000, every=1, device="auto", train_end="2016-12-31", seed=0, net_seeds=5,
        gpu_paths=100_000):
    name = bl.dataset_name(returns_csv)
    out_dir = out_dir or os.path.join(ROOT, "results", name); os.makedirs(out_dir, exist_ok=True)
    repo = repo or os.path.join(ROOT, "third_party", "sock")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    dates, names, R, ntr, origins = bl.load_dataset(returns_csv, train_end)
    ref_file = os.path.join(out_dir, "reference_lines.npz")
    if os.path.exists(ref_file):
        z = np.load(ref_file)
        if len(z["origins"]) != len(origins) or list(z["markets"]) != names:
            os.remove(ref_file)
    if not os.path.exists(ref_file):
        bl.run(returns_csv, out_dir, train_end, net_seeds)
    ref = np.load(ref_file)["lines"].astype(float)                          # [method, market, tau, origin]
    keep = np.zeros(len(origins), bool)
    for part in (np.where(origins < ntr)[0], np.where(origins >= ntr)[0]):
        keep[part[::every]] = True
    origins, ref = origins[keep], ref[..., keep]
    is_test = origins >= ntr
    y1 = R[origins]                                                         # tomorrow's real returns [origin, market]
    periods = {"training": ~is_test, "test": is_test}
    print(f"{name}: markets {names}; scored days: training {int((~is_test).sum())}, test {int(is_test.sum())} "
          f"({dates[origins[is_test][0]].date()} to {dates[origins[is_test][-1]].date()}); {futures} futures per day; device {dev}", flush=True)
    jc.add_repo(repo)
    from sock.eval.metrics import compute_metrics

    # ---- reference methods, and whether the scale (history = 0%, GARCH = 100%) exists for each market, tau and period
    i0, i1 = bl.METHODS.index("hist0"), bl.METHODS.index("garch")
    tom, scale_ok, L01 = [], {}, {}
    for m, mk in enumerate(names):
        for k, tau in enumerate(TAUS):
            for per, sel in periods.items():
                y = y1[sel, m]
                L0, L1 = rt.pinball(y, ref[i0, m, k, sel], tau), rt.pinball(y, ref[i1, m, k, sel], tau)
                okd = np.isfinite(L0) & np.isfinite(L1)
                lo, _ = rt.block_bootstrap(lambda a, b: a.mean() - b.mean(), [L0[okd], L1[okd]])
                scale_ok[m, k, per] = bool(lo > 0); L01[m, k, per] = (L0, L1)
                for i, meth in enumerate(bl.METHODS):
                    tom.append(dict(dataset=name, market=mk, tau=tau, period=per, method=bl.LABELS[meth], kind="reference", seed=np.nan,
                                    silent_days=0, scale_exists=scale_ok[m, k, per], **line_row(y, ref[i, m, k, sel], tau, L0, L1, scale_ok[m, k, per])))

    files = jc.ckpts(ckpt_glob)
    byday, memory, shares, real, lines_out, gens = [], [], [], [], [], []
    t00 = time.time()
    for fi, f in enumerate(files):
        gen = os.path.basename(os.path.dirname(f))
        sd = re.search(r"seed_?(\d+)", gen); sd = int(sd.group(1)) if sd else fi
        g, mean, scale, cfg = jc.load_gen(repo, f, device=dev)
        if len(mean) != len(names):
            raise SystemExit(f"{gen} was trained on {len(mean)} markets, the data file has {len(names)}")
        tr_sd = np.nanstd(R[:ntr], axis=0)
        if np.abs(tr_sd / scale - 1).max() > 0.02:
            print(f"   NOTE {gen}: the scale saved with the generator differs from this data file by up to "
                  f"{100 * np.abs(tr_sd / scale - 1).max():.1f}% (was it trained on another download?)", flush=True)
        Z = torch.tensor((R - mean) / scale, dtype=torch.float32)
        torch.manual_seed(97 + seed + fi)
        g.settle = 0
        Q, C, W = path_lines(g, Z, origins, mean, scale, futures, dev, gpu_paths)   # Q [tau, origin, position, market]
        lines_out.append(Q[:, :, [POS.index(1), POS.index(SILENT + 1)]].astype(np.float32)); gens.append(gen)
        for m, mk in enumerate(names):
            for k, tau in enumerate(TAUS):
                for per, sel in periods.items():
                    L0, L1 = L01[m, k, per]
                    for silent, p in ((0, 1), (SILENT, SILENT + 1)):         # checks 1 and 5: against TOMORROW's return
                        c = POS.index(p)
                        row = line_row(y1[sel, m], Q[k, sel, c, m], tau, L0, L1, scale_ok[m, k, per])
                        tom.append(dict(dataset=name, market=mk, tau=tau, period=per, method="SOCK" if silent == 0 else f"SOCK, {SILENT} silent days",
                                        kind="generator", seed=sd, silent_days=silent, scale_exists=scale_ok[m, k, per], **row,
                                        width_pct=100 * W[sel, c, m].mean(), middle_moves_pct=100 * C[sel, c, m].std()))
                    for j in DAYS:                                           # check 2: day j of the path against the return of that day
                        c = POS.index(j); tgt = origins + j - 1
                        ok = sel & (tgt < (ntr if per == "training" else len(R)))
                        yj = R[tgt[ok], m]; fin = np.isfinite(yj)
                        hits = breaks(yj[fin], Q[k, ok, c, m][fin], tau)
                        byday.append(dict(dataset=name, market=mk, tau=tau, period=per, gen=gen, seed=sd, day=j, n=int(fin.sum()),
                                          breaks_pct=100 * hits.mean(), count_p=rt.kupiec_p(hits, min(tau, 1 - tau)),
                                          width_pct=100 * W[ok, c, m].mean(), middle_moves_pct=100 * C[ok, c, m].std()))
        o_tr = origins[~is_test]
        for silent in (0, SILENT):                                           # checks 3, 4 and 6, as trained and with silent days
            g.settle = silent
            sh, mem = memory_and_shares(g, Z, o_tr, scale, dev, gpu_paths=gpu_paths)
            for m, s1, s64 in sh:
                shares.append(dict(dataset=name, gen=gen, seed=sd, silent_days=silent, market=names[m], fixed_share_1day=s1, fixed_share_64days=s64))
            for row in (mem if silent == 0 else mem[:1]):                    # with silent days only the starting memory is of interest
                memory.append(dict(dataset=name, gen=gen, seed=sd, silent_days=silent, **row))
            for per, (a, b) in (("training", (0, ntr)), ("test", (ntr, len(R)))):
                real.append(dict(dataset=name, gen=gen, seed=sd, silent_days=silent, period=per, **realism(g, Z[a:b], dev, compute_metrics)))
        g.settle = 0
        print(f"   {gen} scored (total {time.time() - t00:.0f} s)", flush=True)
        for nm, rows in (("tomorrow", tom), ("by_day", byday), ("memory", memory), ("fixed_share", shares), ("realism", real)):
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{nm}.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "sock_lines.npz"), lines=np.stack(lines_out), gens=np.array(gens), markets=np.array(names),
                        taus=np.array(TAUS), read_from_day=np.array([1, SILENT + 1]), origins=origins, is_test=is_test,
                        dates=np.array([str(d.date()) for d in dates[origins]]), y=y1, reference=ref.astype(np.float32), methods=np.array(bl.METHODS))
    json.dump(dict(dataset=name, markets=names, futures=futures, every=every, days=DAYS, silent_days=SILENT, generators=gens,
                   scored_training_days=int((~is_test).sum()), scored_test_days=int(is_test.sum()),
                   first_test_day=str(dates[origins[is_test][0]].date()), last_test_day=str(dates[origins[is_test][-1]].date())),
              open(os.path.join(out_dir, "scoring_info.json"), "w"), indent=1)
    txt = summary(out_dir)
    open(os.path.join(out_dir, "summary.txt"), "w").write(txt + "\n")
    print(txt, flush=True)
    return out_dir


def summary(out_dir):
    """A plain-text reading of the tables, with the statements R1 to R4 of the header."""
    T, B = pd.read_csv(os.path.join(out_dir, "tomorrow.csv")), pd.read_csv(os.path.join(out_dir, "by_day.csv"))
    S, M, E = (pd.read_csv(os.path.join(out_dir, f"{n}.csv")) for n in ("fixed_share", "memory", "realism"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    lowt, inside = T[T.tau < 0.5], lambda v: (v >= LO) & (v <= HI)
    out = [f"DATA SET {T.dataset.iloc[0]}: lower line (5%)"]
    for mk in T.market.unique():
        t = lowt[lowt.market == mk]
        out.append(f"\n--- {mk} ---")
        a = t[(t.period == "test")].groupby(["method", "kind"], sort=False).agg(seeds=("n", "size"), breaks_min=("breaks_pct", "min"), breaks_max=("breaks_pct", "max"),
                                                                              qs_bp=("qs_bp", "mean"), better_than_history_pct=("better_than_history_pct", "mean"),
                                                                              place_min=("place_pct", "min"), place_max=("place_pct", "max")).round(2)
        out.append("check 1 and 5, test years (breaks: 5 is right; place: 0 = replayed history, 100 = GARCH)")
        out.append(a.reset_index().drop(columns="kind").to_string(index=False))
        b = B[(B.market == mk) & (B.tau < 0.5)]
        for per in ("training", "test"):
            out.append(f"check 2, breaks in % by day of the path, {per} years")
            out.append(b[b.period == per].pivot(index="gen", columns="day", values="breaks_pct").round(1).to_string())
        g = t[t.kind == "generator"]
        d1te = g[(g.silent_days == 0) & (g.period == "test")].breaks_pct
        btr = b[b.period == "training"].pivot(index="gen", columns="day", values="breaks_pct")
        s_tr = g[(g.silent_days > 0) & (g.period == "training")].breaks_pct
        scale_te = bool(t[t.period == "test"].scale_exists.iloc[0])
        out.append(f"R1 the first day lies outside the band (test years, every seed outside {LO} to {HI}%): {'YES' if (~inside(d1te)).all() else 'NO'}  [{', '.join(f'{v:.1f}' for v in d1te)}]")
        out.append(f"R2 the difference sits at the start (training years: day 1 outside, day 10 and 20 inside, every seed): "
                   f"{'YES' if ((~inside(btr[1])) & inside(btr[10]) & inside(btr[20])).all() else 'NO'}")
        out.append(f"R3 ten silent days bring the count into the band (training years, every seed inside): {'YES' if inside(s_tr).all() else 'NO'}  [{', '.join(f'{v:.1f}' for v in s_tr)}]")
        if scale_te:
            for sil, lab in ((0, "as trained"), (SILENT, f"with {SILENT} silent days")):
                p = g[(g.silent_days == sil) & (g.period == "test")].place_pct
                out.append(f"R4 usable information about tomorrow, {lab} (place above 30% in every seed): {'YES' if (p > 30).all() else 'NO'}  [{', '.join(f'{v:.0f}' for v in p)}]")
        else:
            out.append("R4 not read: GARCH is not clearly better than replayed history for this market on the test years, so the scale does not exist")
    out.append("\n--- the generators themselves ---")
    out.append("check 3, the memory by day (as trained): share fixed by the 5 known days / distance to the memories of day 40")
    m0 = M[M.silent_days == 0]
    out.append((m0.pivot(index="gen", columns="day", values="fixed_by_5_days").round(2).astype(str) + " / " +
                m0.pivot(index="gen", columns="day", values="distance_to_day40").round(1).astype(str)).to_string())
    out.append("check 4, share of the spread fixed by the 5 known days (1-day return / 64-day total)")
    S["both"] = S.fixed_share_1day.round(2).astype(str) + " / " + S.fixed_share_64days.round(2).astype(str)
    out.append(S.pivot_table(index=["gen", "silent_days"], columns="market", values="both", aggfunc="first").to_string())
    out.append("check 6, realism scores of the public code (smaller is better)")
    out.append(E.round(4).drop(columns=["dataset", "seed"]).to_string(index=False))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--returns", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--repo", default=None); ap.add_argument("--futures", type=int, default=1000)
    ap.add_argument("--every", type=int, default=1, help="for quick tests: score only every k-th day")
    ap.add_argument("--device", default="auto"); ap.add_argument("--train-end", default="2016-12-31")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--net-seeds", type=int, default=5)
    ap.add_argument("--gpu-paths", type=int, default=100_000, help="futures handled at once on a GPU; smaller = less GPU memory")
    a = ap.parse_args()
    run(a.returns, a.ckpt, a.out, a.repo, a.futures, a.every, a.device, a.train_end, a.seed, a.net_seeds, a.gpu_paths)
