"""Reference methods for tomorrow's loss line, for every market of one data set. No generator is involved.

  python src/baselines.py --returns data/idx_returns.csv            # writes results/idx/reference_lines.npz and reference_fits.json

Every method is FROZEN: all of its numbers are estimated on the training years (up to --train-end) and never updated.
A method still sees each new day's return through its own state, as a generator sees its last 5 days.

  hist0     replayed history, training years: the tau-point of all training returns. One fixed line.      [0% on the scale]
  hist250   replayed history, last 250 days: the tau-point of the 250 returns before the day (the common bank method).
  garch     GARCH(1,1) with constant mean, fitted on the training years; tomorrow's line = mean + volatility of the day
            times the tau-point of the training years' standardised returns (filtered historical simulation).  [100% on the scale]
  caviar    asymmetric-slope CAViaR of Engle and Manganelli (2004): the line itself follows a rule
            line[t] = b0 + b1*line[t-1] + b2*max(r[t-1],0) + b3*max(-r[t-1],0); the four numbers minimise the quantile
            score on the training years.
  lin5      linear quantile regression on what the generator is shown: size and sign of each of the last 5 days of
            every market of the set (in the generator's units).
  net5      small quantile network (2 hidden layers of 32 units) on the last 5 days of every market; mean of 5 seeds.

SETTINGS (fixed before any of the generators was scored)
  tau = 5% (lower line) and 95% (upper line); training years end 2016-12-31; 5 known days;
  CAViaR: 20,000 random starting points, the best 10 polished, first line = tau-point of the first 300 returns;
  network: learning rate 0.005, weight decay 0.001, at most 3,000 rounds, the last 20% of the training years choose
  the number of rounds, 5 seeds.

The day-by-day lines are saved, so every table of the report can be recomputed from them.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import risk_tools as rt

N_COND = 5
TAUS = (0.05, 0.95)
METHODS = ["hist0", "hist250", "garch", "caviar", "lin5", "net5"]
LABELS = {"hist0": "replayed history, training years", "hist250": "replayed history, last 250 days", "garch": "GARCH",
          "caviar": "CAViaR", "lin5": "linear model on the 5 days", "net5": "small network on the 5 days"}


def dataset_name(returns_csv):
    return os.path.basename(returns_csv).replace("_returns.csv", "").replace(".csv", "")


def load_dataset(returns_csv, train_end="2016-12-31", columns=None):
    """Returns (dates, names, R [days, markets], ntr, origins). An origin o is a day whose 5 days before are complete
    for every market: day o is 'tomorrow', rows o-5..o-1 are the 5 known days."""
    df = pd.read_csv(returns_csv, parse_dates=[0], index_col=0)
    names = columns or list(df.select_dtypes("number").columns)
    R = df[names].values.astype(float)
    ntr = int((df.index <= train_end).sum())
    fin = np.isfinite(R).all(axis=1)
    run = np.zeros(len(R), int); c = 0
    for i, v in enumerate(fin):
        c = c + 1 if v else 0; run[i] = c
    origins = np.array([o for o in range(N_COND, len(R)) if run[o - 1] >= N_COND])
    return df.index, names, R, ntr, origins


def standardise(R, ntr):
    """The generator's units: every market minus its training mean, divided by its training standard deviation."""
    tr = R[:ntr]
    mean, scale = np.nanmean(tr, axis=0), np.nanstd(tr, axis=0)
    return (R - mean) / scale, mean, scale


def garch_state(x, p, s2_init):
    """Variance of day t given x[:t]. A missing return moves the variance one step towards its long-run level."""
    s2 = np.empty(len(x) + 1); s2[0] = s2_init
    for t in range(len(x)):
        e2 = s2[t] if np.isnan(x[t]) else (x[t] - p["mu"]) ** 2
        s2[t + 1] = p["omega"] + p["alpha"] * e2 + p["beta"] * s2[t]
    return s2


def hist_rolling(x, origins, tau, window=250):
    """tau-point of the last `window` available returns before each origin (NaN until that many exist)."""
    out = np.full(len(origins), np.nan)
    ok = np.isfinite(x); pos = np.cumsum(ok)                    # number of available returns up to and including each day
    vals = x[ok]
    for i, o in enumerate(origins):
        k = pos[o - 1]                                          # available returns strictly before day o
        if k >= window:
            out[i] = np.quantile(vals[k - window:k], tau)
    return out


def same_days_features(Z, origins, signed_and_size):
    """What the generator is shown: the last 5 days of every market, in its units. One row per origin."""
    back = np.arange(-N_COND, 0)
    f = Z[np.asarray(origins)[:, None] + back[None, :]].reshape(len(origins), -1)
    return np.column_stack([np.ones(len(f)), np.abs(f), f]) if signed_and_size else f


def reference_lines(R, ntr, origins, taus=TAUS, net_seeds=5, verbose=True):
    """lines[method, market, tau, origin] and a dict with the fitted numbers."""
    n_m = R.shape[1]
    Z, mean, scale = standardise(R, ntr)
    lines = np.full((len(METHODS), n_m, len(taus), len(origins)), np.nan)
    fits = {}
    o_tr = origins[origins < ntr]
    X_lin_tr, X_lin = same_days_features(Z, o_tr, True), same_days_features(Z, origins, True)
    X_net_tr, X_net = same_days_features(Z, o_tr, False), same_days_features(Z, origins, False)
    for m in range(n_m):
        x = R[:, m]; xtr = x[:ntr]; xtr_ok = xtr[np.isfinite(xtr)]; t0 = time.time()
        p = rt.fit_garch(xtr_ok)
        s2 = garch_state(x, p, float(xtr_ok.var()))
        ztr = (xtr - p["mu"]) / np.sqrt(s2[:ntr]); ztr = ztr[np.isfinite(ztr)]
        fits[m] = dict(garch=p)
        y_tr = x[o_tr]; ok_tr = np.isfinite(y_tr)
        for k, tau in enumerate(taus):
            lines[0, m, k] = np.quantile(xtr_ok, tau)
            lines[1, m, k] = hist_rolling(x, origins, tau)
            lines[2, m, k] = (p["mu"] + np.sqrt(s2[:len(x)]) * np.quantile(ztr, tau))[origins]
            cf = rt.caviar_fit(xtr_ok, tau)
            lines[3, m, k] = rt.caviar_lines(x, cf)[origins]
            lines[4, m, k] = rt.qr_fit_predict(X_lin_tr[ok_tr], y_tr[ok_tr], X_lin, tau)
            if net_seeds > 0:
                pr, ep = rt.qnn_fit_predict(X_net_tr[ok_tr], y_tr[ok_tr], X_net, tau, seeds=net_seeds)
                lines[5, m, k] = pr.mean(0)
                fits[m][f"net5_rounds_tau{tau}"] = [int(e) for e in ep]
            fits[m][f"caviar_tau{tau}"] = {kk: vv for kk, vv in cf.items() if kk != "polished_scores"}
        if verbose:
            print(f"   market {m}: reference methods fitted in {time.time() - t0:.0f} s", flush=True)
    return lines, fits, mean, scale


def run(returns_csv, out_dir=None, train_end="2016-12-31", net_seeds=5, columns=None):
    name = dataset_name(returns_csv)
    out_dir = out_dir or os.path.join(ROOT, "results", name); os.makedirs(out_dir, exist_ok=True)
    dates, names, R, ntr, origins = load_dataset(returns_csv, train_end, columns)
    print(f"{name}: {len(R)} days, {len(names)} markets {names}; training days {ntr}; "
          f"scored days: training {int((origins < ntr).sum())}, test {int((origins >= ntr).sum())}", flush=True)
    lines, fits, mean, scale = reference_lines(R, ntr, origins, net_seeds=net_seeds)
    np.savez_compressed(os.path.join(out_dir, "reference_lines.npz"), lines=lines.astype(np.float32), methods=np.array(METHODS),
                        markets=np.array(names), taus=np.array(TAUS), origins=origins, is_test=(origins >= ntr),
                        dates=np.array([str(d.date()) for d in dates[origins]]), y=R[origins].astype(np.float64))
    json.dump(dict(dataset=name, markets=names, train_end=train_end, training_days=int(ntr), mean=mean.tolist(), scale=scale.tolist(),
                   fits={names[m]: v for m, v in fits.items()}), open(os.path.join(out_dir, "reference_fits.json"), "w"), indent=1)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--returns", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--train-end", default="2016-12-31"); ap.add_argument("--net-seeds", type=int, default=5)
    ap.add_argument("--columns", nargs="+", default=None)
    a = ap.parse_args()
    t0 = time.time()
    out = run(a.returns, a.out, a.train_end, a.net_seeds, a.columns)
    z = np.load(os.path.join(out, "reference_lines.npz"))
    y, L, te = z["y"], z["lines"], z["is_test"]
    print(f"\ntest years, lower line (tau 5%): breaks in % (5 is right) and quantile score in basis points")
    for m, mk in enumerate(z["markets"]):
        ok = te & np.isfinite(y[:, m])
        row = [f"{LABELS[meth]}: {100 * np.mean(y[ok, m] < L[i, m, 0, ok]):.1f}% / {1e4 * rt.pinball(y[ok, m], L[i, m, 0, ok], 0.05).mean():.2f}"
               for i, meth in enumerate(METHODS)]
        print(f"   {mk}: " + "; ".join(row))
    print(f"done in {time.time() - t0:.0f} s: {out}")
