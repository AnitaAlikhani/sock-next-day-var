"""Scoring rules and reference methods for tomorrow's loss line.

Words used in this project
--------------------------
loss line        the level that tomorrow's return should fall below only on a share tau of days (tau = 5%).
                 In risk management this is the Value-at-Risk forecast, in statistics a quantile forecast.
break            a day on which the return falls below the line (for the upper line, tau = 95%: above it).
quantile score   the pinball loss, the standard score for a quantile forecast. Smaller is better.
frozen           every number of a method is estimated on the training years only and never updated.
                 A method still sees each new day's return through its own state (the GARCH variance,
                 the CAViaR line of the day before), just as a generator sees its last 5 days.

Conventions: r is a 1-D array of daily log returns in time order. The line for day t uses only r[:t].
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------- scoring
def pinball(y, q, tau):
    """Quantile (pinball) loss per observation. FPP3's 'quantile score' is 2x this."""
    u = np.asarray(y, float) - np.asarray(q, float)
    return np.where(u >= 0, tau * u, (tau - 1.0) * u)


def kupiec_p(hits, tau):
    """Count test (Kupiec): is the share of breaks equal to tau? Returns p-value."""
    hits = np.asarray(hits).astype(int)
    n, x = hits.size, int(hits.sum())
    ll0 = (n - x) * np.log(1 - tau) + x * np.log(tau)
    p = x / n
    ll1 = (0.0 if x in (0, n) else (n - x) * np.log(1 - p) + x * np.log(p))
    return float(1 - stats.chi2.cdf(-2 * (ll0 - ll1), 1))


def christoffersen_p(hits):
    """Bunching test (Christoffersen independence): do breaks follow breaks? Returns p-value."""
    h = np.asarray(hits).astype(int)
    a, b = h[:-1], h[1:]
    n00, n01 = np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))
    n10, n11 = np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))
    if (n01 + n11) == 0 or (n10 + n11) == 0:
        return float("nan")
    p01, p11 = n01 / (n00 + n01), n11 / (n10 + n11)
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def xl(k, q):
        return k * np.log(q) if k > 0 else 0.0

    ll0 = xl(n00 + n10, 1 - p) + xl(n01 + n11, p)
    ll1 = xl(n00, 1 - p01) + xl(n01, p01) + xl(n10, 1 - p11) + xl(n11, p11)
    return float(1 - stats.chi2.cdf(-2 * (ll0 - ll1), 1))


def nw_mean_test(d, lag):
    """Diebold-Mariano style test that mean(d)=0 with a Newey-West variance (allows overlap)."""
    d = np.asarray(d, float)
    n, m = d.size, d.mean()
    e = d - m
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(max(v, 1e-300) / n)
    t = m / se
    return float(m), float(t), float(2 * (1 - stats.norm.cdf(abs(t))))


def skill(L0, Lm, L1):
    """Share of the gap between the 0% anchor (L0) and the 100% anchor (L1) that a method closes."""
    return float((np.mean(L0) - np.mean(Lm)) / (np.mean(L0) - np.mean(L1)))


def block_bootstrap_skill(L0, Lm, L1, block=20, B=2000, seed=0):
    """95% interval for skill() from a moving-block bootstrap over forecast days."""
    rng = np.random.default_rng(seed)
    L0, Lm, L1 = map(np.asarray, (L0, Lm, L1))
    n = L0.size
    nb = int(np.ceil(n / block))
    out = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        den = L0[idx].mean() - L1[idx].mean()
        out[b] = (L0[idx].mean() - Lm[idx].mean()) / den if den != 0 else np.nan
    return tuple(np.nanpercentile(out, [2.5, 97.5]))


# ----------------------------------------------------------------------------- targets
def cum_targets(r, origins, h):
    """Realised h-day sums starting at each origin."""
    c = np.concatenate([[0.0], np.cumsum(r)])
    origins = np.asarray(origins)
    return c[origins + h] - c[origins]


# ----------------------------------------------------------------------------- replayed history
def hs_frozen_q(r_train, h, taus):
    """Replayed history from the training years only: quantiles of all overlapping h-day sums."""
    c = np.concatenate([[0.0], np.cumsum(r_train)])
    sums = c[h:] - c[:-h]
    return np.quantile(sums, taus)


def hs_rolling_q(r, origins, h, taus, window=250):
    """Replayed history from the last `window` days before each origin."""
    c = np.concatenate([[0.0], np.cumsum(r)])
    out = np.empty((len(origins), len(taus)))
    for i, t in enumerate(origins):
        lo = t - window
        sums = c[lo + h:t + 1] - c[lo:t + 1 - h]
        out[i] = np.quantile(sums, taus)
    return out


# ----------------------------------------------------------------------------- GARCH / EWMA with filtered historical simulation
def fit_garch(r_train):
    """GARCH(1,1) with constant mean, normal quasi-likelihood. Returns decimals-scale parameters."""
    from arch import arch_model

    res = arch_model(100 * np.asarray(r_train), mean="Constant", vol="GARCH", p=1, q=1,
                     dist="normal", rescale=False).fit(disp="off")
    p = res.params
    return dict(mu=float(p["mu"]) / 100, omega=float(p["omega"]) / 1e4,
                alpha=float(p["alpha[1]"]), beta=float(p["beta[1]"]))


def garch_filter(r, p, s2_init):
    """s2[t] = variance of day t given r[:t]; length len(r)+1 (last entry: day after the sample)."""
    e2 = (np.asarray(r) - p["mu"]) ** 2
    s2 = np.empty(len(r) + 1)
    s2[0] = s2_init
    for t in range(len(r)):
        s2[t + 1] = p["omega"] + p["alpha"] * e2[t] + p["beta"] * s2[t]
    return s2


def ewma_filter(r, lam, s2_init):
    r2 = np.asarray(r) ** 2
    s2 = np.empty(len(r) + 1)
    s2[0] = s2_init
    for t in range(len(r)):
        s2[t + 1] = lam * s2[t] + (1 - lam) * r2[t]
    return s2


def fhs_quantiles(s2_start, p, z_pool, horizons, taus, M=4000, seed=0, kind="garch", lam=0.94,
                  per_day=False):
    """Filtered historical simulation: simulate M futures per origin by redrawing past
    standardised returns (z_pool), then read quantiles off the futures.

    Returns {h: array (n_origins, len(taus))} for cumulative h-day sums. For h=1 the exact
    quantile is used (no simulation noise). With per_day=True also returns quantiles of the
    single day at each position 1..max(horizons) under key ("day", k).
    """
    rng = np.random.default_rng(seed)
    taus = np.asarray(taus)
    s2_start = np.asarray(s2_start, float)
    n, Hmax = len(s2_start), max(horizons)
    mu = p["mu"] if kind == "garch" else 0.0
    out = {h: np.empty((n, len(taus))) for h in horizons}
    if per_day:
        out.update({("day", k): np.empty((n, len(taus))) for k in range(1, Hmax + 1)})
    zq = np.quantile(z_pool, taus)
    if Hmax > 1 or per_day:
        for chunk in np.array_split(np.arange(n), max(1, n // 200)):
            s2 = np.repeat(s2_start[chunk][:, None], M, axis=1)
            cum = np.zeros_like(s2)
            for k in range(1, Hmax + 1):
                e = np.sqrt(s2) * rng.choice(z_pool, size=s2.shape)
                cum += mu + e
                s2 = (p["omega"] + p["alpha"] * e ** 2 + p["beta"] * s2) if kind == "garch" \
                    else (lam * s2 + (1 - lam) * e ** 2)
                if k in out:
                    out[k][chunk] = np.quantile(cum, taus, axis=1).T
                if per_day:
                    out[("day", k)][chunk] = np.quantile(mu + e, taus, axis=1).T
    if 1 in out:
        out[1] = mu + np.sqrt(s2_start)[:, None] * zq[None, :]
    return out


# ----------------------------------------------------------------------------- "same information" quantile models
def lookback_features(r, origins, windows=(5,), lags_abs=0, lags_signed=0):
    """Features built only from the days before each origin.
    windows: mean absolute return over the last w days, for each w.
    lags_abs / lags_signed: the last k absolute / signed returns, one column each."""
    r = np.asarray(r)
    a = np.abs(r)
    ca = np.concatenate([[0.0], np.cumsum(a)])
    origins = np.asarray(origins)
    cols = [np.ones(len(origins))]
    for w in windows:
        cols.append((ca[origins] - ca[origins - w]) / w)
    for k in range(1, lags_abs + 1):
        cols.append(a[origins - k])
    for k in range(1, lags_signed + 1):
        cols.append(r[origins - k])
    return np.column_stack(cols)


def qr_fit_predict(Xtr, ytr, Xte, tau):
    """Linear quantile regression (Koenker-Bassett), fitted on training origins only."""
    import warnings
    import statsmodels.api as sm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.QuantReg(ytr, Xtr).fit(q=tau, max_iter=5000)
    return Xte @ np.asarray(m.params)


# ----------------------------------------------------------------------------- skill against replayed history
def skill_vs(L0, Lm):
    """Share (in units of 1) by which a method's mean quantile score is below that of the 0% anchor L0."""
    return float(1.0 - np.mean(Lm) / np.mean(L0))


def block_bootstrap(stat, arrays, block=20, B=2000, seed=0):
    """95% interval of stat(*arrays) from a moving-block bootstrap over forecast days (blocks keep the
    clustering of losses in time). arrays: equally long 1-D arrays, resampled with the same days."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a, float) for a in arrays]
    n = arrays[0].size
    block = max(1, min(block, n))
    nb = int(np.ceil(n / block))
    out = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[b] = stat(*[a[idx] for a in arrays])
    return tuple(np.nanpercentile(out, [2.5, 97.5]))


# ----------------------------------------------------------------------------- CAViaR (Engle and Manganelli, 2004)
def _caviar_path(theta, r, q0):
    """Asymmetric-slope CAViaR line: q[t] = b0 + b1*q[t-1] + b2*max(r[t-1],0) + b3*max(-r[t-1],0), q[0] = q0.
    Returns q with len(r)+1 entries (the last one is the line for the day after the sample).
    A missing return (NaN) leaves the line where it was."""
    from scipy.signal import lfilter
    b0, b1, b2, b3 = theta
    r = np.asarray(r, float)
    if np.isnan(r).any():
        q = np.empty(len(r) + 1); q[0] = q0
        for t in range(len(r)):
            q[t + 1] = q[t] if np.isnan(r[t]) else b0 + b1 * q[t] + b2 * max(r[t], 0.0) + b3 * max(-r[t], 0.0)
        return q
    drivers = b0 + b2 * np.maximum(r, 0.0) + b3 * np.maximum(-r, 0.0)
    q, _ = lfilter([1.0], [1.0, -b1], drivers, zi=[b1 * q0])
    return np.concatenate([[q0], q])


def caviar_fit(r_train, tau, n_random=20000, n_polish=10, seed=0, start_days=300):
    """Fit the asymmetric-slope CAViaR model of Engle and Manganelli (2004) for the tau-quantile on the training
    returns by minimising the quantile score, in their way: many random starting points, the best few polished with
    a simplex search. The line of the first day is the tau-quantile of the first `start_days` returns, as in the paper.
    For tau above 0.5 the mirrored problem is solved (the lower line of -r), so one code path serves both sides.
    Returns a dict with the four numbers (for returns scaled by their training standard deviation), the scale,
    the starting value and the training score."""
    from scipy.optimize import minimize
    r_train = np.asarray(r_train, float)
    r_train = r_train[np.isfinite(r_train)]
    flip = tau > 0.5
    x = -r_train if flip else r_train
    t = 1.0 - tau if flip else tau
    sd = float(x.std())
    z = x / sd
    q0 = float(np.quantile(z[:start_days], t))

    def objective(theta):
        if not (0.0 <= theta[1] < 1.0):
            return 1e6
        q = _caviar_path(theta, z, q0)[:-1]
        return float(pinball(z[1:], q[1:], t).mean())

    rng = np.random.default_rng(seed)
    cand = np.column_stack([rng.uniform(-0.5, 0.2, n_random), rng.uniform(0.0, 0.999, n_random),
                            rng.uniform(-1.0, 1.0, n_random), rng.uniform(-1.5, 0.5, n_random)])
    # all random points at once: one pass over the days
    q = np.full(n_random, q0); loss = np.zeros(n_random)
    for i in range(1, len(z)):
        q = cand[:, 0] + cand[:, 1] * q + cand[:, 2] * max(z[i - 1], 0.0) + cand[:, 3] * max(-z[i - 1], 0.0)
        u = z[i] - q
        loss += np.where(u >= 0, t * u, (t - 1.0) * u)
    best = np.argsort(loss)[:n_polish]
    ends = []
    for i in best:
        th = cand[i]
        for _ in range(3):
            th = minimize(objective, th, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 4000, "maxfev": 4000}).x
        ends.append((objective(th), th))
    ends.sort(key=lambda e: e[0])
    f, th = ends[0]
    return dict(theta=[float(v) for v in th], scale=sd, q0=q0, tau=float(tau), flipped=bool(flip), train_score=f * sd,
                polished_scores=[e[0] * sd for e in ends])


def caviar_lines(r, fit):
    """The CAViaR line for every day of r (entry t uses r[:t] only), in return units. Frozen numbers from caviar_fit."""
    r = np.asarray(r, float)
    x = (-r if fit["flipped"] else r) / fit["scale"]
    q = _caviar_path(fit["theta"], x, fit["q0"])[:-1] * fit["scale"]
    return -q if fit["flipped"] else q


# ----------------------------------------------------------------------------- small quantile network
def qnn_fit_predict(Xtr, ytr, Xte, tau, seeds=5, hidden=32, max_epochs=3000, lr=5e-3, wd=1e-3, patience=150):
    """Small quantile network (2 hidden layers of 32 units) trained with the quantile score on the training years.
    The last 20% of the training years choose the number of training rounds; then it is fitted again on all of them.
    Returns one row of forecasts per seed."""
    import torch
    scale = float(np.std(ytr))
    Xa = torch.tensor(Xtr, dtype=torch.float32); ya = torch.tensor(ytr / scale, dtype=torch.float32)
    Xt = torch.tensor(Xte, dtype=torch.float32)
    nfit = int(0.8 * len(Xa)); q_init = float(np.quantile(ytr / scale, tau))

    def make(seed):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(Xa.shape[1], hidden), torch.nn.SiLU(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 1))
        with torch.no_grad():
            net[-1].weight.mul_(0.1); net[-1].bias.fill_(q_init)
        return net, torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)

    def loss_fn(net, X, y):
        u = y - net(X).squeeze(-1)
        return torch.where(u >= 0, tau * u, (tau - 1) * u).mean()

    preds, epochs = [], []
    for seed in range(seeds):
        net, opt = make(seed); best, best_ep, bad = np.inf, 0, 0
        for ep in range(1, max_epochs + 1):
            opt.zero_grad(); loss_fn(net, Xa[:nfit], ya[:nfit]).backward(); opt.step()
            with torch.no_grad():
                v = loss_fn(net, Xa[nfit:], ya[nfit:]).item()
            if v < best - 1e-6:
                best, best_ep, bad = v, ep, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        net, opt = make(seed)
        for _ in range(max(best_ep, 1)):
            opt.zero_grad(); loss_fn(net, Xa, ya).backward(); opt.step()
        with torch.no_grad():
            preds.append(net(Xt).squeeze(-1).numpy() * scale)
        epochs.append(best_ep)
    return np.array(preds), epochs
