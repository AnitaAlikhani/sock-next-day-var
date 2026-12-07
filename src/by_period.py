"""Tomorrow's line by PERIOD, from the saved day-by-day lines. Nothing is generated and nothing is trained.

  python src/by_period.py results/idx results/fi          # one or more results folders
  (writes by_period.csv into each folder)

WHY
  Changed versions of the training are compared. So that the version is not picked on the same
  days it is judged on, the test years are cut in two:

      choosing years   2017 and 2018      every choice between versions is made here
      judging years    2019 to 2024       looked at once, at the end, for the version that was chosen

  The training years (2009 to 2016) and the whole test period (2017 to 2024) are reported next to them.

WHAT IS COMPUTED
  For every market, both lines (5% and 95%) and every period: share of breaks, quantile score in basis points and
  "better than history" (1 - quantile score / quantile score of replayed history of the training years), for the six
  reference methods and for every generator, as trained and with 10 silent days.
  Input: sock_lines.npz of a results folder (written by score.py). It holds the lines of every day.
"""
import os, sys

import numpy as np
import pandas as pd

CHOOSE = ("2017-01-01", "2018-12-31")
JUDGE = ("2019-01-01", "2024-12-31")
LABELS = {"hist0": "replayed history, training years", "hist250": "replayed history, last 250 days", "garch": "GARCH", "caviar": "CAViaR",
          "lin5": "linear model on the 5 days", "net5": "small network on the 5 days"}


def quantile_score_bp(y, q, tau):
    return 1e4 * float(np.mean((tau - (y < q)) * (y - q)))


def breaks_pct(y, q, tau):
    return 100 * float(np.mean((y < q) if tau < 0.5 else (y > q)))


def period_masks(dates, is_test):
    d = np.asarray([str(x) for x in dates])
    return {"training": ~is_test, "choosing 2017-2018": is_test & (d >= CHOOSE[0]) & (d <= CHOOSE[1]),
            "judging 2019-2024": is_test & (d >= JUDGE[0]) & (d <= JUDGE[1]), "test": is_test}


def run(folder):
    z = np.load(os.path.join(folder, "sock_lines.npz"), allow_pickle=False)
    markets = [str(m) for m in z["markets"]]; methods = [str(m) for m in z["methods"]]; gens = [str(g) for g in z["gens"]]
    y, masks = z["y"], period_masks(z["dates"], z["is_test"])
    name = os.path.basename(os.path.normpath(folder))
    rows = []
    for mi, m in enumerate(markets):
        for ki, tau in enumerate(z["taus"]):
            for per, sel in masks.items():
                yy = y[sel, mi]; ok = np.isfinite(yy)
                if ok.sum() == 0:
                    continue
                q0 = z["reference"][methods.index("hist0"), mi, ki, sel]
                def row(method, kind, q, gen="", silent=0):
                    k = ok & np.isfinite(q)                       # a method without a line on some days (first 250 days) is scored on its own days
                    if k.sum() == 0:
                        return None
                    L, L0 = quantile_score_bp(yy[k], q[k], tau), quantile_score_bp(yy[k], q0[k], tau)
                    return dict(folder=name, market=m, tau=float(tau), period=per, method=method, kind=kind, gen=gen, silent_days=silent, n=int(k.sum()),
                                breaks_pct=breaks_pct(yy[k], q[k], tau), qs_bp=L, better_than_history_pct=100 * (1 - L / L0))
                for ri, r in enumerate(methods):
                    rows.append(row(LABELS.get(r, r), "reference", z["reference"][ri, mi, ki, sel]))
                for gi, g in enumerate(gens):
                    rows.append(row("SOCK", "generator", z["lines"][gi, ki, sel, 0, mi], g, 0))
                    rows.append(row("SOCK, 10 silent days", "generator", z["lines"][gi, ki, sel, 1, mi], g, int(z["read_from_day"][1]) - 1))
    df = pd.DataFrame([r for r in rows if r is not None])
    df.to_csv(os.path.join(folder, "by_period.csv"), index=False)
    return df


def pooled(df, tau=0.05):
    """Average over the markets of 'better than history', per period and method (generators: per generator)."""
    d = df[np.isclose(df.tau, tau)].copy()
    d["who"] = np.where(d.kind == "generator", d.gen + " | " + d.method, d.method)
    return d.pivot_table(index="who", columns="period", values="better_than_history_pct", aggfunc="mean", sort=False)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    for folder in sys.argv[1:]:
        df = run(folder)
        cols = [c for c in ["training", "choosing 2017-2018", "judging 2019-2024", "test"] if c in df.period.unique()]
        print(f"\n{folder}: lower line (5%), better than replayed history in %, average over the markets")
        print(pooled(df)[cols].round(1).to_string())
