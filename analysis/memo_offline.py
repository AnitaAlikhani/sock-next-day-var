"""No generation needed: does the MIDDLE of the generator's futures for tomorrow follow the real return
on training days (which it has seen in training) but not on test days? That would be learning days by heart.
Uses only the saved day-by-day lines. The middle is taken as the midpoint of the 5% and the 95% line.

  python memo_offline.py RESULTS_FOLDER OUT_FOLDER
"""
import os, sys

import numpy as np
import pandas as pd

NEW, OUT = sys.argv[1], sys.argv[2]
R = os.path.join(NEW, "results"); os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 500)
SETS = ["idx", "fx", "it", "fi", "ph", "st"]


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


rows = []
for s in SETS:
    z = np.load(os.path.join(R, s, "sock_lines.npz"), allow_pickle=False)
    mk = [str(m) for m in z["markets"]]; gens = [str(g) for g in z["gens"]]; meth = [str(m) for m in z["methods"]]
    te = z["is_test"]; y = z["y"]
    for gi, gen in enumerate(gens):
        for mi, m in enumerate(mk):
            for c, lab in ((0, "as trained"), (1, "10 silent days")):
                q05, q95 = z["lines"][gi, 0, :, c, mi], z["lines"][gi, 1, :, c, mi]
                mid, half = (q05 + q95) / 2, (q95 - q05) / 2
                rows.append(dict(set=s, gen=gen, market=m, start=lab,
                                 mid_follows_real_train=corr(mid[~te], y[~te, mi]), mid_follows_real_test=corr(mid[te], y[te, mi]),
                                 sd_mid_over_sd_real_train=float(np.std(mid[~te]) / np.std(y[~te, mi])),
                                 halfwidth_over_fixed_train=float(np.mean(half[~te]) / (1.645 * np.std(y[~te, mi]))),
                                 width_follows_size_train=corr(half[~te], np.abs(y[~te, mi])), width_follows_size_test=corr(half[te], np.abs(y[te, mi]))))
            g05, g95 = z["reference"][meth.index("garch"), mi, 0], z["reference"][meth.index("garch"), mi, 1]
            if gi == 0:
                rows.append(dict(set=s, gen="GARCH", market=m, start="reference",
                                 mid_follows_real_train=corr(((g05 + g95) / 2)[~te], y[~te, mi]), mid_follows_real_test=corr(((g05 + g95) / 2)[te], y[te, mi]),
                                 sd_mid_over_sd_real_train=float(np.std(((g05 + g95) / 2)[~te]) / np.std(y[~te, mi])),
                                 halfwidth_over_fixed_train=float(np.mean(((g95 - g05) / 2)[~te]) / (1.645 * np.std(y[~te, mi]))),
                                 width_follows_size_train=corr(((g95 - g05) / 2)[~te], np.abs(y[~te, mi])), width_follows_size_test=corr(((g95 - g05) / 2)[te], np.abs(y[te, mi]))))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "middle_and_width_from_saved_lines.csv"), index=False)

r = lambda v: f"{np.min(v):+.2f} to {np.max(v):+.2f}"
print("Ranges over markets and seeds. 'mid follows real': correlation of the middle of the futures with the real return of that day.")
print("'sd mid / sd real': how much the middle moves from day to day, against the size of real moves. 'half-width': against a fixed normal line (1 = same).")
out = []
for s in SETS:
    for lab in ("as trained", "10 silent days", "reference"):
        x = df[(df.set == s) & (df.start == lab)]
        out.append(dict(set=s, what="GARCH" if lab == "reference" else "SOCK " + lab, mid_follows_real_TRAIN=r(x.mid_follows_real_train), mid_follows_real_TEST=r(x.mid_follows_real_test),
                        sd_mid_over_sd_real=r(x.sd_mid_over_sd_real_train), halfwidth_vs_fixed=r(x.halfwidth_over_fixed_train),
                        width_follows_size_TRAIN=r(x.width_follows_size_train), width_follows_size_TEST=r(x.width_follows_size_test)))
print(pd.DataFrame(out).to_string(index=False))
a = df[df.start == "as trained"]
print(f"\nall 66 cases, as trained: middle follows the real return on TRAINING days: mean {a.mid_follows_real_train.mean():+.3f} (min {a.mid_follows_real_train.min():+.3f}, max {a.mid_follows_real_train.max():+.3f}); "
      f"on TEST days: mean {a.mid_follows_real_test.mean():+.3f} (min {a.mid_follows_real_test.min():+.3f}, max {a.mid_follows_real_test.max():+.3f})")
