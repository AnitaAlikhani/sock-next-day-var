"""Share of the final training loss that is the chance part (spread / loss), per generator. python chance_share.py RESULTS_FOLDER"""
import os, sys
import pandas as pd
lt = pd.read_csv(os.path.join(sys.argv[1], "results", "all_loss_test.csv"))
g = lt[lt["set"] == "G"].copy(); g["chance_share_pct"] = 100 * g.spread / g.loss
r = lt[lt["set"] == "REPLAY"].set_index("gen")
g["gap_generator"] = g.gap; g["gap_replayed_real"] = g.gen.map(r.gap)
print(g[["dataset", "gen", "gap", "spread", "loss", "chance_share_pct", "gap_replayed_real"]].round(5).to_string(index=False))
print("chance part as share of the loss: %.0f%% to %.0f%%" % (g.chance_share_pct.min(), g.chance_share_pct.max()))
