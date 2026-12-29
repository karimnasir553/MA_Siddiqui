"""Trained vs random-weight side score (model-randomisation check).

Reads side_analysis_v2.json (trained LSTM) and side_scramble.json (same windows,
fresh random weights; run_side_v2.py --scramble) and bootstraps
dLI(trained) - dLI(random) per method and fault, resampling windows within each
of the four groups. Writes scramble_compare.json.

Usage: python -I src/run_scramble_compare.py
"""
import json, pathlib
import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "robo_fleet"
a = json.load(open(OUT / "side_analysis_v2.json"))["groups"]
b = json.load(open(OUT / "side_scramble.json"))["groups"]
rng = np.random.default_rng(0)
B = 5000
res = {}
for c, name in [(2, "added_load"), (3, "cable"), (4, "thumbtack")]:
    res[name] = {}
    for m in ["flat", "windowed", "timeshap", "perturbation"]:
        g = lambda G, s: np.array(G["%d_%s" % (c, s)][m]["LI_all"])
        tR, tL, rR, rL = g(a, "R"), g(a, "L"), g(b, "R"), g(b, "L")
        dt, dr = tR.mean() - tL.mean(), rR.mean() - rL.mean()
        s = lambda x: x[rng.integers(0, len(x), len(x))].mean()
        bs = np.array([(s(tR) - s(tL)) - (s(rR) - s(rL)) for _ in range(B)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
        res[name][m] = {"dLI_trained": float(dt), "dLI_random": float(dr),
                        "difference": float(dt - dr), "ci95": [float(lo), float(hi)],
                        "p_bootstrap": p}
        print("%-10s %-12s trained %+.3f random %+.3f diff %+.3f [%+.3f, %+.3f] p=%.3f"
              % (name, m, dt, dr, dt - dr, lo, hi, p))
json.dump(res, open(OUT / "scramble_compare.json", "w"), indent=2)
print("saved", OUT / "scramble_compare.json")
