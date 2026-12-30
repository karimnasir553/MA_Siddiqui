"""Trained vs random-weight side score (model-randomisation check).

Reads side_analysis_v2.json (trained LSTM) and every random-weight run of the
same windows (side_scramble.json, seed 123, and side_scramble_s<N>.json;
run_side_v2.py --scramble [--seed=N]). The random reference is the mean dLI
over seeds; dLI(trained) - mean dLI(random) is bootstrapped by resampling
windows within every group of the trained run and of each seed. Writes scramble_compare.json.

Usage: python -I src/run_scramble_compare.py [cwru | mafaulda]
  cwru: compare results/cwru/side_cwru.json with side_cwru_scramble.json
  (groups <fault>_DE vs <fault>_FE, and normal_low vs normal_high) and write
  results/cwru/scramble_compare_cwru.json.
"""
import sys
import json, pathlib
import numpy as np

DS = next((d for d in ("cwru", "mafaulda") if d in sys.argv[1:]), "robo_fleet")
CWRU = DS != "robo_fleet"
OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / DS
a = json.load(open(OUT / ({"cwru": "side_cwru.json", "mafaulda": "side_mafaulda.json"}.get(DS, "side_analysis_v2.json"))))["groups"]
stem = {"cwru": "side_cwru_scramble", "mafaulda": "side_mafaulda_scramble"}.get(DS, "side_scramble")
seed_files = [OUT / (stem + ".json")] + sorted(OUT.glob(stem + "_s*.json"))
SEEDS = [json.load(open(f))["groups"] for f in seed_files if f.exists()]
print("random-weight seeds:", [f.name for f in seed_files if f.exists()])
if DS == "mafaulda":
    PAIRS = [(f, "%s_UH" % f, "%s_OH" % f) for f in ("cage_fault", "outer_race", "ball_fault")]
    PAIRS.append(("normal_control", "normal_low", "normal_high"))
elif CWRU:
    PAIRS = [(f, "%s_DE" % f, "%s_FE" % f) for f in ("inner_race", "ball", "outer_race")]
    PAIRS.append(("normal_control", "normal_low", "normal_high"))
else:
    PAIRS = [(n, "%d_R" % c, "%d_L" % c) for c, n in ((2, "added_load"), (3, "cable"), (4, "thumbtack"))]
rng = np.random.default_rng(0)
B = 5000
res = {}
for name, kR, kL in PAIRS:
    res[name] = {}
    for m in ["flat", "windowed", "timeshap", "perturbation"]:
        g = lambda G, k: np.array(G[k][m]["LI_all"])
        tR, tL = g(a, kR), g(a, kL)
        rs = [(g(G, kR), g(G, kL)) for G in SEEDS if m in G[kR]]
        dt = tR.mean() - tL.mean()
        dr_each = [r.mean() - l.mean() for r, l in rs]
        dr = float(np.mean(dr_each))
        s = lambda x: x[rng.integers(0, len(x), len(x))].mean()
        # resample windows within every group, trained and each random seed
        bs = np.array([(s(tR) - s(tL)) - np.mean([s(r) - s(l) for r, l in rs]) for _ in range(B)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
        res[name][m] = {"dLI_trained": float(dt), "dLI_random_mean": dr,
                        "dLI_random_per_seed": [float(x) for x in dr_each],
                        "n_seeds": len(rs), "difference": float(dt - dr),
                        "ci95": [float(lo), float(hi)], "p_bootstrap": p}
        print("%-14s %-12s trained %+.3f random %+.3f (%d seeds, %+.3f..%+.3f) diff %+.3f [%+.3f, %+.3f] p=%.3f"
              % (name, m, dt, dr, len(rs), min(dr_each), max(dr_each), dt - dr, lo, hi, p))
path = OUT / ("scramble_compare_%s.json" % DS if CWRU else "scramble_compare.json")
json.dump(res, open(path, "w"), indent=2)
print("saved", path)
