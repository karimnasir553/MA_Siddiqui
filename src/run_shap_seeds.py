"""Repeat SHAP attribution over several seeds and record clean timings.

Flat KernelSHAP on a 1560-unit input is badly under-determined (60 coalitions,
1560 unknowns, solved by pseudoinverse), so a single run is one draw from a wide
distribution. This script repeats both methods over several SHAP seeds and
reports mean and standard deviation instead of a point estimate.

Runs strictly sequentially so the wall-clock timings are not contaminated by
other jobs competing for the CPU.

Usage:
    python -I src/run_shap_seeds.py
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

import shap  # noqa: E402
from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_BG, N_EX = 8, 6
FLAT_NSAMPLES = 60
N_BLOCKS = 6
WIN_NSAMPLES = 512
DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}

MODELS = [("central", "lstm_weights.pth", 5),
          ("fedavg", "lstm_weights_fedavg_r50.pth", 3)]


def discrimination(feat):
    n = feat.shape[0]
    leaders = {int(np.argmax(feat[c])) for c in range(n)}
    rhos = [spearmanr(feat[a], feat[b]).correlation
            for a in range(n) for b in range(a + 1, n)]
    rhos = [r for r in rhos if np.isfinite(r)]
    return len(leaders), float(np.mean(rhos))


def p_at_k(feat, fc, gt, k=5):
    return float(np.mean([
        len(set(fc[i] for i in np.argsort(feat[c])[-k:]) & set(d)) / k
        for c, d in gt.items()
    ]))


def main():
    meta = json.loads((DATA / "metadata.json").read_text())
    fc = list(np.load(OUT / "feature_cols.npy", allow_pickle=True))
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")

    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]
    dom = meta["fault_localization_domains"]["domains"]
    gt = {c: [f for f in dom[k] if f in fc] for c, k in DOMAIN_KEY.items()}

    # One fixed window set and one fixed background for every run, so the only
    # thing varying across repeats is SHAP's own coalition sampling.
    rng = np.random.default_rng(0)
    bg_flat = np.concatenate([
        Xtr[rng.choice(np.where(ytr == c)[0], N_BG, replace=False)] for c in range(NC)
    ]).reshape(-1, W * F)
    ex_idx = {c: rng.choice(np.where(yte == c)[0], N_EX, replace=False)
              for c in range(NC)}
    Xex = np.concatenate([Xte[ex_idx[c]] for c in range(NC)]).reshape(-1, W * F)

    block_len = W // N_BLOCKS
    n_units = N_BLOCKS * F
    baseline = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ub = np.arange(n_units) // F
    uc = np.arange(n_units) % F

    results = {}

    for tag, wname, n_seeds in MODELS:
        wpath = OUT / wname
        if not wpath.exists():
            print(f"[{tag}] SKIP - {wpath} not found")
            continue

        model = LSTMClassifier(F, 128, 2, NC, 0.3)
        model.load_state_dict(torch.load(wpath))
        model.eval()

        def predict(X):
            with torch.no_grad():
                return torch.softmax(
                    model(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

        def predict_flat(a):
            return predict(np.asarray(a).reshape(-1, W, F))

        def expand(masks, x):
            masks = np.asarray(masks)
            out = np.repeat(baseline[None], len(masks), axis=0).copy()
            on = masks > 0.5
            for u in range(n_units):
                sel = on[:, u]
                if not sel.any():
                    continue
                b, c = ub[u], uc[u]
                out[sel, b * block_len:(b + 1) * block_len, c] = \
                    x[b * block_len:(b + 1) * block_len, c]
            return out

        runs = {"flat": [], "windowed": []}

        for seed in range(n_seeds):
            # ---- flat ----
            np.random.seed(1000 + seed)
            t0 = time.time()
            e = shap.KernelExplainer(predict_flat, bg_flat, link="identity")
            sv = np.array(e.shap_values(Xex, nsamples=FLAT_NSAMPLES,
                                        l1_reg=0, silent=True))
            secs = time.time() - t0
            if sv.shape[-1] == NC:
                sv = sv.transpose(2, 0, 1)
            sv4 = sv.reshape(NC, len(Xex), W, F)
            feat = np.stack([np.abs(sv4[c]).mean(axis=(0, 1)) for c in range(NC)])
            d, rho = discrimination(feat)
            rec = {"seed": seed, "seconds": secs, "distinct": d, "rho": rho,
                   "p5": p_at_k(feat, fc, gt),
                   "leaders": [fc[int(np.argmax(feat[c]))] for c in range(NC)]}
            runs["flat"].append(rec)
            print(f"[{tag}] flat  seed={seed}  {secs:7.1f}s  "
                  f"distinct={d}/5  rho={rho:.3f}  P@5={rec['p5']:.2f}", flush=True)

            # ---- windowed ----
            np.random.seed(1000 + seed)
            t0 = time.time()
            scores = np.zeros((NC, n_units))
            for c in range(NC):
                for i in ex_idx[c]:
                    x = Xte[i]
                    f = lambda m, _x=x: predict(expand(m, _x))
                    ex = shap.KernelExplainer(f, np.zeros((1, n_units)), link="identity")
                    s = np.array(ex.shap_values(np.ones(n_units),
                                                nsamples=WIN_NSAMPLES,
                                                l1_reg=0, silent=True))
                    if s.ndim == 3:
                        s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
                    elif s.ndim == 2 and s.shape[0] == n_units:
                        s = s.T
                    scores[c] += np.abs(s[c])
                scores[c] /= N_EX
            secs = time.time() - t0
            wfeat = np.stack([scores[c].reshape(N_BLOCKS, F).sum(axis=0)
                              for c in range(NC)])
            d, rho = discrimination(wfeat)
            rec = {"seed": seed, "seconds": secs, "distinct": d, "rho": rho,
                   "p5": p_at_k(wfeat, fc, gt),
                   "leaders": [fc[int(np.argmax(wfeat[c]))] for c in range(NC)]}
            runs["windowed"].append(rec)
            print(f"[{tag}] wind  seed={seed}  {secs:7.1f}s  "
                  f"distinct={d}/5  rho={rho:.3f}  P@5={rec['p5']:.2f}", flush=True)

        results[tag] = runs

    print("\n" + "=" * 74)
    print("SUMMARY  (mean +/- sd over seeds)")
    print("=" * 74)
    print(f"{'model':9}{'method':10}{'runs':>5}{'runtime s':>22}"
          f"{'rho':>16}{'P@5':>14}{'distinct':>12}")
    for tag, runs in results.items():
        for method in ("flat", "windowed"):
            rs = runs[method]
            if not rs:
                continue
            g = lambda k: np.array([r[k] for r in rs], dtype=float)
            print(f"{tag:9}{method:10}{len(rs):>5}"
                  f"{g('seconds').mean():>13.1f} +/-{g('seconds').std():>6.1f}"
                  f"{g('rho').mean():>10.3f} +/-{g('rho').std():>5.3f}"
                  f"{g('p5').mean():>8.2f} +/-{g('p5').std():>5.2f}"
                  f"{g('distinct').mean():>8.1f} +/-{g('distinct').std():>4.1f}")

    json.dump(results, open(OUT / "shap_seed_repeats.json", "w"), indent=2)
    print(f"\nsaved {OUT / 'shap_seed_repeats.json'}")


if __name__ == "__main__":
    main()
