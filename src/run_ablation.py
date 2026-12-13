"""Ablation: separate grouping from coalition budget and from baseline.

Chapter 5 records that the windowed configuration changes three things at once
against the flat one, so the improvement cannot be attributed to grouping
alone:

    partition   1560 cells        ->  156 (block, channel) units
    budget      n_s = 60          ->  n_s = 512
    baseline    40 sampled windows ->  one per-channel mean window

This script varies them one at a time.

A: block sweep.    B in {1,2,3,6,10,20,30,60} at fixed n_s and fixed mean
                   baseline. Block length is 60/B, so B=60 reproduces the flat
                   partition exactly (1560 units) and B=1 gives one unit per
                   channel. Grouping is the only thing that moves.
B: budget sweep.   B in {6,60} at n_s in {60,512,2048}, mean baseline.
C: baseline swap.  B in {6,60} at fixed n_s, mean window against the 40-window
                   sampled background.

Usage:
    python -I src/run_ablation.py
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
DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}

BLOCK_SWEEP = [1, 2, 3, 6, 10, 20, 30, 60]
BUDGET_SWEEP = [(6, 60), (6, 512), (6, 2048), (60, 60), (60, 512), (60, 2048)]
BASELINE_SWEEP = [(6, 512), (60, 60)]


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
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")

    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]
    dom = meta["fault_localization_domains"]["domains"]
    gt = {c: [f for f in dom[k] if f in fc] for c, k in DOMAIN_KEY.items()}

    model = LSTMClassifier(F, 128, 2, NC, 0.3)
    model.load_state_dict(torch.load(OUT / "lstm_weights.pth"))
    model.eval()

    def predict(X):
        with torch.no_grad():
            return torch.softmax(
                model(torch.tensor(np.asarray(X, dtype=np.float32))),
                dim=1).numpy()

    # Same explained windows and same background draw as run_shap_seeds.py.
    rng = np.random.default_rng(0)
    bg_idx = {c: rng.choice(np.where(ytr == c)[0], N_BG, replace=False)
              for c in range(NC)}
    bg_windows = np.concatenate([Xtr[bg_idx[c]] for c in range(NC)])
    ex_idx = {c: rng.choice(np.where(yte == c)[0], N_EX, replace=False)
              for c in range(NC)}

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)

    def run(n_blocks, nsamples, baseline_kind, seed=1000):
        """One ablation cell. Returns the per-class channel scores."""
        assert W % n_blocks == 0, "60 must divide the block count"
        bl = W // n_blocks
        n_units = n_blocks * F
        if baseline_kind == "mean":
            refs = mean_window[None]            # (1, W, F)
        else:
            refs = bg_windows.astype(np.float32)  # (40, W, F)
        n_ref = len(refs)

        def expand_and_score(masks, x):
            """P(class) averaged over every reference, per coalition.

            Unit u covers block u//F on channel u%F, so a (n_m, n_units) mask
            reshapes to (n_m, n_blocks, F) and each block repeats bl times
            along the time axis to give a full (n_m, W, F) mask. Doing this
            with one np.repeat instead of a loop over units is what makes the
            large-M cells tractable: the loop version took 1299 s at M=260 and
            would not have finished at M=1560.
            """
            masks = np.asarray(masks)
            n_m = len(masks)
            keep = np.repeat((masks > 0.5).reshape(n_m, n_blocks, F), bl,
                             axis=1)                       # (n_m, W, F)
            xb = np.broadcast_to(x, (n_m, W, F))
            acc = np.zeros((n_m, NC), dtype=np.float64)
            for r in range(n_ref):
                out = np.where(keep, xb, refs[r]).astype(np.float32)
                acc += predict(out)
            return acc / n_ref

        np.random.seed(seed)
        t0 = time.time()
        scores = np.zeros((NC, n_units))
        for c in range(NC):
            for i in ex_idx[c]:
                x = Xte[i]
                f = lambda m, _x=x: expand_and_score(m, _x)
                ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                          link="identity")
                s = np.array(ex.shap_values(np.ones(n_units),
                                            nsamples=nsamples, l1_reg=0,
                                            silent=True))
                if s.ndim == 3:
                    s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
                elif s.ndim == 2 and s.shape[0] == n_units:
                    s = s.T
                scores[c] += np.abs(s[c])
            scores[c] /= N_EX
        secs = time.time() - t0
        feat = np.stack([scores[c].reshape(n_blocks, F).sum(axis=0)
                         for c in range(NC)])
        d, rho = discrimination(feat)
        return {"blocks": n_blocks, "units": n_units, "nsamples": nsamples,
                "baseline": baseline_kind, "ratio": nsamples / n_units,
                "distinct": d, "rho": rho, "p5": p_at_k(feat, fc, gt),
                "seconds": secs,
                "leaders": [fc[int(np.argmax(feat[c]))] for c in range(NC)]}

    results = {"A_blocks": [], "B_budget": [], "C_baseline": []}
    hdr = ("%-6s %-7s %-7s %-6s %6s %7s %6s %8s"
           % ("blocks", "units", "nsamp", "base", "dist", "rho", "P@5", "secs"))

    def show(r):
        print("%-6d %-7d %-7d %-6s %6d %7.3f %6.2f %8.1f"
              % (r["blocks"], r["units"], r["nsamples"], r["baseline"],
                 r["distinct"], r["rho"], r["p5"], r["seconds"]), flush=True)

    print("\nA: BLOCK SWEEP  (n_s = 512, mean baseline; grouping is the only "
          "thing that moves)")
    print(hdr)
    for b in BLOCK_SWEEP:
        r = run(b, 512, "mean")
        results["A_blocks"].append(r)
        show(r)

    print("\nB: BUDGET SWEEP  (mean baseline)")
    print(hdr)
    for b, n in BUDGET_SWEEP:
        r = run(b, n, "mean")
        results["B_budget"].append(r)
        show(r)

    print("\nC: BASELINE SWAP  (mean window against the 40-window background)")
    print(hdr)
    for b, n in BASELINE_SWEEP:
        for kind in ("mean", "sample40"):
            r = run(b, n, kind)
            results["C_baseline"].append(r)
            show(r)

    path = OUT / "ablation.json"
    json.dump(results, open(path, "w"), indent=2)
    print("\nsaved %s" % path)


if __name__ == "__main__":
    main()
