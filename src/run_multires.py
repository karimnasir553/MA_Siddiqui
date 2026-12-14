"""Multi-resolution SHAP: combine windowed SHAP across granularities.

The ablation shows a resolution trade-off that no single block count escapes.
At n_s = 512 with a fixed mean baseline:

    B    units   distinct   rho      P@5
    1       26      3      +0.359    0.75    coarse: localizes, cannot discriminate
    6      156      4      +0.184    0.55
    30     780      5      +0.031    0.35
    60    1560      4      -0.029    0.45    fine: discriminates, localizes poorly

Coarse partitions concentrate attribution on the drivetrain channels that sit
inside every declared domain, which is why precision is high and discrimination
is low. Fine partitions spread attribution onto channels that vary by class,
which inverts both. The two failure modes point in opposite directions, which
is the standard situation where combining estimators beats either.

The method. Rather than choose one B, run windowed SHAP at several and split
the SAME total coalition budget between them, so the model-evaluation cost
matches a single-scale run. Then combine the per-channel attributions.

Two combination rules are tested, both parameter-free:

    mean   average of per-scale attributions, each L1-normalised first so a
           scale with larger raw magnitudes cannot dominate
    borda  average of per-scale ranks, which discards magnitude entirely and
           is therefore robust to a scale whose magnitudes are badly scaled

Everything is driven through shap's KernelExplainer with a custom masker, the
same machinery as run_ablation.py; no solver is reimplemented here.

The comparison that matters is against every single scale at the FULL budget,
not at the split budget, because a practitioner choosing one B would spend the
whole budget on it. That is the harder test and it is the one reported.

Usage:
    python -I src/run_multires.py
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

import shap  # noqa: E402

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_EX = 6
TOTAL_BUDGET = 512
SCALES = [1, 3, 6, 30]            # 60/B must be an integer
SEEDS = 3
DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}


def discrimination(feat):
    n = feat.shape[0]
    leaders = {int(np.argmax(feat[c])) for c in range(n)}
    rhos = [spearmanr(feat[a], feat[b]).correlation
            for a in range(n) for b in range(a + 1, n)]
    rhos = [r for r in rhos if np.isfinite(r)]
    return len(leaders), float(np.mean(rhos))


def p_at_k(feat, fc, gt, k=5):
    return float(np.mean([
        len({fc[i] for i in np.argsort(feat[c])[-k:]} & set(d)) / k
        for c, d in gt.items()]))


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

    rng = np.random.default_rng(0)
    _ = {c: rng.choice(np.where(ytr == c)[0], 8, replace=False)
         for c in range(NC)}
    ex_idx = {c: rng.choice(np.where(yte == c)[0], N_EX, replace=False)
              for c in range(NC)}
    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)

    def scale_feat(n_blocks, nsamples, seed):
        """Per-class channel attribution at one granularity."""
        bl = W // n_blocks
        n_units = n_blocks * F
        np.random.seed(seed)
        scores = np.zeros((NC, n_units))
        for c in range(NC):
            for i in ex_idx[c]:
                x = Xte[i]

                def f(m, _x=x):
                    m = np.asarray(m)
                    keep = np.repeat((m > 0.5).reshape(len(m), n_blocks, F),
                                     bl, axis=1)
                    return predict(np.where(keep,
                                            np.broadcast_to(_x, keep.shape),
                                            mean_window))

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
        return np.stack([scores[c].reshape(n_blocks, F).sum(axis=0)
                         for c in range(NC)])

    def norm_l1(feat):
        s = feat.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        return feat / s

    results = []

    def record(name, feat, secs, seed, budget):
        d, rho = discrimination(feat)
        rec = {"method": name, "seed": seed, "budget": budget,
               "distinct": d, "rho": rho, "p5": p_at_k(feat, fc, gt),
               "seconds": secs,
               "leaders": [fc[int(np.argmax(feat[c]))] for c in range(NC)]}
        results.append(rec)
        print("  %-26s distinct=%d rho=%+.3f P@5=%.2f (%.0fs)"
              % (name, d, rho, rec["p5"], secs), flush=True)
        return rec

    for seed in range(SEEDS):
        print("seed %d" % seed)

        # Reference: each scale alone at the FULL budget.
        full = {}
        for b in SCALES:
            t0 = time.time()
            full[b] = scale_feat(b, TOTAL_BUDGET, 2000 + seed)
            record("single B=%-2d (full budget)" % b, full[b],
                   time.time() - t0, seed, TOTAL_BUDGET)

        # Multi-resolution: the same total budget split across scales.
        share = TOTAL_BUDGET // len(SCALES)
        t0 = time.time()
        parts = [scale_feat(b, share, 2000 + seed) for b in SCALES]
        secs = time.time() - t0

        record("multires mean (split)",
               np.mean([norm_l1(p) for p in parts], axis=0), secs, seed,
               TOTAL_BUDGET)

        ranks = np.mean([np.stack([rankdata(p[c]) for c in range(NC)])
                         for p in parts], axis=0)
        record("multires borda (split)", ranks, secs, seed, TOTAL_BUDGET)
        print()

    print("=" * 74)
    print("%-28s %10s %18s %12s" % ("method", "distinct", "rho", "P@5"))
    print("=" * 74)
    seen = []
    for r in results:
        if r["method"] not in seen:
            seen.append(r["method"])
    for name in seen:
        rs = [r for r in results if r["method"] == name]
        g = lambda k: np.array([r[k] for r in rs], dtype=float)
        print("%-28s %4.1f +/- %.1f  %+.3f +/- %.3f  %.2f +/- %.2f"
              % (name, g("distinct").mean(), g("distinct").std(),
                 g("rho").mean(), g("rho").std(),
                 g("p5").mean(), g("p5").std()))
    print("\nrandom P@5 = 0.31")

    path = OUT / "multires.json"
    json.dump({"scales": SCALES, "total_budget": TOTAL_BUDGET,
               "results": results}, open(path, "w"), indent=2)
    print("saved %s" % path)


if __name__ == "__main__":
    main()
