"""Test the ratio prediction on Paderborn.

Section 5.6 attributes the flat-KernelSHAP degeneracy to the sample-to-unit
ratio n_s / M. Paderborn holds T = 60 and the budget fixed while changing only
F, from 26 channels to 6:

    MoboFleet   M = 1560   ratio 0.038   distinct 1 of 5 classes
    Paderborn   M =  360   ratio 0.167   prediction: distinct > 1

A second thing this dataset shows in its purest form. Yongxu's localization
script gives outer-ring and inner-ring damage the SAME declared domain, because
six channels cannot distinguish where on the bearing the damage is, only that
vibration is the affected signal. So precision@k is constant across the two
fault classes by construction, random selection already scores 3/6 = 0.50, and
no top-k measure can say whether a method told the two faults apart. Only a
discrimination measure can.

Usage:
    python -I src/run_paderborn_shap.py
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

from src.models.lstm_classifier import LSTMClassifier, LSTMTrainer  # noqa: E402

OUT = ROOT / "results" / "paderborn"

N_EX = 10                 # explained windows per class
BUDGETS = [60, 512]       # the practitioner budget, and an adequate one
N_BLOCKS = 6              # windowed variant, matched to MoboFleet
WIN_NSAMPLES = 512
SEEDS = 3


def discrimination(feat):
    n = feat.shape[0]
    leaders = {int(np.argmax(feat[c])) for c in range(n)}
    rhos = [spearmanr(feat[a], feat[b]).correlation
            for a in range(n) for b in range(a + 1, n)]
    rhos = [r for r in rhos if np.isfinite(r)]
    return len(leaders), float(np.mean(rhos)) if rhos else float("nan")


def p_at_k(feat, fc, domain, fault_classes, k=3):
    d = set(domain)
    return float(np.mean([
        len({fc[i] for i in np.argsort(feat[c])[-k:]} & d) / k
        for c in fault_classes]))


def main():
    meta = json.loads((OUT / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    NC = len(meta["classes"])
    W, F = Xte.shape[1], Xte.shape[2]
    domain = meta["fault_domain"]
    fault_classes = [c for c in range(NC) if meta["classes"][str(c)] != "healthy"]

    print("Paderborn: train %s  test %s  %d classes, %d channels"
          % (Xtr.shape, Xte.shape, NC, F))
    print("M = T * F = %d * %d = %d   (MoboFleet 1560)" % (W, F, W * F))
    for b in BUDGETS:
        print("   ratio at n_s = %4d : %.3f" % (b, b / (W * F)))
    print("declared domain: %s" % domain)
    print("random P@3 = |D|/F = %d/%d = %.2f\n" % (len(domain), F,
                                                   len(domain) / F))

    # ---- train ----
    wpath = OUT / "lstm_weights.pth"
    if wpath.exists():
        model = LSTMClassifier(F, 128, 2, NC, 0.3)
        model.load_state_dict(torch.load(wpath))
        model.eval()
        print("loaded existing weights")
    else:
        torch.manual_seed(42)
        tr = LSTMTrainer(input_size=F, hidden_size=128, num_layers=2,
                         num_classes=NC, dropout=0.3, lr=1e-3)
        tr.fit(Xtr, ytr)
        model = tr.model
        model.eval()
        torch.save(model.state_dict(), wpath)
        print("trained and saved weights")

    def predict(X):
        with torch.no_grad():
            return torch.softmax(
                model(torch.tensor(np.asarray(X, dtype=np.float32))),
                dim=1).numpy()

    pred = np.concatenate([predict(Xte[i:i + 512]).argmax(1)
                           for i in range(0, len(Xte), 512)])
    acc = float((pred == yte).mean())
    print("\ndetection: accuracy %.3f on %d held-out windows" % (acc, len(yte)))
    for c in range(NC):
        m = yte == c
        print("   %-11s n=%5d  recall %.3f"
              % (meta["classes"][str(c)], m.sum(), (pred[m] == c).mean()))
    if acc < 0.7:
        print("\nWARNING: detection is weak; attribution on this model would "
              "not be interpretable. Stopping.")
        json.dump({"accuracy": acc, "aborted": True},
                  open(OUT / "shap_results.json", "w"), indent=2)
        return

    rng = np.random.default_rng(0)
    bg = np.concatenate([
        Xtr[rng.choice(np.where(ytr == c)[0], 8, replace=False)]
        for c in range(NC)]).reshape(-1, W * F)
    ex_idx = {c: rng.choice(np.where(yte == c)[0], N_EX, replace=False)
              for c in range(NC)}
    Xex = np.concatenate([Xte[ex_idx[c]] for c in range(NC)]).reshape(-1, W * F)

    def predict_flat(a):
        return predict(np.asarray(a).reshape(-1, W, F))

    results = []

    # ---- flat KernelSHAP at each budget ----
    for ns in BUDGETS:
        for seed in range(SEEDS):
            np.random.seed(1000 + seed)
            t0 = time.time()
            e = shap.KernelExplainer(predict_flat, bg, link="identity")
            sv = np.array(e.shap_values(Xex, nsamples=ns, l1_reg=0,
                                        silent=True))
            if sv.shape[-1] == NC:
                sv = sv.transpose(2, 0, 1)
            sv4 = sv.reshape(NC, len(Xex), W, F)
            feat = np.stack([np.abs(sv4[c]).mean(axis=(0, 1))
                             for c in range(NC)])
            d, rho = discrimination(feat)
            rec = {"method": "flat", "nsamples": ns, "seed": seed,
                   "ratio": ns / (W * F), "distinct": d, "rho": rho,
                   "p3": p_at_k(feat, fc, domain, fault_classes),
                   "leaders": [fc[int(np.argmax(feat[c]))] for c in range(NC)],
                   "seconds": time.time() - t0}
            results.append(rec)
            print("[flat ns=%4d seed %d] distinct=%d/%d rho=%+.3f P@3=%.2f %s"
                  % (ns, seed, d, NC, rho, rec["p3"], rec["leaders"]),
                  flush=True)

    # ---- windowed ----
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F
    baseline = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    for seed in range(SEEDS):
        np.random.seed(1000 + seed)
        t0 = time.time()
        scores = np.zeros((NC, n_units))
        for c in range(NC):
            for i in ex_idx[c]:
                x = Xte[i]

                def f(m, _x=x):
                    m = np.asarray(m)
                    keep = np.repeat((m > 0.5).reshape(len(m), N_BLOCKS, F),
                                     bl, axis=1)
                    return predict(np.where(keep,
                                            np.broadcast_to(_x, keep.shape),
                                            baseline))

                ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                          link="identity")
                s = np.array(ex.shap_values(np.ones(n_units),
                                            nsamples=WIN_NSAMPLES, l1_reg=0,
                                            silent=True))
                if s.ndim == 3:
                    s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
                elif s.ndim == 2 and s.shape[0] == n_units:
                    s = s.T
                scores[c] += np.abs(s[c])
            scores[c] /= N_EX
        feat = np.stack([scores[c].reshape(N_BLOCKS, F).sum(axis=0)
                         for c in range(NC)])
        d, rho = discrimination(feat)
        rec = {"method": "windowed", "nsamples": WIN_NSAMPLES, "seed": seed,
               "ratio": WIN_NSAMPLES / n_units, "distinct": d, "rho": rho,
               "p3": p_at_k(feat, fc, domain, fault_classes),
               "leaders": [fc[int(np.argmax(feat[c]))] for c in range(NC)],
               "seconds": time.time() - t0}
        results.append(rec)
        print("[wind ns=%4d seed %d] distinct=%d/%d rho=%+.3f P@3=%.2f %s"
              % (WIN_NSAMPLES, seed, d, NC, rho, rec["p3"], rec["leaders"]),
              flush=True)

    print("\n" + "=" * 70)
    print("%-10s %7s %7s %10s %18s %8s" % ("method", "n_s", "ratio",
                                           "distinct", "rho", "P@3"))
    for method, ns in [("flat", 60), ("flat", 512), ("windowed", 512)]:
        rs = [r for r in results
              if r["method"] == method and r["nsamples"] == ns]
        if not rs:
            continue
        g = lambda k: np.array([r[k] for r in rs], dtype=float)
        print("%-10s %7d %7.3f %5.1f+/-%.1f %+9.3f +/- %.3f %5.2f+/-%.2f"
              % (method, ns, rs[0]["ratio"], g("distinct").mean(),
                 g("distinct").std(), g("rho").mean(), g("rho").std(),
                 g("p3").mean(), g("p3").std()))
    print("random P@3 = %.2f" % (len(domain) / F))

    json.dump({"accuracy": acc, "M": W * F, "n_channels": F,
               "domain": domain, "random_p3": len(domain) / F,
               "results": results},
              open(OUT / "shap_results.json", "w"), indent=2)
    print("\nsaved %s" % (OUT / "shap_results.json"))


if __name__ == "__main__":
    main()
