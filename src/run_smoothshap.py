"""Does a temporal-smoothness prior fix flat KernelSHAP at a practitioner budget?

Everything is held fixed except how the underdetermined system is closed:
same model, same data, same explained windows, same coalition budget, same
baseline, same sampled coalitions. Only the prior in the solve changes.

    lambda_t = 0        minimum-norm, what the shap library does
    lambda_t > 0        smooth in time, the proposal

If the ablation's diagnosis is right, the degeneracy at n_s = 60 is a property
of the tie-break and not of Shapley attribution, so a better tie-break should
remove it at the same cost.

Usage:
    python -I src/run_smoothshap.py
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

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402
from src.smoothshap import explain_window  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_EX = 6
NSAMPLES = 60                    # the practitioner budget, as in the thesis
DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}

# lambda_t = 0 is the library's behaviour; the rest sweep the prior strength.
SETTINGS = [
    # name, lambda_t, lambda_r, antithetic, enforce_efficiency
    # The first row must reproduce the shap library: no prior, no antithetic
    # pairing, no efficiency constraint. If it does not, nothing below it means
    # anything, so it is a validation row before it is a baseline.
    ("A control: min-norm", 0.0, 0.0, False, False),
    ("B + efficiency",      0.0, 0.0, False, True),
    ("C + antithetic",      0.0, 0.0, True,  True),
    ("D + ridge 1e-3",      0.0, 1e-3, True, True),
    ("E smooth 0.01",       1e-2, 1e-6, True, True),
    ("F smooth 0.1",        1e-1, 1e-6, True, True),
    ("G smooth 1.0",        1e0, 1e-6, True, True),
]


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
        for c, d in gt.items()]))


def main():
    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    Xtr = np.load(OUT / "X_train.npy")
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

    baseline = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)

    rng0 = np.random.default_rng(0)
    _ = {c: rng0.choice(np.where(np.load(OUT / "y_train.npy") == c)[0], 8,
                        replace=False) for c in range(NC)}
    ex_idx = {c: rng0.choice(np.where(yte == c)[0], N_EX, replace=False)
              for c in range(NC)}

    print("flat partition, M = %d, budget n_s = %d, ratio %.3f\n"
          % (W * F, NSAMPLES, NSAMPLES / (W * F)))
    print("%-20s %8s %9s %7s   %s"
          % ("prior", "distinct", "rho", "P@5", "leaders"))

    results = []
    for name, lt, lr, anti, eff in SETTINGS:
        t0 = time.time()
        feat = np.zeros((NC, F))
        temporal = np.zeros((NC, W))
        for c in range(NC):
            for i in ex_idx[c]:
                # Same generator per cell, so every setting sees the SAME
                # sampled coalitions. Only the solve differs.
                phi = explain_window(predict, Xte[i], baseline, c,
                                     n_samples=NSAMPLES, lambda_t=lt,
                                     lambda_r=lr, antithetic=anti,
                                     enforce_efficiency=eff,
                                     rng=np.random.default_rng(1000 + c))
                feat[c] += np.abs(phi).mean(axis=0)
                temporal[c] += np.abs(phi).mean(axis=1)
            feat[c] /= N_EX
            temporal[c] /= N_EX
        d, rho = discrimination(feat)
        p5 = p_at_k(feat, fc, gt)
        leaders = [fc[int(np.argmax(feat[c]))].replace("wheel_status_", "")
                   .replace("imu_imu_", "").replace("odom_odo_", "")
                   .replace("wheel_vels_", "") for c in range(NC)]
        secs = time.time() - t0
        print("%-20s %8d %+9.3f %7.2f   %s"
              % (name, d, rho, p5, leaders), flush=True)
        results.append({"prior": name, "lambda_t": lt, "lambda_r": lr,
                        "antithetic": anti, "efficiency": eff,
                        "distinct": d, "rho": rho,
                        "p5": p5, "leaders": leaders, "seconds": secs,
                        "temporal": temporal.tolist()})

    path = OUT / "smoothshap.json"
    json.dump({"n_samples": NSAMPLES, "M": W * F, "results": results},
              open(path, "w"), indent=2)
    print("\nsaved %s" % path)


if __name__ == "__main__":
    main()
