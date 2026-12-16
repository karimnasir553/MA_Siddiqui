"""Does a temporal prior on the solve fix flat KernelSHAP at its own budget?

Everything is held fixed except the term that closes the underdetermined
system: same model, same data, same explained windows, same background, same
coalition budget, same sampling seed, same library code path. Only the prior
changes.

    lam = 0        shap untouched; this IS the library, not a reimplementation
    lam > 0        the temporal smoothness prior of shap_smooth_patch

The first row is therefore a control by construction. The script asserts it
reproduces an unpatched run exactly before reporting anything else; if that
assertion fails the experiment is void and says so.

Usage:
    python -I src/run_smooth_patched.py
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
from src.shap_smooth_patch import smooth_solve  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_BG, N_EX = 8, 6
NSAMPLES = 60                 # the practitioner budget the thesis uses
DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}
LAMBDAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]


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

    def predict_flat(a):
        return predict(np.asarray(a).reshape(-1, W, F))

    # Exactly the draw run_shap_seeds.py uses.
    rng = np.random.default_rng(0)
    bg = np.concatenate([
        Xtr[rng.choice(np.where(ytr == c)[0], N_BG, replace=False)]
        for c in range(NC)]).reshape(-1, W * F)
    ex_idx = {c: rng.choice(np.where(yte == c)[0], N_EX, replace=False)
              for c in range(NC)}
    Xex = np.concatenate([Xte[ex_idx[c]] for c in range(NC)]).reshape(-1, W * F)

    def run(lam, kind="temporal"):
        np.random.seed(1000)
        t0 = time.time()
        kw = ({"lam": lam, "ridge": 0.0} if kind == "temporal"
              else {"lam": 0.0, "ridge": lam})
        with smooth_solve(T=W, F=F, **kw):
            e = shap.KernelExplainer(predict_flat, bg, link="identity")
            sv = np.array(e.shap_values(Xex, nsamples=NSAMPLES, l1_reg=0,
                                        silent=True))
        if sv.shape[-1] == NC:
            sv = sv.transpose(2, 0, 1)
        sv4 = sv.reshape(NC, len(Xex), W, F)
        feat = np.stack([np.abs(sv4[c]).mean(axis=(0, 1)) for c in range(NC)])
        temporal = np.stack([np.abs(sv4[c]).mean(axis=(0, 2))
                             for c in range(NC)])
        return feat, temporal, time.time() - t0

    print("flat partition, M = %d, budget n_s = %d, ratio %.3f"
          % (W * F, NSAMPLES, NSAMPLES / (W * F)))
    print("control check: lam = 0 must reproduce an unpatched run exactly\n")

    # --- the control, twice: once through the patch at lam=0, once without ---
    feat0, temp0, _ = run(0.0)
    np.random.seed(1000)
    e = shap.KernelExplainer(predict_flat, bg, link="identity")
    sv = np.array(e.shap_values(Xex, nsamples=NSAMPLES, l1_reg=0, silent=True))
    if sv.shape[-1] == NC:
        sv = sv.transpose(2, 0, 1)
    ref = np.stack([np.abs(sv.reshape(NC, len(Xex), W, F)[c]).mean(axis=(0, 1))
                    for c in range(NC)])
    gap = float(np.abs(feat0 - ref).max())
    ok = gap < 1e-12
    print("   max |patched(lam=0) - unpatched| = %.3e   %s\n"
          % (gap, "IDENTICAL" if ok else "DIFFERENT -- experiment is void"))
    if not ok:
        json.dump({"control_ok": False, "gap": gap},
                  open(OUT / "smooth_patched.json", "w"), indent=2)
        return

    print("%-12s %9s %9s %8s   %s"
          % ("lambda", "distinct", "rho", "P@5", "leaders"))
    results = []
    for lam in LAMBDAS:
        feat, temporal, secs = run(lam)
        d, rho = discrimination(feat)
        p5 = p_at_k(feat, fc, gt)
        leaders = [fc[int(np.argmax(feat[c]))].replace("wheel_status_", "")
                   .replace("imu_imu_", "").replace("odom_odo_", "")
                   .replace("wheel_vels_", "") for c in range(NC)]
        # how much temporal structure survived: spread of the time profile
        tvar = float(np.mean([temporal[c].std() / (temporal[c].mean() + 1e-12)
                              for c in range(NC)]))
        print("%-12.0e %9d %+9.3f %8.2f   %s" % (lam, d, rho, p5, leaders),
              flush=True)
        results.append({"lambda": lam, "kind": "temporal",
                        "distinct": d, "rho": rho, "p5": p5,
                        "temporal_cv": tvar, "leaders": leaders,
                        "seconds": secs,
                        "temporal": temporal.tolist()})

    # The control a reviewer asks for: is it the TEMPORAL structure, or would
    # any regulariser do? Plain ridge at matched lambda answers it.
    print()
    print("ridge control: lam * I instead of lam * L, same lambda")
    print("%-12s %9s %9s %8s   %s"
          % ("lambda", "distinct", "rho", "P@5", "leaders"))
    for lam in LAMBDAS[1:]:
        feat, temporal, secs = run(lam, kind="ridge")
        d, rho = discrimination(feat)
        p5 = p_at_k(feat, fc, gt)
        leaders = [fc[int(np.argmax(feat[c]))].replace("wheel_status_", "")
                   .replace("imu_imu_", "").replace("odom_odo_", "")
                   .replace("wheel_vels_", "") for c in range(NC)]
        print("%-12.0e %9d %+9.3f %8.2f   %s" % (lam, d, rho, p5, leaders),
              flush=True)
        results.append({"lambda": lam, "kind": "ridge", "distinct": d,
                        "rho": rho, "p5": p5, "leaders": leaders,
                        "seconds": secs})

    temp = [r for r in results if r.get("kind") == "temporal" and r["lambda"] > 0]
    ridge = [r for r in results if r.get("kind") == "ridge"]
    if temp and ridge:
        bt = max(temp, key=lambda r: (r["distinct"], r["p5"]))
        br = max(ridge, key=lambda r: (r["distinct"], r["p5"]))
        print()
        print("best temporal: distinct %d  P@5 %.2f" % (bt["distinct"], bt["p5"]))
        print("best ridge   : distinct %d  P@5 %.2f" % (br["distinct"], br["p5"]))
        if (bt["distinct"], bt["p5"]) == (br["distinct"], br["p5"]):
            print("IDENTICAL: the temporal structure is doing nothing. The "
                  "claim is that regularising the solve helps, not that a "
                  "temporal prior does.")
        elif (bt["distinct"], bt["p5"]) > (br["distinct"], br["p5"]):
            print("The temporal prior beats plain ridge at matched lambda.")
        else:
            print("Plain ridge beats the temporal prior. The temporal "
                  "structure is not the active ingredient.")

    base = results[0]
    print("\ncontrol (lam = 0): distinct %d, rho %+.3f, P@5 %.2f"
          % (base["distinct"], base["rho"], base["p5"]))
    best = max(results[1:], key=lambda r: (r["distinct"], -r["rho"]))
    print("best prior (lam = %.0e): distinct %d, rho %+.3f, P@5 %.2f"
          % (best["lambda"], best["distinct"], best["rho"], best["p5"]))
    if best["distinct"] > base["distinct"] or best["rho"] < base["rho"] - 0.05:
        print("\nThe prior changes the answer at the same cost. Worth pursuing.")
    else:
        print("\nThe prior does not help at this budget. Recorded as a "
              "negative result.")

    json.dump({"control_ok": True, "control_gap": gap, "n_samples": NSAMPLES,
               "M": W * F, "results": results},
              open(OUT / "smooth_patched.json", "w"), indent=2)
    print("\nsaved %s" % (OUT / "smooth_patched.json"))


if __name__ == "__main__":
    main()
