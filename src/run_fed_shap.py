"""Run flat KernelSHAP and windowed SHAP on one model and score discrimination.

Used to compare the centralised model with the FedAvg model under identical
attribution settings, so that any difference is attributable to the training
regime. Settings match notebooks 11 and 15 exactly.

Usage:
    python -I src/run_fed_shap.py <weights.pth> <tag>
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

N_BG, N_EX = 8, 6          # notebook 11
FLAT_NSAMPLES = 60         # notebook 11
N_BLOCKS = 6               # notebook 15
WIN_NSAMPLES = 512         # notebook 15
DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}


def discrimination(feat: np.ndarray) -> tuple[int, float]:
    """(distinct top-1 channels, mean pairwise Spearman) over per-class vectors."""
    n_classes = feat.shape[0]
    leaders = {int(np.argmax(feat[c])) for c in range(n_classes)}
    rhos = []
    for a in range(n_classes):
        for b in range(a + 1, n_classes):
            r = spearmanr(feat[a], feat[b]).correlation
            if np.isfinite(r):
                rhos.append(r)
    return len(leaders), float(np.mean(rhos))


def precision_at_k(feat: np.ndarray, feature_cols: list, gt: dict, k: int = 5) -> float:
    """Mean over fault classes of |top-k ∩ domain| / k."""
    scores = []
    for c, domain in gt.items():
        top = [feature_cols[i] for i in np.argsort(feat[c])[-k:][::-1]]
        scores.append(len(set(top) & set(domain)) / k)
    return float(np.mean(scores))


def main() -> None:
    weights_path = pathlib.Path(sys.argv[1])
    tag = sys.argv[2]

    meta = json.loads((DATA / "metadata.json").read_text())
    feature_cols = list(np.load(OUT / "feature_cols.npy", allow_pickle=True))
    X_train = np.load(OUT / "X_train.npy")
    y_train = np.load(OUT / "y_train.npy")
    X_test = np.load(OUT / "X_test.npy")
    y_test = np.load(OUT / "y_test.npy")

    n_classes = meta["num_classes"]
    window, n_feat = X_test.shape[1], X_test.shape[2]
    class_names = [meta["class_names"][str(i)] for i in range(n_classes)]
    domains = meta["fault_localization_domains"]["domains"]
    gt = {c: [f for f in domains[k] if f in feature_cols] for c, k in DOMAIN_KEY.items()}

    model = LSTMClassifier(n_feat, 128, 2, n_classes, 0.3)
    model.load_state_dict(torch.load(weights_path))
    model.eval()

    def predict(X):
        with torch.no_grad():
            t = torch.tensor(np.asarray(X, dtype=np.float32))
            return torch.softmax(model(t), dim=1).numpy()

    def predict_flat(a):
        return predict(np.asarray(a).reshape(-1, window, n_feat))

    rng = np.random.default_rng(0)
    ex_idx = {c: rng.choice(np.where(y_test == c)[0], N_EX, replace=False)
              for c in range(n_classes)}

    results = {"tag": tag, "weights": str(weights_path)}

    # ---------------- flat KernelSHAP ----------------
    print(f"[{tag}] flat KernelSHAP over {window * n_feat} units ...")
    rng_bg = np.random.default_rng(0)
    bg = np.concatenate([
        X_train[rng_bg.choice(np.where(y_train == c)[0], N_BG, replace=False)]
        for c in range(n_classes)
    ]).reshape(-1, window * n_feat)
    X_explain = np.concatenate([X_test[ex_idx[c]] for c in range(n_classes)]
                               ).reshape(-1, window * n_feat)

    t0 = time.time()
    expl = shap.KernelExplainer(predict_flat, bg, link="identity")
    sv = np.array(expl.shap_values(X_explain, nsamples=FLAT_NSAMPLES, l1_reg=0, silent=True))
    flat_secs = time.time() - t0
    if sv.shape[-1] == n_classes:
        sv = sv.transpose(2, 0, 1)
    sv4 = sv.reshape(n_classes, len(X_explain), window, n_feat)
    flat_feat = np.stack([np.abs(sv4[c]).mean(axis=(0, 1)) for c in range(n_classes)])

    d, rho = discrimination(flat_feat)
    results["flat"] = {
        "seconds": flat_secs, "units": window * n_feat, "nsamples": FLAT_NSAMPLES,
        "distinct_leaders": d, "mean_rho": rho,
        "p_at_5": precision_at_k(flat_feat, feature_cols, gt),
        "leaders": [feature_cols[int(np.argmax(flat_feat[c]))] for c in range(n_classes)],
    }
    print(f"   {flat_secs:.1f}s  distinct={d}/5  rho={rho:.3f}  "
          f"P@5={results['flat']['p_at_5']:.2f}")

    # ---------------- windowed SHAP ----------------
    block_len = window // N_BLOCKS
    n_units = N_BLOCKS * n_feat
    baseline = np.tile(X_train.mean(axis=(0, 1)), (window, 1)).astype(np.float32)
    unit_block = np.arange(n_units) // n_feat
    unit_channel = np.arange(n_units) % n_feat

    def expand(masks, x_inst):
        masks = np.asarray(masks)
        out = np.repeat(baseline[None], len(masks), axis=0).copy()
        on = masks > 0.5
        for u in range(n_units):
            sel = on[:, u]
            if not sel.any():
                continue
            b, c = unit_block[u], unit_channel[u]
            out[sel, b * block_len:(b + 1) * block_len, c] = \
                x_inst[b * block_len:(b + 1) * block_len, c]
        return out

    print(f"[{tag}] windowed SHAP over {n_units} units ...")
    bg_u = np.zeros((1, n_units))
    ins = np.ones(n_units)
    unit_scores = np.zeros((n_classes, n_units))

    t0 = time.time()
    for c in range(n_classes):
        for i in ex_idx[c]:
            x = X_test[i]
            f = lambda m, _x=x: predict(expand(m, _x))
            e = shap.KernelExplainer(f, bg_u, link="identity")
            s = np.array(e.shap_values(ins, nsamples=WIN_NSAMPLES, l1_reg=0, silent=True))
            if s.ndim == 3:
                s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(n_classes, -1)
            elif s.ndim == 2 and s.shape[0] == n_units:
                s = s.T
            unit_scores[c] += np.abs(s[c])
        unit_scores[c] /= N_EX
    win_secs = time.time() - t0

    win_feat = np.stack([unit_scores[c].reshape(N_BLOCKS, n_feat).sum(axis=0)
                         for c in range(n_classes)])
    d, rho = discrimination(win_feat)
    results["windowed"] = {
        "seconds": win_secs, "units": n_units, "nsamples": WIN_NSAMPLES,
        "distinct_leaders": d, "mean_rho": rho,
        "p_at_5": precision_at_k(win_feat, feature_cols, gt),
        "leaders": [feature_cols[int(np.argmax(win_feat[c]))] for c in range(n_classes)],
    }
    print(f"   {win_secs:.1f}s  distinct={d}/5  rho={rho:.3f}  "
          f"P@5={results['windowed']['p_at_5']:.2f}")

    np.save(OUT / f"{tag}_flat_feat.npy", flat_feat)
    np.save(OUT / f"{tag}_windowed_feat.npy", win_feat)
    np.save(OUT / f"{tag}_windowed_units.npy", unit_scores)
    json.dump(results, open(OUT / f"{tag}_shap_summary.json", "w"), indent=2)

    print(f"\n[{tag}] leaders per class")
    for c in range(n_classes):
        print(f"  {class_names[c]:<22s} flat={results['flat']['leaders'][c]:<28s} "
              f"windowed={results['windowed']['leaders'][c]}")
    print(f"\nsaved {OUT / f'{tag}_shap_summary.json'}")


if __name__ == "__main__":
    main()
