"""Time TimeSHAP on the centralised model over the same 30 windows as Table 4.8.

Table 4.8 reports attribution runtime for thirty explained windows on one CPU,
but had no row for TimeSHAP because the method was never timed. This script
fills that gap. Settings match notebook 13 (tol 0.025, nsamples 100, baseline
the training-set mean window); the only change is the window count, six per
class instead of ten, so the figure is comparable with the flat and windowed
KernelSHAP rows.

Usage:
    python src/time_timeshap.py
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import timeshap.explainer as tsx  # noqa: E402

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_EX = 6            # six per class, thirty windows in total, as in Table 4.8
TOL = 0.025         # notebook 13
NSAMPLES = 100      # notebook 13
RS = 42             # notebook 13


def col_like(df, *keys):
    for k in keys:
        for col in df.columns:
            if k in col.lower():
                return col
    raise KeyError(keys)


def main() -> None:
    meta = json.loads((DATA / "metadata.json").read_text())
    feature_cols = list(np.load(OUT / "feature_cols.npy", allow_pickle=True))
    X_train = np.load(OUT / "X_train.npy")
    X_test = np.load(OUT / "X_test.npy")
    y_test = np.load(OUT / "y_test.npy")

    n_classes = meta["num_classes"]
    window, n_feat = X_test.shape[1], X_test.shape[2]
    class_names = [meta["class_names"][str(i)] for i in range(n_classes)]

    model = LSTMClassifier(n_feat, 128, 2, n_classes, 0.3)
    model.load_state_dict(torch.load(OUT / "lstm_weights.pth"))
    model.eval()

    def make_fn(cls):
        def f(a):
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 2:
                a = a[None]
            with torch.no_grad():
                p = torch.softmax(model(torch.tensor(a)), dim=1).numpy()
            return p[:, cls].reshape(-1, 1)
        return f

    baseline = X_train.mean(axis=0, keepdims=True).astype(np.float32)

    # Same generator and draw order as run_fed_shap.py, so the explained
    # windows are the ones the other two runtimes were measured on.
    rng = np.random.default_rng(0)
    ex_idx = {c: rng.choice(np.where(y_test == c)[0], N_EX, replace=False)
              for c in range(n_classes)}

    print("timing TimeSHAP: %d classes x %d windows = %d windows"
          % (n_classes, N_EX, n_classes * N_EX))

    per_window = []
    prune_secs = 0.0
    feat_secs = 0.0
    ok = 0
    failed = 0
    kept_steps = []

    t_all = time.time()
    for c in range(n_classes):
        fn = make_fn(c)
        for i in ex_idx[c]:
            t_w = time.time()
            try:
                t0 = time.time()
                _, pr = tsx.local_pruning(fn, X_test[i:i + 1], {"tol": TOL},
                                          baseline, 0, "entity")
                prune_secs += time.time() - t0

                t0 = time.time()
                fe = tsx.local_feat(fn, X_test[i:i + 1],
                                    {"rs": RS, "nsamples": NSAMPLES},
                                    0, "entity", baseline, int(pr))
                feat_secs += time.time() - t0

                col_like(fe, "shap")
                kept_steps.append(window - abs(int(pr)))
                ok += 1
                per_window.append(time.time() - t_w)
            except Exception as e:
                failed += 1
                print("   window %d (%s) failed: %s"
                      % (i, class_names[c], type(e).__name__))
        print("  %-22s done" % class_names[c])
    total = time.time() - t_all

    out = {
        "method": "timeshap",
        "model": "central",
        "weights": "lstm_weights.pth",
        "windows_explained": n_classes * N_EX,
        "windows_ok": ok,
        "windows_failed": failed,
        "nsamples": NSAMPLES,
        "pruning_tol": TOL,
        "total_seconds": total,
        "pruning_seconds": prune_secs,
        "local_feat_seconds": feat_secs,
        "seconds_per_window_mean": float(np.mean(per_window)) if per_window else None,
        "seconds_per_window_sd": float(np.std(per_window)) if per_window else None,
        "mean_kept_timesteps": float(np.mean(kept_steps)) if kept_steps else None,
        "window_length": window,
    }

    path = OUT / "timeshap_runtime.json"
    json.dump(out, open(path, "w"), indent=2)

    print()
    print("total            : %.1f s for %d windows (%d ok, %d failed)"
          % (total, n_classes * N_EX, ok, failed))
    print("  pruning        : %.1f s" % prune_secs)
    print("  local_feat     : %.1f s" % feat_secs)
    if per_window:
        print("per window       : %.2f +- %.2f s"
              % (np.mean(per_window), np.std(per_window)))
    if kept_steps:
        print("kept timesteps   : %.1f of %d after pruning"
              % (np.mean(kept_steps), window))
    print("saved %s" % path)


if __name__ == "__main__":
    main()
