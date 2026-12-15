"""Channel-by-timestep attribution grids for every method, not just one.

Only the perturbation method had a joint heatmap, because it is the only one
whose implementation happened to retain the (timestep, channel) array. The
others discard it:

    flat KernelSHAP   produces a full (60, 26) grid natively and then averages
                      it away into a per-channel vector
    windowed SHAP     produces (6, 26) over blocks, expanded here to (60, 26)
                      by repeating each block across its ten timesteps
    TimeSHAP          needs local_cell_level, which explains only the cells at
                      the intersection of its top events and top features, so
                      its grid is sparse by construction rather than full

Including the flat grid is deliberate even though its time axis is not a time
axis. Flattening assigns cell (t, j) an index and nothing more, so the figure
shows what the absence of temporal structure looks like, which is worth one
panel next to three methods that have it.

Writes <method>_joint_cls<c>.npy for each class, then make_figures.py draws
them.

Usage:
    python -I src/run_heatmaps.py
"""

import json
import pathlib
import sys
import time
import warnings

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402
import shap  # noqa: E402
import timeshap.explainer as tsx  # noqa: E402

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_BG, N_EX = 8, 6
FLAT_NSAMPLES = 60
WIN_NSAMPLES = 512
N_BLOCKS = 6
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
TS_TOP_EVENTS, TS_TOP_FEATS = 10, 8


def main():
    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]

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

    rng = np.random.default_rng(0)
    bg_flat = np.concatenate([
        Xtr[rng.choice(np.where(ytr == c)[0], N_BG, replace=False)]
        for c in range(NC)]).reshape(-1, W * F)
    ex_idx = {c: rng.choice(np.where(yte == c)[0], N_EX, replace=False)
              for c in range(NC)}

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    # ---- flat KernelSHAP: the grid exists, it is just normally averaged away
    print("flat KernelSHAP ...", flush=True)
    t0 = time.time()
    np.random.seed(1000)
    Xex = np.concatenate([Xte[ex_idx[c]] for c in range(NC)]).reshape(-1, W * F)
    e = shap.KernelExplainer(predict_flat, bg_flat, link="identity")
    sv = np.array(e.shap_values(Xex, nsamples=FLAT_NSAMPLES, l1_reg=0,
                                silent=True))
    if sv.shape[-1] == NC:
        sv = sv.transpose(2, 0, 1)
    sv4 = sv.reshape(NC, len(Xex), W, F)
    for c in range(NC):
        np.save(OUT / ("flat_joint_cls%d.npy" % c),
                np.abs(sv4[c]).mean(axis=0))          # (W, F)
    print("   %.0fs" % (time.time() - t0))

    # ---- windowed SHAP: (B, F) expanded over the block length
    print("windowed SHAP ...", flush=True)
    t0 = time.time()
    for c in range(NC):
        acc = np.zeros(n_units)
        for n, i in enumerate(ex_idx[c]):
            np.random.seed(1000 + n)
            x = Xte[i]

            def f(m, _x=x):
                m = np.asarray(m)
                keep = np.repeat((m > 0.5).reshape(len(m), N_BLOCKS, F), bl,
                                 axis=1)
                return predict(np.where(keep, np.broadcast_to(_x, keep.shape),
                                        mean_window))

            ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                      link="identity")
            s = np.array(ex.shap_values(np.ones(n_units),
                                        nsamples=WIN_NSAMPLES, l1_reg=0,
                                        silent=True))
            if s.ndim == 3:
                s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
            elif s.ndim == 2 and s.shape[0] == n_units:
                s = s.T
            acc += np.abs(s[c])
        grid = (acc / N_EX).reshape(N_BLOCKS, F)
        # repeat each block across its timesteps, divided so the total is kept
        np.save(OUT / ("windowed_joint_cls%d.npy" % c),
                np.repeat(grid / bl, bl, axis=0))     # (W, F)
    print("   %.0fs" % (time.time() - t0))

    # ---- perturbation following WinIT: per (timestep, channel)
    print("perturbation ...", flush=True)
    t0 = time.time()
    for c in range(NC):
        grid = np.zeros((W, F))
        for i in ex_idx[c]:
            x = Xte[i]
            for t in range(W):
                ref = x.copy()
                ref[t:] = mean_window[t:]
                p_ref = predict(ref[None])[0, c]
                batch = np.repeat(ref[None], F, axis=0)
                for j in range(F):
                    batch[j, t, j] = x[t, j]
                grid[t] += np.abs(predict(batch)[:, c] - p_ref)
        np.save(OUT / ("perturbation_joint_cls%d.npy" % c), grid / N_EX)
    print("   %.0fs" % (time.time() - t0))

    # ---- TimeSHAP cell level: sparse by construction
    print("TimeSHAP cell level ...", flush=True)
    t0 = time.time()
    ok_any = False
    for c in range(NC):
        grid = np.zeros((W, F))
        n_ok = 0

        def fm(a):
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 2:
                a = a[None]
            return predict(a)[:, c].reshape(-1, 1)

        for i in ex_idx[c]:
            try:
                _, pr = tsx.local_pruning(fm, Xte[i:i + 1], {"tol": TS_TOL},
                                          ts_baseline, 0, "entity")
                ev = tsx.local_event(fm, Xte[i:i + 1],
                                     {"rs": TS_RS, "nsamples": TS_NSAMPLES},
                                     0, "entity", ts_baseline, int(pr))
                fe = tsx.local_feat(fm, Xte[i:i + 1],
                                    {"rs": TS_RS, "nsamples": TS_NSAMPLES},
                                    0, "entity", ts_baseline, int(pr))
                cd = {"rs": TS_RS, "nsamples": TS_NSAMPLES,
                      "top_x_events": TS_TOP_EVENTS,
                      "top_x_feats": TS_TOP_FEATS}
                ce = tsx.local_cell_level(fm, Xte[i:i + 1], cd, ev, fe,
                                          0, "entity", ts_baseline, int(pr))
                scol = [x for x in ce.columns if "shap" in x.lower()][0]
                ecol = [x for x in ce.columns if "event" in x.lower()][0]
                fcol = [x for x in ce.columns if "feat" in x.lower()][0]
                for _, r in ce.iterrows():
                    el, fl = str(r[ecol]), str(r[fcol])
                    if "pruned" in el.lower() or "other" in el.lower():
                        continue
                    if "pruned" in fl.lower() or "other" in fl.lower():
                        continue
                    ed = "".join(ch for ch in el if ch.isdigit() or ch == "-")
                    if not ed:
                        continue
                    t = W + int(ed) if int(ed) < 0 else int(ed)
                    j = fc.index(fl) if fl in fc else -1
                    if j < 0:
                        fd = "".join(ch for ch in fl if ch.isdigit())
                        j = int(fd) if fd else -1
                    if 0 <= t < W and 0 <= j < F:
                        grid[t, j] += abs(float(r[scol]))
                n_ok += 1
            except Exception as ex2:
                print("     window %d failed: %s" % (i, type(ex2).__name__))
        if n_ok:
            np.save(OUT / ("timeshap_joint_cls%d.npy" % c), grid / n_ok)
            ok_any = True
        print("   class %d: %d/%d windows" % (c, n_ok, N_EX), flush=True)
    print("   %.0fs" % (time.time() - t0))
    if not ok_any:
        print("   TimeSHAP cell level produced nothing; its heatmap will be "
              "skipped and that is worth reporting rather than hiding.")

    print("\nsaved joint grids to %s" % OUT)


if __name__ == "__main__":
    main()
