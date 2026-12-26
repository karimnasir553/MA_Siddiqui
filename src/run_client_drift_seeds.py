"""Is the local-training drift real, or is it training noise?

run_client_drift.py trained one model per client and found that locally
trained models recover less of the physical side signal than the federated
model does, at equal or better accuracy. With one seed per client, that
difference could be two things: real heterogeneity between the robots, or the
luck of a single initialisation. A reviewer asks this first, so it gets
answered first.

Three seeds per client, twelve local models in all. The same window picks as
the single-seed run (the generator is seeded identically), so the numbers line
up cell for cell with the federated and central arms already measured there.

Two questions, and they are separable:

    does the effect survive?   the mean dLI per fault, averaged over seeds,
                               compared against the federated arm
    what drives the spread?    sd across seeds within one client, against sd
                               across clients after averaging out the seed

If the seed sd is as large as the client sd, the client-to-client differences
in the first run were noise and only the drop in the mean survives. If the
client sd is clearly larger, the robots really do differ. Either answer is
usable; they support different sentences.

Usage:
    python -I src/run_client_drift_seeds.py [n_windows_per_side] [seeds]
"""

import json
import pathlib
import sys
import time
import warnings
from collections import Counter

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

warnings.filterwarnings("ignore")

import shap  # noqa: E402
import timeshap.explainer as tsx  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402

from src.models.fedavg import fedavg_train  # noqa: E402
from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

WIN_NSAMPLES = 512
N_BLOCKS = 6
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
ROUNDS, LOCAL_EPOCHS = 50, 2

PAIRS = [("wheel_vels_velocity_left", "wheel_vels_velocity_right"),
         ("wheel_status_current_ma_left", "wheel_status_current_ma_right"),
         ("wheel_status_pwm_left", "wheel_status_pwm_right")]

SIDES = {
    2: {"left_load_2.5kg": "L", "right_load_2.5kg": "R"},
    3: {"Left Wheel Cable": "L", "Right Wheel Cable": "R"},
    4: {"left_wheel": "L", "right_wheel": "R"},
}


def lateralization(feat, fc):
    left = sum(feat[fc.index(a)] for a, _ in PAIRS)
    right = sum(feat[fc.index(b)] for _, b in PAIRS)
    tot = left + right
    return float((right - left) / tot) if tot > 0 else np.nan


def main():
    from sklearn.model_selection import train_test_split

    n_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 \
        else [42, 43, 44]

    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    names = [meta["class_names"][str(i)] for i in range(meta["num_classes"])]
    y_all = np.load(DATA / "targets.npy").astype(np.int64)
    X_all = np.load(DATA / "data.npy").astype(np.float32)
    sessions = json.loads((DATA / "window_session_names.json").read_text())
    client_ids = np.load(OUT / "client_ids.npy")

    idx_train, idx_test = train_test_split(
        np.arange(len(y_all)), test_size=0.2, random_state=42, stratify=y_all)
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    Xtr = np.load(OUT / "X_train.npy")
    NC, W, F = meta["num_classes"], Xte.shape[1], Xte.shape[2]

    side_of = np.array([SIDES.get(int(y_all[j]), {}).get(
        sessions[j].split("/")[2], "") for j in idx_test])
    client_of = client_ids[idx_test]
    n_clients = int(client_ids.max()) + 1

    tr_clients = client_ids[idx_train]
    y_train = y_all[idx_train]
    client_X = [X_all[idx_train][tr_clients == k] for k in range(n_clients)]
    client_y = [y_train[tr_clients == k] for k in range(n_clients)]

    ct = Counter(y_train.tolist())
    total = sum(ct.values())
    cw = torch.tensor([total / (NC * ct[c]) for c in range(NC)],
                      dtype=torch.float32)

    def load_weights(path):
        m = LSTMClassifier(F, 128, 2, NC, 0.3)
        m.load_state_dict(torch.load(path))
        m.eval()
        return m

    print("local models: %d clients x %d seeds" % (n_clients, len(seeds)))
    models, acc = {}, {}
    for sd in seeds:
        for k in range(n_clients):
            # seed 42 was cached by the single-seed run under the old name
            cache = (OUT / ("lstm_weights_local_c%d.pth" % k) if sd == 42
                     else OUT / ("lstm_weights_local_c%d_s%d.pth" % (k, sd)))
            if cache.exists():
                models[(sd, k)] = load_weights(cache)
                print("  seed %d rob_%02d  cached" % (sd, k), flush=True)
            else:
                t0 = time.time()
                m, _, _ = fedavg_train(
                    [client_X[k]], [client_y[k]], input_size=F,
                    num_classes=NC, hidden_size=128, num_layers=2,
                    dropout=0.3, lr=1e-3, rounds=ROUNDS,
                    local_epochs=LOCAL_EPOCHS, batch_size=128,
                    class_weights=cw, seed=sd, verbose=False)
                m.eval()
                torch.save(m.state_dict(), cache)
                models[(sd, k)] = m
                print("  seed %d rob_%02d  %.0fs"
                      % (sd, k, time.time() - t0), flush=True)

    def predict_with(m, X):
        with torch.no_grad():
            return torch.softmax(
                m(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    print("\naccuracy on each client's own test windows")
    print("%-8s %s" % ("seed", "  ".join("rob_%02d" % k
                                         for k in range(n_clients))))
    for sd in seeds:
        cells = []
        for k in range(n_clients):
            sel = np.where(client_of == k)[0]
            a = accuracy_score(yte[sel],
                               predict_with(models[(sd, k)],
                                            Xte[sel]).argmax(axis=1))
            acc[(sd, k)] = float(a)
            cells.append("%6.3f" % a)
        print("%-8d %s" % (sd, "  ".join(cells)))
    print("federated 0.953   central 0.974   (from the single-seed run)")

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    def windowed_li(m, pick, cls):
        out = []
        for n, i in enumerate(pick):
            np.random.seed(1000 + n)
            x = Xte[i]

            def f(mask, _x=x):
                mask = np.asarray(mask)
                keep = np.repeat((mask > 0.5).reshape(len(mask), N_BLOCKS, F),
                                 bl, axis=1)
                return predict_with(m, np.where(
                    keep, np.broadcast_to(_x, keep.shape), mean_window))

            ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                      link="identity")
            s = np.array(ex.shap_values(np.ones(n_units),
                                        nsamples=WIN_NSAMPLES, l1_reg=0,
                                        silent=True))
            if s.ndim == 3:
                s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
            elif s.ndim == 2 and s.shape[0] == n_units:
                s = s.T
            v = np.abs(s[cls]).reshape(N_BLOCKS, F).sum(axis=0)
            out.append(lateralization(v, fc))
        return [v for v in out if np.isfinite(v)]

    def timeshap_li(m, pick, cls):
        def fm(a):
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 2:
                a = a[None]
            return predict_with(m, a)[:, cls].reshape(-1, 1)
        out = []
        for i in pick:
            try:
                _, pr = tsx.local_pruning(fm, Xte[i:i + 1], {"tol": TS_TOL},
                                          ts_baseline, 0, "entity")
                fe = tsx.local_feat(fm, Xte[i:i + 1],
                                    {"rs": TS_RS, "nsamples": TS_NSAMPLES},
                                    0, "entity", ts_baseline, int(pr))
                sc = [c for c in fe.columns if "shap" in c.lower()][0]
                ncol = [c for c in fe.columns if "feat" in c.lower()][0]
                v = np.zeros(F)
                for _, r in fe.iterrows():
                    lab = str(r[ncol])
                    if "pruned" in lab.lower():
                        continue
                    j = fc.index(lab) if lab in fc else -1
                    if j < 0:
                        dg = "".join(c for c in lab if c.isdigit())
                        j = int(dg) if dg else -1
                    if 0 <= j < F:
                        v[j] += abs(float(r[sc]))
                if v.sum() > 0:
                    out.append(lateralization(v, fc))
            except Exception:
                continue
        return [v for v in out if np.isfinite(v)]

    METHODS = [("windowed", windowed_li), ("timeshap", timeshap_li)]

    # identical picks to the single-seed run
    rng = np.random.default_rng(13)
    picks = {}
    for lab in sorted(SIDES):
        for k in range(n_clients):
            sel = {}
            for s in ("L", "R"):
                pool = np.where((yte == lab) & (side_of == s)
                                & (client_of == k))[0]
                sel[s] = (rng.choice(pool, min(n_ex, len(pool)),
                                     replace=False) if len(pool) else pool)
            picks[(lab, k)] = sel

    results = {"n_ex": n_ex, "seeds": seeds, "rounds": ROUNDS,
               "accuracy": {"%d|%d" % kk: v for kk, v in acc.items()},
               "cells": []}
    FED = {("windowed", 2): 0.258, ("windowed", 3): 0.472,
           ("windowed", 4): 0.001, ("timeshap", 2): 1.097,
           ("timeshap", 3): 1.139, ("timeshap", 4): -0.052}

    print("\n" + "=" * 78)
    print("LOCAL TRAINING, %d SEEDS PER CLIENT" % len(seeds))
    print("=" * 78)

    for mname, fn in METHODS:
        print("\n--- %s ---" % mname)
        print("%-18s %-6s %s   %10s %s"
              % ("fault", "seed",
                 " ".join("%9s" % ("rob_%02d" % k) for k in range(n_clients)),
                 "mean", "pass"))
        for lab in sorted(SIDES):
            grid = np.full((len(seeds), n_clients), np.nan)
            for si, sd in enumerate(seeds):
                cells, npass = [], 0
                for k in range(n_clients):
                    sel = picks[(lab, k)]
                    if not len(sel["L"]) or not len(sel["R"]):
                        cells.append("%9s" % "-")
                        continue
                    a = fn(models[(sd, k)], sel["L"], lab)
                    b = fn(models[(sd, k)], sel["R"], lab)
                    if len(a) < 3 or len(b) < 3:
                        cells.append("%9s" % "-")
                        continue
                    d = float(np.mean(b) - np.mean(a))
                    p = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
                    grid[si, k] = d
                    if p < 0.05 and d > 0:
                        npass += 1
                    cells.append("%8.3f%s" % (d, "*" if p < 0.05 else " "))
                    results["cells"].append(
                        {"method": mname, "fault": names[lab], "seed": sd,
                         "client": k, "dLI": d, "p": p})
                print("%-18s %-6d %s   %+9.3f  %d/%d"
                      % (names[lab][:17] if si == 0 else "", sd,
                         " ".join(cells), np.nanmean(grid[si]), npass,
                         n_clients), flush=True)
            # variance decomposition
            seed_sd = float(np.nanmean(np.nanstd(grid, axis=0)))
            client_sd = float(np.nanstd(np.nanmean(grid, axis=0)))
            overall = float(np.nanmean(grid))
            fed = FED.get((mname, lab))
            print("%-18s %-6s local mean %+.3f   federated %+.3f"
                  % ("", "", overall, fed if fed is not None else float("nan")))
            print("%-18s %-6s sd across seeds (within a client) %.3f   "
                  "sd across clients (seed averaged) %.3f"
                  % ("", "", seed_sd, client_sd))
            results["cells"].append(
                {"method": mname, "fault": names[lab], "summary": True,
                 "local_mean": overall, "federated_mean": fed,
                 "sd_across_seeds": seed_sd, "sd_across_clients": client_sd})

    json.dump(results, open(OUT / "client_drift_seeds.json", "w"), indent=2,
              default=float)
    print("\nsaved %s" % (OUT / "client_drift_seeds.json"))


if __name__ == "__main__":
    main()
