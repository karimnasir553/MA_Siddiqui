"""Does the explanation survive when each robot trains alone?

A 2026 survey of federated explainability names "explanation drift" as an open
problem: attributions can differ substantially from client to client even when
the global model's accuracy has converged. The measures proposed for it compare
clients to each other, usually by attribution distance or top-k overlap. That
kind of measure cannot separate clients that agree because they are right from
clients that agree because they are wrong together, and the survey reports no
evaluation of cross-client attribution consistency for time-series models.

This fleet can be measured against something better than mutual agreement.
Three faults were induced on both the left and the right side of the robot and
then pooled under a single class label, so the side is physically present in
the motor currents (measured at about one standard deviation of asymmetry) and
is invisible to the classifier, which never receives it as a target. Each of
the four robots recorded both sides of every lateral fault. So every client can
be asked the same question independently: does your attribution put more weight
on the channels of the faulted side?

Three training regimes, identical compute, evaluated on the same windows:

    local       client k trains on its own data alone, 50 x 2 local epochs
    federated   the FedAvg global model, 50 rounds x 2 local epochs
    central     one model on the pooled training set

For a local model, client k is evaluated only on client k's windows, which is
the deployment case where a robot learns from itself and explains itself. The
federated and central models are evaluated on each client's windows in turn.

What the comparison can show. If the locally trained models disagree with each
other, or fail the side test that the federated model passes, then averaging
weights buys explanation consistency and not only accuracy. If all three
regimes behave alike, then drift is not a threat in this fleet, and that is
worth stating too, because the survey treats it as an open risk rather than a
measured one.

Two confounds are controlled. Accuracy is reported for every model, because a
local model that simply learned less would fail the side test for an
uninteresting reason. And the SHAP background stays the global training mean in
every regime, so the only thing changing is the model: an earlier run put the
background draw at the smallest source of variance here (sd 0.025 against 0.100
for the coalition seed), so holding it fixed costs little and keeps the
comparison clean.

The thumbtack fault is the control. It was induced on one wheel but has no
left/right subgroup structure in the sessions, so no regime should find a side
there, and a regime that does is reporting noise.

Usage:
    python -I src/run_client_drift.py [n_windows_per_side_per_client]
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
ROUNDS, LOCAL_EPOCHS, SEED = 50, 2, 42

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

    # ---- the three regimes -------------------------------------------------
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

    models = {}
    print("training %d local-only models (%d rounds x %d epochs each)"
          % (n_clients, ROUNDS, LOCAL_EPOCHS))
    for k in range(n_clients):
        cache = OUT / ("lstm_weights_local_c%d.pth" % k)
        if cache.exists():
            models[("local", k)] = load_weights(cache)
            print("  rob_%02d  cached" % k, flush=True)
            continue
        t0 = time.time()
        m, _, _ = fedavg_train(
            [client_X[k]], [client_y[k]], input_size=F, num_classes=NC,
            hidden_size=128, num_layers=2, dropout=0.3, lr=1e-3,
            rounds=ROUNDS, local_epochs=LOCAL_EPOCHS, batch_size=128,
            class_weights=cw, seed=SEED, verbose=False)
        m.eval()
        torch.save(m.state_dict(), cache)
        models[("local", k)] = m
        print("  rob_%02d  %5d windows  %.0fs"
              % (k, len(client_X[k]), time.time() - t0), flush=True)

    fed_path = OUT / "lstm_weights_fedavg_r50.pth"
    models[("federated", None)] = load_weights(fed_path)
    models[("central", None)] = load_weights(OUT / "lstm_weights.pth")

    # ---- accuracy, so drift is not confounded by a weaker model ------------
    def predict_with(m, X):
        with torch.no_grad():
            return torch.softmax(
                m(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    acc = {}
    print("\naccuracy on each client's own test windows")
    print("%-12s %s   pooled" % ("regime", "  ".join("rob_%02d" % k
                                                     for k in range(n_clients))))
    for reg in ("local", "federated", "central"):
        row, cells = [], []
        for k in range(n_clients):
            m = models[(reg, k)] if reg == "local" else models[(reg, None)]
            sel = np.where(client_of == k)[0]
            a = accuracy_score(yte[sel],
                               predict_with(m, Xte[sel]).argmax(axis=1))
            acc[(reg, k)] = float(a)
            cells.append("%6.3f" % a)
        if reg == "local":
            pooled = float(np.mean([acc[(reg, k)] for k in range(n_clients)]))
            note = "  (mean of the four)"
        else:
            m = models[(reg, None)]
            pooled = float(accuracy_score(
                yte, predict_with(m, Xte).argmax(axis=1)))
            note = ""
        acc[(reg, "pooled")] = pooled
        print("%-12s %s   %.3f%s" % (reg, "  ".join(cells), pooled, note))

    # ---- attribution machinery --------------------------------------------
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

    # one fixed window pick per (client, fault), shared by all three regimes
    rng = np.random.default_rng(13)
    picks = {}
    for lab in sorted(SIDES):
        for k in range(n_clients):
            sel = {}
            for sd in ("L", "R"):
                pool = np.where((yte == lab) & (side_of == sd)
                                & (client_of == k))[0]
                sel[sd] = (rng.choice(pool, min(n_ex, len(pool)),
                                      replace=False) if len(pool) else pool)
            picks[(lab, k)] = sel

    results = {"n_ex": n_ex, "rounds": ROUNDS, "local_epochs": LOCAL_EPOCHS,
               "accuracy": {"%s|%s" % (a, b): v for (a, b), v in acc.items()},
               "cells": []}

    print("\n" + "=" * 78)
    print("SIDE TEST PER CLIENT, BY TRAINING REGIME")
    print("dLI > 0 means weight on the faulted side. * marks p < 0.05.")
    print("=" * 78)

    for mname, fn in METHODS:
        print("\n--- %s ---" % mname)
        print("%-18s %-11s %s   %12s %s"
              % ("fault", "regime",
                 " ".join("%9s" % ("rob_%02d" % k) for k in range(n_clients)),
                 "mean", "sd   pass"))
        for lab in sorted(SIDES):
            for reg in ("local", "federated", "central"):
                cells, vals = [], []
                npass = 0
                for k in range(n_clients):
                    m = (models[(reg, k)] if reg == "local"
                         else models[(reg, None)])
                    sel = picks[(lab, k)]
                    if not len(sel["L"]) or not len(sel["R"]):
                        cells.append("%9s" % "-")
                        continue
                    a = fn(m, sel["L"], lab)
                    b = fn(m, sel["R"], lab)
                    if len(a) < 3 or len(b) < 3:
                        cells.append("%9s" % "-")
                        continue
                    d = float(np.mean(b) - np.mean(a))
                    p = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
                    vals.append(d)
                    if p < 0.05 and d > 0:
                        npass += 1
                    cells.append("%8.3f%s" % (d, "*" if p < 0.05 else " "))
                    results["cells"].append(
                        {"method": mname, "fault": names[lab], "regime": reg,
                         "client": k, "dLI": d, "p": p,
                         "n_left": len(a), "n_right": len(b)})
                mu = float(np.mean(vals)) if vals else float("nan")
                sd = float(np.std(vals)) if vals else float("nan")
                print("%-18s %-11s %s   %+8.3f %7.3f   %d/%d"
                      % (names[lab][:17], reg, " ".join(cells), mu, sd,
                         npass, n_clients), flush=True)

    json.dump(results, open(OUT / "client_drift.json", "w"), indent=2,
              default=float)
    print("\nsaved %s" % (OUT / "client_drift.json"))


if __name__ == "__main__":
    main()
