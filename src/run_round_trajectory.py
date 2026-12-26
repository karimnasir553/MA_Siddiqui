"""When does the explanation finish training, and is it when accuracy does?

The federated explainability survey names the open problem as attributions
varying "across clients and federated rounds". The fleet-size work covered the
client axis: the side signal rises with the number of robots in the
federation, on the fault whose physical signal is weakest. The round axis is
untouched, and it carries a practical question the client axis does not.

FedAvg accuracy usually plateaus well before the round budget runs out, which
is what makes early stopping attractive. Nobody has asked whether the
explanation plateaus at the same time. If the side signal keeps climbing after
accuracy has flattened, then stopping on accuracy throws away explanation
quality and leaves no trace in the metric people watch.

So this trains one federation for the full fifty rounds, keeps a checkpoint
every five, and measures two things at each: accuracy on the test windows, and
the side signal that the training never sees.

    accuracy          what you would stop on
    side signal       what stopping might cost you

The side labels stay outside training, as before. Three of the faults were
induced on both wheels and pooled under one label, so the side lives in the
motor current and never reaches the classifier as a target.

Three outcomes and what each would mean:

    both plateau together     early stopping is safe, and the answer is a
                              clean null worth one sentence
    signal still rising       stopping on accuracy costs explanation quality,
                              which is advice rather than a measurement
    signal peaks then falls   there is a best round for explanation that is
                              not the best round for accuracy, which is the
                              most useful outcome and the least likely

The thumbtack fault is the control: no round should find a side there, and a
round that does is reporting noise rather than a trajectory.

Usage:
    python -I src/run_round_trajectory.py [n_windows_per_side] [every]
"""

import copy
import json
import pathlib
import sys
import time
import warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"
CKPT = OUT / "round_ckpt"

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
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 5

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
    n_clients = int(client_ids.max()) + 1

    tr_clients = client_ids[idx_train]
    y_train = y_all[idx_train]
    client_X = [X_all[idx_train][tr_clients == k] for k in range(n_clients)]
    client_y = [y_train[tr_clients == k] for k in range(n_clients)]
    sizes = np.array([len(x) for x in client_X], dtype=np.float64)
    wsize = sizes / sizes.sum()

    ct = Counter(y_train.tolist())
    total = sum(ct.values())
    cw = torch.tensor([total / (NC * ct[c]) for c in range(NC)],
                      dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=cw)
    loaders = [DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32),
                                        torch.tensor(y, dtype=torch.long)),
                          batch_size=128, shuffle=True)
               for x, y in zip(client_X, client_y)]

    def new_model():
        return LSTMClassifier(F, 128, 2, NC, 0.3)

    def predict_with(m, X):
        with torch.no_grad():
            return torch.softmax(
                m(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    # ---- train once, keeping checkpoints -----------------------------------
    CKPT.mkdir(exist_ok=True)
    marks = list(range(every, ROUNDS + 1, every))
    missing = [r for r in marks
               if not (CKPT / ("fedavg_r%02d.pth" % r)).exists()]
    acc_path = OUT / "round_accuracy.json"

    if missing:
        torch.manual_seed(SEED)
        g = new_model()
        acc_by_round = {}
        t0 = time.time()
        print("training %d rounds, checkpoint every %d" % (ROUNDS, every))
        for rnd in range(1, ROUNDS + 1):
            gstate = g.state_dict()
            cstates = []
            for k in range(n_clients):
                loc = new_model()
                loc.load_state_dict(copy.deepcopy(gstate))
                opt = torch.optim.Adam(loc.parameters(), lr=1e-3)
                loc.train()
                for _ in range(LOCAL_EPOCHS):
                    for xb, yb in loaders[k]:
                        opt.zero_grad()
                        loss = criterion(loc(xb), yb)
                        loss.backward()
                        opt.step()
                cstates.append(loc.state_dict())
            new_state = {}
            for key in gstate:
                if gstate[key].dtype.is_floating_point:
                    new_state[key] = torch.stack(
                        [cs[key].float() * w
                         for cs, w in zip(cstates, wsize)]).sum(dim=0).to(
                             gstate[key].dtype)
                else:
                    new_state[key] = cstates[0][key]
            g.load_state_dict(new_state)
            g.eval()
            a = float(accuracy_score(
                yte, predict_with(g, Xte).argmax(axis=1)))
            acc_by_round[rnd] = a
            if rnd % every == 0:
                torch.save(g.state_dict(), CKPT / ("fedavg_r%02d.pth" % rnd))
                print("  round %2d  acc %.4f  (%.0fs)"
                      % (rnd, a, time.time() - t0), flush=True)
        json.dump(acc_by_round, open(acc_path, "w"), indent=2)
    else:
        acc_by_round = {int(k): v for k, v in
                        json.load(open(acc_path)).items()}
        print("checkpoints cached")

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

    rng = np.random.default_rng(13)
    picks = {}
    for lab in sorted(SIDES):
        sel = {}
        for s in ("L", "R"):
            pool = np.where((yte == lab) & (side_of == s))[0]
            sel[s] = rng.choice(pool, min(n_ex, len(pool)), replace=False)
        picks[lab] = sel

    results = {"n_ex": n_ex, "every": every, "rounds": ROUNDS,
               "accuracy_by_round": acc_by_round, "cells": []}

    print("\n" + "=" * 78)
    print("SIDE SIGNAL ALONG THE FEDERATED TRAJECTORY")
    print("accuracy is what you would stop on; dLI is what that might cost")
    print("=" * 78)

    for mname, fn in METHODS:
        print("\n--- %s ---" % mname)
        print("%6s %9s %s" % ("round", "accuracy",
                              "  ".join("%18s" % names[l][:17]
                                        for l in sorted(SIDES))))
        traj = {l: [] for l in sorted(SIDES)}
        for r in marks:
            m = new_model()
            m.load_state_dict(torch.load(CKPT / ("fedavg_r%02d.pth" % r)))
            m.eval()
            cells = []
            for lab in sorted(SIDES):
                a = fn(m, picks[lab]["L"], lab)
                b = fn(m, picks[lab]["R"], lab)
                if len(a) < 3 or len(b) < 3:
                    cells.append("%18s" % "-")
                    traj[lab].append(np.nan)
                    continue
                d = float(np.mean(b) - np.mean(a))
                p = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
                traj[lab].append(d)
                cells.append("%16.3f%s" % (d, "*" if p < 0.05 else " "))
                results["cells"].append(
                    {"method": mname, "fault": names[lab], "round": r,
                     "dLI": d, "p": p, "accuracy": acc_by_round.get(r)})
            print("%6d %9.4f %s"
                  % (r, acc_by_round.get(r, float("nan")),
                     "  ".join(cells)), flush=True)

        # where each curve settles, against where accuracy settles
        accs = [acc_by_round[r] for r in marks]
        final_a = accs[-1]
        a_plateau = next((marks[i] for i, v in enumerate(accs)
                          if abs(v - final_a) <= 0.005), marks[-1])
        print("\n  accuracy reaches within 0.005 of its final value at round "
              "%d" % a_plateau)
        for lab in sorted(SIDES):
            v = np.array(traj[lab], dtype=float)
            if np.all(np.isnan(v)):
                continue
            fin = v[-1]
            if abs(fin) < 0.05:
                print("  %-18s stays near zero throughout (control)"
                      % names[lab][:17])
                continue
            idx = next((marks[i] for i in range(len(v))
                        if np.isfinite(v[i]) and abs(v[i] - fin)
                        <= 0.1 * abs(fin)), marks[-1])
            peak = marks[int(np.nanargmax(v))]
            print("  %-18s within 10%% of final at round %d, peak at round %d"
                  % (names[lab][:17], idx, peak))
            results["cells"].append(
                {"method": mname, "fault": names[lab], "summary": True,
                 "accuracy_plateau_round": a_plateau,
                 "dLI_settle_round": idx, "dLI_peak_round": peak,
                 "trajectory": [None if not np.isfinite(x) else float(x)
                                for x in v]})

    json.dump(results, open(OUT / "round_trajectory.json", "w"), indent=2,
              default=float)
    print("\nsaved %s" % (OUT / "round_trajectory.json"))


if __name__ == "__main__":
    main()
