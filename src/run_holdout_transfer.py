"""Does a fleet's explanation hold on a robot the fleet never saw?

Every result so far trains and explains on the same machines. The fleet-size
curve evaluated the four-robot federation on those same four robots' windows,
and each lone robot on its own. So "the explanation recovers the side" has
always meant "on hardware the model was trained on".

That is not the deployment case. A fleet in service gains a robot, and the
question becomes whether the model the other robots built explains the new one
correctly. A classifier that transfers is routine. An explanation that
transfers is a different claim, and nothing here has tested it.

Leave one robot out. Train a federation on three, then measure the side signal
twice with the same model and the same measure:

    seen      windows from the three robots the federation trained on
    unseen    windows from the held-out robot

Three of the four federations already exist from the fleet-size run, so only
one needs training.

The risk, stated plainly: these are four units of the same product from one
lab, recorded in the same sessions. They may be alike enough that transfer is
trivial and the answer is a null. A null is still worth having, because the
thesis currently implies transfer without testing it, and that implication
should either be earned or removed.

Reading the result:

    seen and unseen alike       the explanation is about the fault, not the
                                machine, and the fleet claim extends to new
                                hardware
    unseen clearly worse        fleet explanations are fleet-specific, which
                                is a real limitation and a useful warning
    unseen better              the held-out robot is easier, not a transfer
                                effect; check its lone-robot numbers before
                                claiming anything

The window counts are matched between the two populations so the comparison is
not about one side having more data. The thumbtack fault is the control.

Usage:
    python -I src/run_holdout_transfer.py [n_windows_per_side]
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

    tr_clients = client_ids[idx_train]
    y_train = y_all[idx_train]
    client_X = [X_all[idx_train][tr_clients == k] for k in range(n_clients)]
    client_y = [y_train[tr_clients == k] for k in range(n_clients)]

    ct = Counter(y_train.tolist())
    total = sum(ct.values())
    cw = torch.tensor([total / (NC * ct[c]) for c in range(NC)],
                      dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=cw)

    def new_model():
        return LSTMClassifier(F, 128, 2, NC, 0.3)

    def predict_with(m, X):
        with torch.no_grad():
            return torch.softmax(
                m(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    def train_fed(sub):
        sizes = np.array([len(client_X[k]) for k in sub], dtype=np.float64)
        wsz = sizes / sizes.sum()
        loaders = [DataLoader(
            TensorDataset(torch.tensor(client_X[k], dtype=torch.float32),
                          torch.tensor(client_y[k], dtype=torch.long)),
            batch_size=128, shuffle=True) for k in sub]
        torch.manual_seed(SEED)
        g = new_model()
        for _ in range(ROUNDS):
            gstate = g.state_dict()
            cstates = []
            for li in range(len(sub)):
                loc = new_model()
                loc.load_state_dict(copy.deepcopy(gstate))
                opt = torch.optim.Adam(loc.parameters(), lr=1e-3)
                loc.train()
                for _ in range(LOCAL_EPOCHS):
                    for xb, yb in loaders[li]:
                        opt.zero_grad()
                        loss = criterion(loc(xb), yb)
                        loss.backward()
                        opt.step()
                cstates.append(loc.state_dict())
            ns = {}
            for key in gstate:
                if gstate[key].dtype.is_floating_point:
                    ns[key] = torch.stack(
                        [cs[key].float() * w
                         for cs, w in zip(cstates, wsz)]).sum(dim=0).to(
                             gstate[key].dtype)
                else:
                    ns[key] = cstates[0][key]
            g.load_state_dict(ns)
        g.eval()
        return g

    # ---- the four leave-one-out federations --------------------------------
    models, held = {}, {}
    for out_k in range(n_clients):
        sub = tuple(k for k in range(n_clients) if k != out_k)
        path = OUT / ("lstm_weights_fleet_%s.pth" % "".join(map(str, sub)))
        if path.exists():
            m = new_model()
            m.load_state_dict(torch.load(path))
            m.eval()
            print("hold out rob_%02d  train on %-11s cached"
                  % (out_k, str(sub)), flush=True)
        else:
            t0 = time.time()
            m = train_fed(sub)
            torch.save(m.state_dict(), path)
            print("hold out rob_%02d  train on %-11s %.0fs"
                  % (out_k, str(sub), time.time() - t0), flush=True)
        models[out_k] = m
        held[out_k] = sub

    print("\naccuracy, seen robots against the held-out robot")
    print("%-10s %10s %10s %8s" % ("held out", "seen", "unseen", "drop"))
    accs = {}
    for out_k in range(n_clients):
        s = np.where(np.isin(client_of, held[out_k]))[0]
        u = np.where(client_of == out_k)[0]
        a_s = float(accuracy_score(
            yte[s], predict_with(models[out_k], Xte[s]).argmax(axis=1)))
        a_u = float(accuracy_score(
            yte[u], predict_with(models[out_k], Xte[u]).argmax(axis=1)))
        accs[out_k] = (a_s, a_u)
        print("%-10s %10.4f %10.4f %+8.4f"
              % ("rob_%02d" % out_k, a_s, a_u, a_u - a_s))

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

    rng = np.random.default_rng(31)
    picks = {}
    for lab in sorted(SIDES):
        for out_k in range(n_clients):
            for tag, pool_clients in (("unseen", (out_k,)),
                                      ("seen", held[out_k])):
                sel = {}
                for s in ("L", "R"):
                    pool = np.where((yte == lab) & (side_of == s)
                                    & np.isin(client_of, pool_clients))[0]
                    sel[s] = (rng.choice(pool, min(n_ex, len(pool)),
                                         replace=False) if len(pool) else pool)
                picks[(lab, out_k, tag)] = sel

    results = {"n_ex": n_ex, "rounds": ROUNDS,
               "accuracy": {str(k): list(v) for k, v in accs.items()},
               "cells": []}

    print("\n" + "=" * 78)
    print("SIDE SIGNAL ON SEEN ROBOTS AGAINST THE HELD-OUT ROBOT")
    print("same model, same measure, matched window counts. * is p < 0.05.")
    print("=" * 78)

    for mname, fn in METHODS:
        print("\n--- %s ---" % mname)
        for lab in sorted(SIDES):
            print("%s" % names[lab])
            print("   %-10s %12s %12s %10s"
                  % ("held out", "seen", "unseen", "difference"))
            ds, du = [], []
            for out_k in range(n_clients):
                row = {}
                for tag in ("seen", "unseen"):
                    sel = picks[(lab, out_k, tag)]
                    if not len(sel["L"]) or not len(sel["R"]):
                        row[tag] = None
                        continue
                    a = fn(models[out_k], sel["L"], lab)
                    b = fn(models[out_k], sel["R"], lab)
                    if len(a) < 3 or len(b) < 3:
                        row[tag] = None
                        continue
                    d = float(np.mean(b) - np.mean(a))
                    p = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
                    row[tag] = (d, p)
                    results["cells"].append(
                        {"method": mname, "fault": names[lab],
                         "held_out": out_k, "population": tag,
                         "dLI": d, "p": p})
                if row.get("seen") and row.get("unseen"):
                    ds.append(row["seen"][0])
                    du.append(row["unseen"][0])
                    print("   %-10s %10.3f%s %10.3f%s %10.3f"
                          % ("rob_%02d" % out_k,
                             row["seen"][0], "*" if row["seen"][1] < 0.05
                             else " ",
                             row["unseen"][0], "*" if row["unseen"][1] < 0.05
                             else " ",
                             row["unseen"][0] - row["seen"][0]))
            if ds:
                t = stats.ttest_rel(du, ds)
                print("   %-10s %10.3f  %10.3f  %10.3f   paired p=%.4g"
                      % ("mean", float(np.mean(ds)), float(np.mean(du)),
                         float(np.mean(du) - np.mean(ds)), t.pvalue))
                results["cells"].append(
                    {"method": mname, "fault": names[lab], "summary": True,
                     "seen_mean": float(np.mean(ds)),
                     "unseen_mean": float(np.mean(du)),
                     "paired_p": float(t.pvalue)})

    json.dump(results, open(OUT / "holdout_transfer.json", "w"), indent=2,
              default=float)
    print("\nsaved %s" % (OUT / "holdout_transfer.json"))


if __name__ == "__main__":
    main()
