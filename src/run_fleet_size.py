"""Does the explanation's grip on the physics scale with fleet size?

run_client_drift.py compared two points: one robot training alone, and four
robots training together. On the weakest fault the lone robots recovered about
half the side signal while classifying slightly better, and the difference was
significant across three seeds and two attribution methods.

Two points are a contrast. They do not say whether the fleet is doing what the
explanation offered for them claims: that a single unit can fit a fault using
quirks peculiar to its own motors, and that adding units removes that option
because nothing unit-specific survives averaging. If that is the mechanism,
two robots should land between one and four. If two robots already look like
four, something else is going on and the story needs replacing.

So the curve gets filled in. Federations of one, two, three and four robots,
each trained with the same per-client budget of 50 rounds at 2 local epochs,
all at seed 42. Several subsets at each size, because a single pair could be a
lucky or unlucky combination of machines:

    1 robot    (0,) (1,) (2,) (3,)          already trained, reused
    2 robots   (0,1) (2,3) (0,2)
    3 robots   (0,1,2) (1,2,3) (0,2,3)
    4 robots   (0,1,2,3)                    already trained, reused

Evaluation holds the statistical power fixed. For every subset, 15 windows per
side are drawn from the pooled test windows of the robots in that subset, so a
federation of one is tested on as many windows as a federation of four. Without
that, the small federations would fail the t-test for want of data rather than
for want of signal.

The SHAP background stays the global training mean everywhere, as in the
earlier runs, so the model is the only thing that changes along the curve.

Reading the result. A rising curve supports the diversity account and turns a
single comparison into a dose response, which is much harder to explain away.
A flat curve after the first step says two robots are enough and the mechanism
is not about accumulating diversity. A non-monotonic curve says the subsets
differ more than the sizes do, and then only the endpoints are trustworthy.

The thumbtack fault is the control: no fleet size should find a side there.

Usage:
    python -I src/run_fleet_size.py [n_windows_per_side]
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

SUBSETS = [(0,), (1,), (2,), (3,),
           (0, 1), (2, 3), (0, 2),
           (0, 1, 2), (1, 2, 3), (0, 2, 3),
           (0, 1, 2, 3)]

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

    def load_weights(path):
        m = LSTMClassifier(F, 128, 2, NC, 0.3)
        m.load_state_dict(torch.load(path))
        m.eval()
        return m

    def cache_for(sub):
        if len(sub) == 1:
            return OUT / ("lstm_weights_local_c%d.pth" % sub[0])
        if len(sub) == n_clients:
            return OUT / "lstm_weights_fedavg_r50.pth"
        return OUT / ("lstm_weights_fleet_%s.pth" % "".join(map(str, sub)))

    print("federations: %s" % ", ".join(
        "%d{%s}" % (len(s), ",".join(map(str, s))) for s in SUBSETS))
    models = {}
    for sub in SUBSETS:
        path = cache_for(sub)
        if path.exists():
            models[sub] = load_weights(path)
            print("  %-12s cached" % str(sub), flush=True)
            continue
        t0 = time.time()
        m, _, _ = fedavg_train(
            [client_X[k] for k in sub], [client_y[k] for k in sub],
            input_size=F, num_classes=NC, hidden_size=128, num_layers=2,
            dropout=0.3, lr=1e-3, rounds=ROUNDS, local_epochs=LOCAL_EPOCHS,
            batch_size=128, class_weights=cw, seed=SEED, verbose=False)
        m.eval()
        torch.save(m.state_dict(), path)
        models[sub] = m
        print("  %-12s %.0fs" % (str(sub), time.time() - t0), flush=True)

    def predict_with(m, X):
        with torch.no_grad():
            return torch.softmax(
                m(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    print("\naccuracy on the pooled test windows of the robots in the "
          "federation")
    acc = {}
    for sub in SUBSETS:
        sel = np.where(np.isin(client_of, sub))[0]
        a = float(accuracy_score(
            yte[sel], predict_with(models[sub], Xte[sel]).argmax(axis=1)))
        acc[sub] = a
        print("  %d robots %-12s %.3f  (%d windows)"
              % (len(sub), str(sub), a, len(sel)))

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

    # fixed power: n_ex per side drawn from the federation's pooled windows
    rng = np.random.default_rng(77)
    picks = {}
    for lab in sorted(SIDES):
        for sub in SUBSETS:
            sel = {}
            for s in ("L", "R"):
                pool = np.where((yte == lab) & (side_of == s)
                                & np.isin(client_of, sub))[0]
                sel[s] = (rng.choice(pool, min(n_ex, len(pool)),
                                     replace=False) if len(pool) else pool)
            picks[(lab, sub)] = sel

    results = {"n_ex": n_ex, "rounds": ROUNDS, "seed": SEED,
               "subsets": [list(s) for s in SUBSETS],
               "accuracy": {"".join(map(str, k)): v for k, v in acc.items()},
               "cells": []}

    print("\n" + "=" * 78)
    print("SIDE SIGNAL AGAINST FLEET SIZE")
    print("dLI > 0 means weight on the faulted side. * marks p < 0.05.")
    print("=" * 78)

    for mname, fn in METHODS:
        print("\n--- %s ---" % mname)
        for lab in sorted(SIDES):
            print("%s" % names[lab])
            by_size = {}
            for sub in SUBSETS:
                sel = picks[(lab, sub)]
                if not len(sel["L"]) or not len(sel["R"]):
                    continue
                a = fn(models[sub], sel["L"], lab)
                b = fn(models[sub], sel["R"], lab)
                if len(a) < 3 or len(b) < 3:
                    continue
                d = float(np.mean(b) - np.mean(a))
                p = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
                by_size.setdefault(len(sub), []).append(d)
                print("   %d robots %-12s %+7.3f%s  p=%.4g  (nL=%d nR=%d)"
                      % (len(sub), str(sub), d, "*" if p < 0.05 else " ",
                         p, len(a), len(b)), flush=True)
                results["cells"].append(
                    {"method": mname, "fault": names[lab],
                     "subset": list(sub), "size": len(sub),
                     "dLI": d, "p": p})
            print("   %-22s %s" % ("curve by fleet size:",
                                  "   ".join(
                                      "%d: %+.3f" % (k, float(np.mean(v)))
                                      for k, v in sorted(by_size.items()))))
            sizes = sorted(by_size)
            mus = [float(np.mean(by_size[k])) for k in sizes]
            mono = all(mus[i] <= mus[i + 1] for i in range(len(mus) - 1))
            print("   %-22s %s" % ("monotonic rising:", "yes" if mono
                                   else "no"))
            results["cells"].append(
                {"method": mname, "fault": names[lab], "summary": True,
                 "curve": {str(k): float(np.mean(by_size[k]))
                           for k in sizes}, "monotonic": bool(mono)})

    json.dump(results, open(OUT / "fleet_size.json", "w"), indent=2,
              default=float)
    print("\nsaved %s" % (OUT / "fleet_size.json"))


if __name__ == "__main__":
    main()
