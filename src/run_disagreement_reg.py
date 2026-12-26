"""Can the fleet teach the model which of its own sensors not to trust?

The fleet-size work says a model trained on one robot recovers less of the
physical side signal than a model averaged over four, while classifying at
least as well. The account offered for that is diversity: a single unit can
fit a fault through quirks peculiar to its own motors, and averaging removes
that option because nothing unit-specific survives it.

If that account is right, the quirks are findable without any ground truth.
A channel that several robots disagree about, in the sense that their local
attributions give it very different weight, is a channel whose usefulness is
particular to one machine. A channel they agree about is one the fault itself
drives. Disagreement localises the problem, and disagreement is computable
inside the federation from quantities the thesis already argues can be shared:
one normalised 26-number vector per client.

So this trains the model against its own disagreement.

    1. plain FedAvg for a warmup, so there is a model worth explaining
    2. each client computes a local per-channel attribution on its own windows
       (mean absolute input gradient of the predicted logit, summed over
       timesteps, averaged over a subsample, normalised to sum to one)
    3. the server takes the spread across clients, per channel
    4. for the remaining rounds every client adds a penalty on the input
       weights of the channels with the most spread, so the model is pushed
       off the sensors the fleet cannot agree about
    5. the spread is recomputed every few rounds as the model moves

The penalty lands on column j of the LSTM's weight_ih_l0, which is the only
place channel j enters the network, so the weighting is exact rather than a
proxy.

Why the test is not circular: the method never touches the side labels. It
uses only cross-client disagreement, which a real fleet has. The side signal
stays outside the training loop and is measured afterwards, so an improvement
in it is not something the method was fitted to produce.

Four arms, all branching from the same warmup checkpoint so the penalty is the
only difference, and three of the four exist to make the first one falsifiable:

    plain          no penalty, the control
    disagreement   penalty weighted by cross-client spread, the method
    uniform        the same total penalty spread evenly over all channels
    inverted       the penalty aimed at the channels the clients agree about

If uniform matches disagreement, this is ordinary weight decay and the idea is
empty. If inverted matches it, the spread carries no information and the
weighting is decoration. Both have to lose.

Usage:
    python -I src/run_disagreement_reg.py [lambda] [n_windows_per_side]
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
WARMUP, TOTAL_ROUNDS, LOCAL_EPOCHS, SEED = 20, 50, 2, 42
GRAD_SUBSAMPLE = 200          # windows per client per disagreement estimate
REFRESH = 10                  # rounds between re-estimates
ARMS = ["plain", "disagreement", "uniform", "inverted"]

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


def local_channel_attribution(model, X, rng, n=GRAD_SUBSAMPLE):
    """Mean |d logit / d input| per channel, on this client's own windows.

    Cheap enough to run inside the training loop, unlike SHAP. One backward
    pass per window. Returns a vector that sums to one, so clients with
    different gradient scales stay comparable.
    """
    model.eval()
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    xb = torch.tensor(X[idx], dtype=torch.float32, requires_grad=True)
    logits = model(xb)
    picked = logits.gather(1, logits.argmax(dim=1, keepdim=True)).sum()
    picked.backward()
    g = xb.grad.abs().sum(dim=1).mean(dim=0).detach().numpy()  # (F,)
    s = g.sum()
    return g / s if s > 0 else np.full_like(g, 1.0 / len(g))


def penalty_weights(arm, disagreement, F):
    """Per-channel penalty weights, each arm normalised to mean one.

    Normalising to mean one makes the arms spend the same total penalty, so a
    difference between them is about where it lands, not how much there is.
    """
    if arm == "plain":
        return np.zeros(F)
    if arm == "uniform":
        return np.ones(F)
    d = np.asarray(disagreement, dtype=np.float64)
    if arm == "disagreement":
        w = d
    else:                                   # inverted
        w = 1.0 / (d + 1e-12)
    m = w.mean()
    return w / m if m > 0 else np.ones(F)


def main():
    from sklearn.model_selection import train_test_split

    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-2
    n_ex = int(sys.argv[2]) if len(sys.argv) > 2 else 15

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

    def run_rounds(state, n_rounds, pen_w, rng, refresh_from=None):
        """FedAvg rounds with an optional per-channel input-weight penalty."""
        g = new_model()
        g.load_state_dict(copy.deepcopy(state))
        pw = torch.tensor(pen_w, dtype=torch.float32)
        for rnd in range(n_rounds):
            if refresh_from is not None and rnd > 0 and rnd % REFRESH == 0:
                att = np.stack([local_channel_attribution(g, client_X[k], rng)
                                for k in range(n_clients)])
                dis = att.std(axis=0)
                pw = torch.tensor(
                    penalty_weights(refresh_from, dis, F), dtype=torch.float32)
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
                        if lam > 0 and pw.abs().sum() > 0:
                            wih = loc.lstm.weight_ih_l0          # (4H, F)
                            colsq = (wih ** 2).sum(dim=0)        # (F,)
                            loss = loss + lam * (pw * colsq).sum()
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
        return g

    # ---- shared warmup ----------------------------------------------------
    wpath = OUT / ("lstm_weights_warmup_r%d.pth" % WARMUP)
    if wpath.exists():
        warm = new_model()
        warm.load_state_dict(torch.load(wpath))
        warm.eval()
        print("warmup: cached (%d plain rounds)" % WARMUP)
    else:
        torch.manual_seed(SEED)
        base = new_model().state_dict()
        t0 = time.time()
        warm = run_rounds(base, WARMUP, np.zeros(F),
                          np.random.default_rng(SEED))
        torch.save(warm.state_dict(), wpath)
        print("warmup: %d plain rounds in %.0fs" % (WARMUP, time.time() - t0))

    # ---- disagreement measured once at the branch point --------------------
    rng0 = np.random.default_rng(SEED)
    att0 = np.stack([local_channel_attribution(warm, client_X[k], rng0)
                     for k in range(n_clients)])
    dis0 = att0.std(axis=0)
    order = np.argsort(-dis0)
    print("\ncross-client disagreement at the branch point, top 6 channels")
    for j in order[:6]:
        print("   %-32s sd %.5f   mean share %.4f"
              % (fc[j], dis0[j], att0[:, j].mean()))
    print("bottom 3 (the ones the robots agree about)")
    for j in order[-3:]:
        print("   %-32s sd %.5f   mean share %.4f"
              % (fc[j], dis0[j], att0[:, j].mean()))

    # ---- the four arms ----------------------------------------------------
    models, accs = {}, {}
    rest = TOTAL_ROUNDS - WARMUP
    for arm in ARMS:
        cache = OUT / ("lstm_weights_dr_%s_lam%g.pth" % (arm, lam))
        if cache.exists():
            m = new_model()
            m.load_state_dict(torch.load(cache))
            m.eval()
            models[arm] = m
            print("\narm %-13s cached" % arm, flush=True)
        else:
            torch.manual_seed(SEED)
            t0 = time.time()
            m = run_rounds(warm.state_dict(), rest,
                           penalty_weights(arm, dis0, F),
                           np.random.default_rng(SEED),
                           refresh_from=(arm if arm != "plain" else None))
            torch.save(m.state_dict(), cache)
            models[arm] = m
            print("\narm %-13s %d rounds in %.0fs"
                  % (arm, rest, time.time() - t0), flush=True)
        with torch.no_grad():
            pr = torch.softmax(models[arm](
                torch.tensor(Xte, dtype=torch.float32)), dim=1).numpy()
        accs[arm] = float(accuracy_score(yte, pr.argmax(axis=1)))
        print("   accuracy %.4f" % accs[arm], flush=True)

    # ---- the side test, which the training never saw ----------------------
    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    def predict_with(m, X):
        with torch.no_grad():
            return torch.softmax(
                m(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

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
            sel[s] = rng.choice(pool, min(n_ex * 2, len(pool)), replace=False)
        picks[lab] = sel

    results = {"lambda": lam, "n_ex": n_ex * 2, "warmup": WARMUP,
               "rounds": TOTAL_ROUNDS, "accuracy": accs,
               "disagreement": {fc[j]: float(dis0[j]) for j in range(F)},
               "cells": []}

    print("\n" + "=" * 78)
    print("SIDE SIGNAL BY ARM   (lambda = %g, the side labels never seen in "
          "training)" % lam)
    print("=" * 78)
    for mname, fn in METHODS:
        print("\n--- %s ---" % mname)
        print("%-18s %s" % ("fault", "  ".join("%14s" % a for a in ARMS)))
        for lab in sorted(SIDES):
            cells = []
            for arm in ARMS:
                a = fn(models[arm], picks[lab]["L"], lab)
                b = fn(models[arm], picks[lab]["R"], lab)
                if len(a) < 3 or len(b) < 3:
                    cells.append("%14s" % "-")
                    continue
                d = float(np.mean(b) - np.mean(a))
                p = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
                cells.append("%12.3f%s" % (d, "*" if p < 0.05 else " "))
                results["cells"].append(
                    {"method": mname, "fault": names[lab], "arm": arm,
                     "dLI": d, "p": p, "n_left": len(a), "n_right": len(b)})
            print("%-18s %s" % (names[lab][:17], "  ".join(cells)), flush=True)

    print("\naccuracy   " + "   ".join("%s %.4f" % (a, accs[a]) for a in ARMS))
    print("\nVerdict rule: the method is only real if 'disagreement' beats")
    print("'plain' AND beats both 'uniform' and 'inverted'. If uniform ties")
    print("it, this is weight decay. If inverted ties it, the spread is noise.")

    json.dump(results, open(OUT / ("disagreement_reg_lam%g.json" % lam), "w"),
              indent=2, default=float)
    print("\nsaved %s" % (OUT / ("disagreement_reg_lam%g.json" % lam)))


if __name__ == "__main__":
    main()
