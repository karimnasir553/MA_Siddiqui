"""Magnitude-free side test on the FEDERATED model.

Identical to side_rank_perwindow.py except for the weights: the classifier is
the one trained by federated averaging over the four robots, which never pooled
their data. Same windows, same methods, same statistics, so the two tables are
directly comparable.

This closes the limitation recorded in the conclusion, that the federated check
covered only two of the four methods. The flattened configuration stays
excluded: it is a known-bad setting for sequences and its behaviour under a
different training regime is not the question.

The earlier pass scored group-mean attributions, which gave three comparisons
per group and no statistical power. This explains each window on its own and
scores two magnitude-free quantities per window:

  top-1 side    is the single highest-ranked channel a left-side sensor, a
                right-side one, or sideless? A method tracking the damage
                should name a left channel more often on left-damaged windows.
                Compared across groups by a two-proportion z-test, n = 20 each.

  left-wins     of the three left/right channel pairs, in how many does the
                LEFT member outrank its RIGHT partner? A proportion per window,
                compared across groups by Welch's t-test on 20 values a side.

Neither uses magnitude, so neither can be inflated by a method that
concentrates its attribution on one pair. That is the artefact the
magnitude-weighted index is suspected of, and this is the test of it.

Usage:
    python -I src/side_rank_perwindow.py [n_windows_per_group]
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

import shap  # noqa: E402
import timeshap.explainer as tsx  # noqa: E402
from scipy import stats  # noqa: E402

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

WIN_NSAMPLES = 512
N_BLOCKS = 6
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42

PAIRS = [("wheel_vels_velocity_left", "wheel_vels_velocity_right"),
         ("wheel_status_current_ma_left", "wheel_status_current_ma_right"),
         ("wheel_status_pwm_left", "wheel_status_pwm_right")]
SIDES = {
    2: {"left_load_2.5kg": "L", "right_load_2.5kg": "R"},
    3: {"Left Wheel Cable": "L", "Right Wheel Cable": "R"},
    4: {"left_wheel": "L", "right_wheel": "R"},
}
LATERAL = [2, 3]


def top1_side(feat, fc):
    ch = fc[int(np.argmax(feat))]
    return "L" if ch.endswith("_left") else "R" if ch.endswith("_right") else "-"


def left_wins(feat, fc):
    return sum(1 for a, b in PAIRS
               if feat[fc.index(a)] > feat[fc.index(b)]) / len(PAIRS)


def two_prop_z(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (k1 / n1 - k2 / n2) / se
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


def main():
    from sklearn.model_selection import train_test_split

    n_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 20

    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    names = [meta["class_names"][str(i)] for i in range(meta["num_classes"])]
    y_all = np.load(DATA / "targets.npy")
    sessions = json.loads((DATA / "window_session_names.json").read_text())

    _, idx_test = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                   random_state=42, stratify=y_all)
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    Xtr = np.load(OUT / "X_train.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]
    side_of = np.array([SIDES.get(int(y_all[j]), {}).get(
        sessions[j].split("/")[2], "") for j in idx_test])

    model = LSTMClassifier(F, 128, 2, NC, 0.3)
    wpath = OUT / "lstm_weights_fedavg_r50.pth"
    if not wpath.exists():
        print("FedAvg weights missing at %s" % wpath)
        sys.exit(1)
    model.load_state_dict(torch.load(wpath))
    print("model: %s  (federated averaging, 4 clients, 50 rounds)\n"
          % wpath.name)
    model.eval()

    def predict(X):
        with torch.no_grad():
            return torch.softmax(
                model(torch.tensor(np.asarray(X, dtype=np.float32))),
                dim=1).numpy()

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    def windowed(pick, cls):
        out = []
        for n, i in enumerate(pick):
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
            out.append(np.abs(s[cls]).reshape(N_BLOCKS, F).sum(axis=0))
        return out

    def timeshap(pick, cls):
        def fm(a):
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 2:
                a = a[None]
            return predict(a)[:, cls].reshape(-1, 1)
        out = []
        for i in pick:
            try:
                _, pr = tsx.local_pruning(fm, Xte[i:i + 1], {"tol": TS_TOL},
                                          ts_baseline, 0, "entity")
                fe = tsx.local_feat(fm, Xte[i:i + 1],
                                    {"rs": TS_RS, "nsamples": TS_NSAMPLES},
                                    0, "entity", ts_baseline, int(pr))
                sc = [x for x in fe.columns if "shap" in x.lower()][0]
                nc = [x for x in fe.columns if "feat" in x.lower()][0]
                v = np.zeros(F)
                for _, r in fe.iterrows():
                    lab = str(r[nc])
                    if "pruned" in lab.lower():
                        continue
                    j = fc.index(lab) if lab in fc else -1
                    if j < 0:
                        dg = "".join(c for c in lab if c.isdigit())
                        j = int(dg) if dg else -1
                    if 0 <= j < F:
                        v[j] += abs(float(r[sc]))
                if v.sum() > 0:
                    out.append(v)
            except Exception:
                continue
        return out

    def perturbation(pick, cls):
        out = []
        for i in pick:
            x = Xte[i]
            p0 = predict(x[None])[0, cls]
            masked = np.stack([np.concatenate([x[:t], mean_window[t:]])
                               for t in range(W)])
            raw = p0 - predict(masked)[:, cls]
            imp = np.abs(raw - np.append(raw[1:], 0.0))
            top_t = np.argsort(imp)[-3:]
            per = np.zeros(F)
            for t in top_t:
                ref = x.copy()
                ref[t:] = mean_window[t:]
                p_ref = predict(ref[None])[0, cls]
                batch = np.repeat(ref[None], F, axis=0)
                for j in range(F):
                    batch[j, t, j] = x[t, j]
                per += np.abs(predict(batch)[:, cls] - p_ref)
            out.append(per / len(top_t))
        return out

    METHODS = [("windowed", windowed), ("timeshap", timeshap),
               ("perturbation", perturbation)]

    rng = np.random.default_rng(7)
    picks = {}
    for lab in sorted(SIDES):
        for sd in ("L", "R"):
            sel = np.where((yte == lab) & (side_of == sd))[0]
            picks[(lab, sd)] = rng.choice(sel, min(n_ex, len(sel)),
                                          replace=False)

    print("sequence-aware methods, FEDERATED model\n")
    per = {}
    for mname, fn in METHODS:
        for lab in sorted(SIDES):
            for sd in ("L", "R"):
                t0 = time.time()
                feats = fn(picks[(lab, sd)], lab)
                per[(mname, lab, sd)] = {
                    "top1": [top1_side(f, fc) for f in feats],
                    "lw": [left_wins(f, fc) for f in feats],
                    "n": len(feats)}
                print("  [%-13s %-18s %s] n=%d  (%.0fs)"
                      % (mname, names[lab], sd, len(feats), time.time() - t0),
                      flush=True)

    print("\n" + "=" * 78)
    print("TOP-1 SIDE, per window.  P(top-1 names a LEFT channel)")
    print("=" * 78)
    print("%-14s %-20s %10s %10s %10s %8s"
          % ("method", "fault", "L group", "R group", "difference", "p"))
    res = {}
    for mname, _ in METHODS:
        for lab in sorted(SIDES):
            L, R = per[(mname, lab, "L")], per[(mname, lab, "R")]
            kL = sum(1 for s in L["top1"] if s == "L")
            kR = sum(1 for s in R["top1"] if s == "L")
            z, p = two_prop_z(kL, L["n"], kR, R["n"])
            res.setdefault(mname, {})[names[lab]] = {
                "pL_left": kL / L["n"], "pR_left": kR / R["n"],
                "diff": kL / L["n"] - kR / R["n"], "p_top1": p}
            print("%-14s %-20s %10.2f %10.2f %10.2f %8.3f"
                  % (mname, names[lab], kL / L["n"], kR / R["n"],
                     kL / L["n"] - kR / R["n"], p))
        print()

    print("=" * 78)
    print("LEFT-WINS, per window.  fraction of the 3 pairs where L outranks R")
    print("=" * 78)
    print("%-14s %-20s %10s %10s %10s %8s"
          % ("method", "fault", "L group", "R group", "difference", "p"))
    for mname, _ in METHODS:
        for lab in sorted(SIDES):
            a = per[(mname, lab, "L")]["lw"]
            b = per[(mname, lab, "R")]["lw"]
            t, p = stats.ttest_ind(a, b, equal_var=False)
            res[mname][names[lab]].update(
                {"lwL": float(np.mean(a)), "lwR": float(np.mean(b)),
                 "lw_diff": float(np.mean(a) - np.mean(b)), "p_lw": float(p)})
            print("%-14s %-20s %10.2f %10.2f %10.2f %8.3f"
                  % (mname, names[lab], np.mean(a), np.mean(b),
                     np.mean(a) - np.mean(b), p))
        print()

    print("=" * 78)
    print("VERDICT on the two lateral faults")
    print("=" * 78)
    print("%-14s %22s %24s" % ("method", "top-1 significant", "left-wins significant"))
    for mname, _ in METHODS:
        s1 = sum(1 for lab in LATERAL
                 if res[mname][names[lab]]["p_top1"] < 0.05
                 and res[mname][names[lab]]["diff"] > 0)
        s2 = sum(1 for lab in LATERAL
                 if res[mname][names[lab]]["p_lw"] < 0.05
                 and res[mname][names[lab]]["lw_diff"] > 0)
        print("%-14s %18d of 2 %20d of 2" % (mname, s1, s2))

    json.dump(res, open(OUT / "side_rank_federated.json", "w"), indent=2,
              default=float)
    print("\nsaved %s" % (OUT / "side_rank_federated.json"))


if __name__ == "__main__":
    main()
