"""Lateralization for all four attribution methods.

run_side_analysis.py covered flat and windowed KernelSHAP only. The
lateralization index is the measure this thesis proposes, so it should be
reported for every method it compares, not just the two that carry the
KernelSHAP argument. TimeSHAP in particular has the highest precision@5 in the
thesis and preserves the sequence, so whether it tracks the side of the robot
is the obvious question to ask of it.

Every method explains the SAME windows: six per (fault, side) group, drawn once
with a dedicated generator and reused, so differences between methods are the
method's and not the sample's.

    LI   = (sum |phi| on _right channels - sum on _left) / (sum of both)
    dLI  = LI(right-side windows) - LI(left-side windows)

dLI > 0 means the attribution moves with the fault. dLI ~ 0 means the method
cannot tell which side broke, whatever its precision@k says.

Usage:
    python -I src/run_side_all_methods.py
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

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_BG, N_EX = 8, 6
FLAT_NSAMPLES = 60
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


def lateralization(feat, fc):
    l = sum(feat[fc.index(a)] for a, _ in PAIRS)
    r = sum(feat[fc.index(b)] for _, b in PAIRS)
    tot = l + r
    return float((r - l) / tot) if tot > 0 else 0.0


def main():
    from sklearn.model_selection import train_test_split

    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    names = [meta["class_names"][str(i)] for i in range(meta["num_classes"])]
    y_all = np.load(DATA / "targets.npy")
    sessions = json.loads((DATA / "window_session_names.json").read_text())

    _, idx_test = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                   random_state=42, stratify=y_all)
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]

    side_of = np.array([SIDES.get(int(y_all[j]), {}).get(
        sessions[j].split("/")[2], "") for j in idx_test])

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

    # Fixed background and fixed per-group window picks.
    rng = np.random.default_rng(0)
    bg_flat = np.concatenate([
        Xtr[rng.choice(np.where(ytr == c)[0], N_BG, replace=False)]
        for c in range(NC)]).reshape(-1, W * F)

    pick_rng = np.random.default_rng(7)
    groups = []
    for lab in sorted(SIDES):
        for sd in ("L", "R"):
            sel = np.where((yte == lab) & (side_of == sd))[0]
            pick = pick_rng.choice(sel, N_EX, replace=False)
            groups.append((lab, sd, pick))
            print("  class %d %-20s side %s : %4d available, %d explained"
                  % (lab, names[lab], sd, len(sel), len(pick)))
    print()

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    # ---------------- per-method channel attribution for one group -------
    def flat_feat(pick, cls):
        np.random.seed(1000)
        Xex = Xte[pick].reshape(-1, W * F)
        e = shap.KernelExplainer(predict_flat, bg_flat, link="identity")
        sv = np.array(e.shap_values(Xex, nsamples=FLAT_NSAMPLES, l1_reg=0,
                                    silent=True))
        if sv.shape[-1] == NC:
            sv = sv.transpose(2, 0, 1)
        return np.abs(sv.reshape(NC, len(Xex), W, F)[cls]).mean(axis=(0, 1))

    def windowed_feat(pick, cls):
        np.random.seed(1000)
        acc = np.zeros(n_units)
        for i in pick:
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
            acc += np.abs(s[cls])
        return (acc / len(pick)).reshape(N_BLOCKS, F).sum(axis=0)

    def timeshap_feat(pick, cls):
        def fm(a):
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 2:
                a = a[None]
            return predict(a)[:, cls].reshape(-1, 1)

        acc, ok = np.zeros(F), 0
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
                    if "pruned" in lab.lower() or lab not in fc:
                        continue
                    v[fc.index(lab)] = abs(float(r[sc]))
                acc += v
                ok += 1
            except Exception:
                continue
        return acc / max(ok, 1)

    def perturb_feat(pick, cls):
        """Suffix masking following WinIT, as in robo_fleet_compare.py."""
        temporal = np.zeros(W)
        for i in pick:
            x = Xte[i]
            p0 = predict(x[None])[0, cls]
            masked = np.stack([np.concatenate([x[:t], mean_window[t:]])
                               for t in range(W)])
            raw = p0 - predict(masked)[:, cls]
            imp = raw - np.append(raw[1:], 0.0)
            temporal += np.abs(imp)
        top_t = np.argsort(temporal / len(pick))[-3:]

        acc = np.zeros(F)
        for i in pick:
            x = Xte[i]
            per = np.zeros(F)
            for t in top_t:
                ref = x.copy()
                ref[t:] = mean_window[t:]
                p_ref = predict(ref[None])[0, cls]
                batch = np.repeat(ref[None], F, axis=0)
                for f in range(F):
                    batch[f, t, f] = x[t, f]
                per += np.abs(predict(batch)[:, cls] - p_ref)
            acc += per / len(top_t)
        return acc / len(pick)

    METHODS = [("flat", flat_feat), ("windowed", windowed_feat),
               ("timeshap", timeshap_feat), ("perturbation", perturb_feat)]

    out = {"n_explained_per_group": N_EX, "pairs": PAIRS, "groups": {}}
    for lab, sd, pick in groups:
        key = "%d_%s" % (lab, sd)
        rec = {"class": lab, "class_name": names[lab], "side": sd,
               "picked": [int(p) for p in pick]}
        for mname, fn in METHODS:
            t0 = time.time()
            feat = fn(pick, lab)
            rec[mname] = {"LI": lateralization(feat, fc),
                          "top1": fc[int(np.argmax(feat))],
                          "seconds": time.time() - t0,
                          "feat": feat.tolist()}
            print("  [%-14s %s] %-13s LI=%+.3f  top1=%s"
                  % (names[lab], sd, mname, rec[mname]["LI"],
                     rec[mname]["top1"]), flush=True)
        out["groups"][key] = rec
        print()

    print("=" * 76)
    print("dLI = LI(right-side) - LI(left-side);  > 0 means it tracks the side")
    print("=" * 76)
    print("%-22s %10s %10s %10s %13s"
          % ("fault", "flat", "windowed", "timeshap", "perturbation"))
    summary = {}
    for lab in sorted(SIDES):
        L, R = out["groups"].get("%d_L" % lab), out["groups"].get("%d_R" % lab)
        if not (L and R):
            continue
        row = {m: R[m]["LI"] - L[m]["LI"] for m, _ in METHODS}
        summary[names[lab]] = row
        print("%-22s %+10.3f %+10.3f %+10.3f %+13.3f"
              % (names[lab], row["flat"], row["windowed"], row["timeshap"],
                 row["perturbation"]))
    if summary:
        mean = {m: float(np.mean([v[m] for v in summary.values()]))
                for m, _ in METHODS}
        summary["mean"] = mean
        print("%-22s %+10.3f %+10.3f %+10.3f %+13.3f"
              % ("mean", mean["flat"], mean["windowed"], mean["timeshap"],
                 mean["perturbation"]))
    out["summary"] = summary

    path = OUT / "side_analysis_all.json"
    json.dump(out, open(path, "w"), indent=2)
    print("\nsaved %s" % path)


if __name__ == "__main__":
    main()
