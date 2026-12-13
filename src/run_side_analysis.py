"""Lateralization test: does the attribution follow the side the fault was on?

Three of the four MoboFleet faults were induced on BOTH sides of the robot and
then pooled under one class label:

    added_load_2.5kg    left_load_2.5kg   897 win   right_load_2.5kg   845 win
    drive_wheel_cable   Left Wheel Cable  844 win   Right Wheel Cable  875 win
    thumbtack_fault     left_wheel        782 win   right_wheel        787 win

Until now the thesis ignored that split, and Chapter 5 recorded the resulting
domain mismatch as an unverified limitation. This script verifies it.

The declared domains are laterally symmetric: every one of them contains BOTH
wheel_status_pwm_left and wheel_status_pwm_right, and both current_ma channels.
So top-k localization cannot tell the sides apart by construction. A method
that always answers pwm_right scores a hit on a left-side fault.

The lateralization index fixes that. Over the three left/right channel pairs,

    LI = (sum |attr| on _right channels - sum on _left) / (sum of both)

LI is +1 if all the paired attribution sits on the right, -1 if all of it sits
on the left. A method that localizes the side should give LI > 0 for a
right-side fault and LI < 0 for a left-side one, so the quantity of interest is

    dLI = LI(right-side windows) - LI(left-side windows)

dLI near zero means the method cannot tell which side broke, no matter what its
precision@k says.

Usage:
    python -I src/run_side_analysis.py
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

import shap  # noqa: E402

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_BG = 8             # background windows per class, as in run_shap_seeds.py
N_EX = 6             # explained windows per (fault, side) group
FLAT_NSAMPLES = 60
WIN_NSAMPLES = 512
N_BLOCKS = 6

# The three channel pairs that carry a left/right identity. Everything else
# (IMU, odometry) is body-centred and has no side.
PAIRS = [("wheel_vels_velocity_left", "wheel_vels_velocity_right"),
         ("wheel_status_current_ma_left", "wheel_status_current_ma_right"),
         ("wheel_status_pwm_left", "wheel_status_pwm_right")]

# Which subgroup string means which side, per fault label.
SIDES = {
    2: {"left_load_2.5kg": "L", "right_load_2.5kg": "R"},
    3: {"Left Wheel Cable": "L", "Right Wheel Cable": "R"},
    4: {"left_wheel": "L", "right_wheel": "R"},
}


def lateralization(feat_vec, fc):
    """LI over the three paired channels. feat_vec is (n_features,)."""
    l = sum(feat_vec[fc.index(a)] for a, _ in PAIRS)
    r = sum(feat_vec[fc.index(b)] for _, b in PAIRS)
    tot = l + r
    return float((r - l) / tot) if tot > 0 else 0.0


def main():
    from sklearn.model_selection import train_test_split

    meta = json.loads((DATA / "metadata.json").read_text())
    fc = list(np.load(OUT / "feature_cols.npy", allow_pickle=True))
    fc = [str(x) for x in fc]
    names = [meta["class_names"][str(i)] for i in range(meta["num_classes"])]

    y_all = np.load(DATA / "targets.npy")
    sessions = json.loads((DATA / "window_session_names.json").read_text())

    # Reproduce the split by index, exactly as run_fedavg.py does, so the
    # session name of every test window is recoverable.
    _, idx_test = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                   random_state=42, stratify=y_all)
    Xte = np.load(OUT / "X_test.npy")
    yte = np.load(OUT / "y_test.npy")
    assert np.array_equal(yte, y_all[idx_test]), "test split does not match"

    Xtr = np.load(OUT / "X_train.npy")
    ytr = np.load(OUT / "y_train.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]

    # Side label for every test window, or None where the fault has no sides.
    side_of = []
    for j in idx_test:
        lab = int(y_all[j])
        sub = sessions[j].split("/")[2]
        side_of.append(SIDES.get(lab, {}).get(sub))
    side_of = np.array([s if s else "" for s in side_of])

    groups = []
    for lab in sorted(SIDES):
        for sd in ("L", "R"):
            sel = np.where((yte == lab) & (side_of == sd))[0]
            groups.append((lab, sd, sel))
            print("  class %d %-20s side %s : %4d test windows"
                  % (lab, names[lab], sd, len(sel)))
    print()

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
        for c in range(NC)
    ]).reshape(-1, W * F)

    block_len = W // N_BLOCKS
    n_units = N_BLOCKS * F
    baseline = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ub = np.arange(n_units) // F
    uc = np.arange(n_units) % F

    def expand(masks, x):
        masks = np.asarray(masks)
        out = np.repeat(baseline[None], len(masks), axis=0).copy()
        on = masks > 0.5
        for u in range(n_units):
            sel = on[:, u]
            if not sel.any():
                continue
            b, c = ub[u], uc[u]
            out[sel, b * block_len:(b + 1) * block_len, c] = \
                x[b * block_len:(b + 1) * block_len, c]
        return out

    out = {"n_explained_per_group": N_EX, "pairs": PAIRS, "groups": {}}

    for lab, sd, sel in groups:
        pick = rng.choice(sel, min(N_EX, len(sel)), replace=False)
        key = "%d_%s" % (lab, sd)
        rec = {"class": lab, "class_name": names[lab], "side": sd,
               "n_available": int(len(sel)), "n_explained": int(len(pick))}

        # ---- flat KernelSHAP ----
        np.random.seed(1000)
        t0 = time.time()
        Xex = Xte[pick].reshape(-1, W * F)
        e = shap.KernelExplainer(predict_flat, bg_flat, link="identity")
        sv = np.array(e.shap_values(Xex, nsamples=FLAT_NSAMPLES, l1_reg=0,
                                    silent=True))
        if sv.shape[-1] == NC:
            sv = sv.transpose(2, 0, 1)
        sv4 = sv.reshape(NC, len(Xex), W, F)
        flat_feat = np.abs(sv4[lab]).mean(axis=(0, 1))
        rec["flat"] = {"LI": lateralization(flat_feat, fc),
                       "top1": fc[int(np.argmax(flat_feat))],
                       "seconds": time.time() - t0}

        # ---- windowed SHAP ----
        np.random.seed(1000)
        t0 = time.time()
        scores = np.zeros(n_units)
        for i in pick:
            x = Xte[i]
            f = lambda m, _x=x: predict(expand(m, _x))
            ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                      link="identity")
            s = np.array(ex.shap_values(np.ones(n_units),
                                        nsamples=WIN_NSAMPLES, l1_reg=0,
                                        silent=True))
            if s.ndim == 3:
                s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
            elif s.ndim == 2 and s.shape[0] == n_units:
                s = s.T
            scores += np.abs(s[lab])
        scores /= len(pick)
        win_feat = scores.reshape(N_BLOCKS, F).sum(axis=0)
        rec["windowed"] = {"LI": lateralization(win_feat, fc),
                           "top1": fc[int(np.argmax(win_feat))],
                           "seconds": time.time() - t0}

        rec["flat_feat"] = flat_feat.tolist()
        rec["windowed_feat"] = win_feat.tolist()
        out["groups"][key] = rec
        print("[%s side %s] flat LI=%+.3f top1=%-28s | wind LI=%+.3f top1=%s"
              % (names[lab], sd, rec["flat"]["LI"], rec["flat"]["top1"],
                 rec["windowed"]["LI"], rec["windowed"]["top1"]), flush=True)

    # ---- the headline table ----
    print()
    print("=" * 72)
    print("LATERALIZATION  dLI = LI(right-side windows) - LI(left-side)")
    print("a method that localizes the side gives dLI > 0")
    print("=" * 72)
    print("%-24s %14s %14s" % ("fault", "flat KernelSHAP", "windowed SHAP"))
    summary = {}
    for lab in sorted(SIDES):
        L = out["groups"].get("%d_L" % lab)
        R = out["groups"].get("%d_R" % lab)
        if not (L and R):
            continue
        d_flat = R["flat"]["LI"] - L["flat"]["LI"]
        d_win = R["windowed"]["LI"] - L["windowed"]["LI"]
        summary[names[lab]] = {"dLI_flat": d_flat, "dLI_windowed": d_win}
        print("%-24s %+14.3f %+14.3f" % (names[lab], d_flat, d_win))
    if summary:
        mf = float(np.mean([v["dLI_flat"] for v in summary.values()]))
        mw = float(np.mean([v["dLI_windowed"] for v in summary.values()]))
        print("%-24s %+14.3f %+14.3f" % ("mean", mf, mw))
        summary["mean"] = {"dLI_flat": mf, "dLI_windowed": mw}
    out["summary"] = summary

    path = OUT / "side_analysis.json"
    json.dump(out, open(path, "w"), indent=2)
    print("\nsaved %s" % path)


if __name__ == "__main__":
    main()
