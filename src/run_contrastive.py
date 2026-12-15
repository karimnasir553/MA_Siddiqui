"""Contrastive baseline: explain a fault against its mirror-image, not against health.

Standard SHAP asks "why is this window faulty rather than the baseline?" The
baseline is a mean window or a sample of healthy-ish windows, so the answer is
dominated by whatever separates fault from no-fault, which on this fleet is
drivetrain load for every fault.

This asks a different question: "why is this a LEFT-side fault rather than a
RIGHT-side one?" The background for a left-damaged window is a set of
right-damaged windows of the SAME class. Nothing else changes.

Why it might work. Section 5.x showed the side is physically present in the
sensors: motor-current asymmetry flips sign with the damaged side at about one
standard deviation. A generic baseline gives the method no reason to look
there, because fault-versus-healthy is explained by load on both wheels. A
mirror-image baseline cancels everything the two sides share and leaves only
the asymmetry.

Why it might fail, and this is a real risk rather than a formality. The
classifier was trained on pooled labels, so it outputs nearly the same
probability for a left-damaged and a right-damaged window. Shapley values sum
to f(x) - E[f(background)], which is therefore close to zero here, so the
individual contributions may be small and dominated by estimator noise. The
lateralization index uses absolute values, so a pattern can survive a near-zero
sum, but if the result is noise this is where it comes from.

Reported against the generic-baseline numbers already in side_analysis_v2.json.

Usage:
    python -I src/run_contrastive.py [n_windows_per_group]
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
from scipy import stats  # noqa: E402

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_BG = 16                 # opposite-side windows forming the contrast set
FLAT_NSAMPLES = 60
WIN_NSAMPLES = 512
N_BLOCKS = 6

PAIRS = [("wheel_vels_velocity_left", "wheel_vels_velocity_right"),
         ("wheel_status_current_ma_left", "wheel_status_current_ma_right"),
         ("wheel_status_pwm_left", "wheel_status_pwm_right")]

SIDES = {
    2: {"left_load_2.5kg": "L", "right_load_2.5kg": "R"},
    3: {"Left Wheel Cable": "L", "Right Wheel Cable": "R"},
    4: {"left_wheel": "L", "right_wheel": "R"},
}
OPP = {"L": "R", "R": "L"}


def lateralization(feat, fc):
    l = sum(feat[fc.index(a)] for a, _ in PAIRS)
    r = sum(feat[fc.index(b)] for _, b in PAIRS)
    tot = l + r
    return float((r - l) / tot) if tot > 0 else np.nan


def main():
    from sklearn.model_selection import train_test_split

    n_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 10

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
    model.load_state_dict(torch.load(OUT / "lstm_weights.pth"))
    model.eval()

    def predict(X):
        with torch.no_grad():
            return torch.softmax(
                model(torch.tensor(np.asarray(X, dtype=np.float32))),
                dim=1).numpy()

    def predict_flat(a):
        return predict(np.asarray(a).reshape(-1, W, F))

    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F
    pick_rng = np.random.default_rng(7)
    bg_rng = np.random.default_rng(11)

    # How much signal is there to attribute at all?
    print("headroom check: mean P(class) on each group\n")
    for lab in sorted(SIDES):
        for sd in ("L", "R"):
            sel = np.where((yte == lab) & (side_of == sd))[0]
            p = predict(Xte[sel[:200]])[:, lab].mean()
            print("   %-20s %s  P=%.4f" % (names[lab], sd, p))
    print()

    out = {"n_bg": N_BG, "n_ex": n_ex, "groups": {}}
    for lab in sorted(SIDES):
        for sd in ("L", "R"):
            sel = np.where((yte == lab) & (side_of == sd))[0]
            opp = np.where((yte == lab) & (side_of == OPP[sd]))[0]
            pick = pick_rng.choice(sel, min(n_ex, len(sel)), replace=False)
            bg_idx = bg_rng.choice(opp, min(N_BG, len(opp)), replace=False)
            bg_windows = Xte[bg_idx]
            bg_mean = bg_windows.mean(axis=0).astype(np.float32)

            gap = float(predict(Xte[pick])[:, lab].mean()
                        - predict(bg_windows)[:, lab].mean())

            rec = {"class": lab, "class_name": names[lab], "side": sd,
                   "n_ex": int(len(pick)), "n_bg": int(len(bg_idx)),
                   "prob_gap": gap}

            # ---- flat KernelSHAP against the mirror-image background ----
            np.random.seed(1000)
            t0 = time.time()
            e = shap.KernelExplainer(predict_flat,
                                     bg_windows.reshape(-1, W * F),
                                     link="identity")
            sv = np.array(e.shap_values(Xte[pick].reshape(-1, W * F),
                                        nsamples=FLAT_NSAMPLES, l1_reg=0,
                                        silent=True))
            if sv.shape[-1] == NC:
                sv = sv.transpose(2, 0, 1)
            sv4 = sv.reshape(NC, len(pick), W, F)
            lis = [lateralization(np.abs(sv4[lab, k]).mean(axis=0), fc)
                   for k in range(len(pick))]
            lis = [v for v in lis if np.isfinite(v)]
            rec["flat"] = {"LI_mean": float(np.mean(lis)),
                           "LI_sem": float(stats.sem(lis)) if len(lis) > 1 else None,
                           "n": len(lis), "LI_all": lis,
                           "seconds": time.time() - t0}

            # ---- windowed against the same background's mean window ----
            np.random.seed(1000)
            t0 = time.time()
            lis = []
            for i in pick:
                x = Xte[i]

                def f(m, _x=x):
                    m = np.asarray(m)
                    keep = np.repeat((m > 0.5).reshape(len(m), N_BLOCKS, F),
                                     bl, axis=1)
                    return predict(np.where(keep,
                                            np.broadcast_to(_x, keep.shape),
                                            bg_mean))

                ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                          link="identity")
                s = np.array(ex.shap_values(np.ones(n_units),
                                            nsamples=WIN_NSAMPLES, l1_reg=0,
                                            silent=True))
                if s.ndim == 3:
                    s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
                elif s.ndim == 2 and s.shape[0] == n_units:
                    s = s.T
                v = np.abs(s[lab]).reshape(N_BLOCKS, F).sum(axis=0)
                lis.append(lateralization(v, fc))
            lis = [v for v in lis if np.isfinite(v)]
            rec["windowed"] = {"LI_mean": float(np.mean(lis)),
                               "LI_sem": float(stats.sem(lis)) if len(lis) > 1 else None,
                               "n": len(lis), "LI_all": lis,
                               "seconds": time.time() - t0}

            out["groups"]["%d_%s" % (lab, sd)] = rec
            print("[%-18s %s] gap=%+.4f  flat LI=%+.3f+/-%.3f  wind LI=%+.3f+/-%.3f"
                  % (names[lab], sd, gap, rec["flat"]["LI_mean"],
                     rec["flat"]["LI_sem"] or 0, rec["windowed"]["LI_mean"],
                     rec["windowed"]["LI_sem"] or 0), flush=True)

    # ---- compare against the generic baseline ----
    gen = {}
    gp = OUT / "side_analysis_v2.json"
    if gp.exists():
        gen = json.loads(gp.read_text()).get("groups", {})

    print("\n" + "=" * 76)
    print("dLI = LI(right) - LI(left).  generic baseline vs mirror-image baseline")
    print("=" * 76)
    print("%-20s %-11s %11s %11s" % ("fault", "method", "generic", "contrastive"))
    summary = {}
    for lab in sorted(SIDES):
        L = out["groups"]["%d_L" % lab]
        R = out["groups"]["%d_R" % lab]
        gL, gR = gen.get("%d_L" % lab), gen.get("%d_R" % lab)
        row = {}
        for m in ("flat", "windowed"):
            d_new = R[m]["LI_mean"] - L[m]["LI_mean"]
            t, p = stats.ttest_ind(R[m]["LI_all"], L[m]["LI_all"],
                                   equal_var=False)
            d_old = (gR[m]["LI_mean"] - gL[m]["LI_mean"]) if gL and gR else None
            row[m] = {"dLI_contrastive": float(d_new), "p": float(p),
                      "dLI_generic": d_old}
            print("%-20s %-11s %+11.3f %+11.3f  (p=%.3f)"
                  % (names[lab], m, d_old if d_old is not None else float("nan"),
                     d_new, p))
        summary[names[lab]] = row
    out["summary"] = summary

    path = OUT / "contrastive.json"
    json.dump(out, open(path, "w"), indent=2)
    print("\nsaved %s" % path)


if __name__ == "__main__":
    main()
