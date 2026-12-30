"""Lateralization, four methods, per-window so the result carries dispersion.

Two fixes over run_side_all_methods.py.

1. TimeSHAP returned LI = 0 for every group there. Passing bare numpy gives the
   explainer no column names, so it labels features numerically and the
   name lookup dropped every row. robo_fleet_compare.py already handled this by
   falling back to the digits in the label; that fallback is restored here.

2. LI was a point estimate from one pooled attribution over six windows, and it
   moved from +0.386 to +0.059 for the same fault when the six windows changed.
   A single number at n = 6 cannot support the claim. Here every window is
   explained on its own, LI is computed per window, and the group reports mean
   and standard error over windows. dLI then comes with a Welch t-test, so the
   question "does this method track the side" gets an answer with an interval
   on it.

Usage:
    python -I src/run_side_v2.py [n_windows_per_group] [--scramble]

--scramble: same windows, but the LSTM gets fresh random weights (the
model-randomisation check of Adebayo et al. 2018). Writes side_scramble.json.
--seed=N: seed of the random weights (default 123; other seeds write
side_scramble_s<N>.json). --noflat: skip flat KernelSHAP.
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

N_BG = 8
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
    return float((r - l) / tot) if tot > 0 else np.nan


def main():
    from sklearn.model_selection import train_test_split

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    scramble = "--scramble" in sys.argv
    noflat = "--noflat" in sys.argv
    rseed = next((int(x.split("=")[1]) for x in sys.argv if x.startswith("--seed=")), 123)
    n_ex = int(args[0]) if args else 20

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
    if scramble:
        torch.manual_seed(rseed)
        model = LSTMClassifier(F, 128, 2, NC, 0.3)
        print("weights scrambled: fresh random LSTM")
    else:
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
        for c in range(NC)]).reshape(-1, W * F)

    pick_rng = np.random.default_rng(7)
    groups = []
    for lab in sorted(SIDES):
        for sd in ("L", "R"):
            sel = np.where((yte == lab) & (side_of == sd))[0]
            k = min(n_ex, len(sel))
            groups.append((lab, sd, pick_rng.choice(sel, k, replace=False)))
            print("  class %d %-20s side %s : %4d available, %d explained"
                  % (lab, names[lab], sd, len(sel), k))
    print()

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    # ---- per-window channel attributions, one list entry per window --------

    def flat_per_window(pick, cls):
        np.random.seed(1000)
        Xex = Xte[pick].reshape(-1, W * F)
        e = shap.KernelExplainer(predict_flat, bg_flat, link="identity")
        sv = np.array(e.shap_values(Xex, nsamples=FLAT_NSAMPLES, l1_reg=0,
                                    silent=True))
        if sv.shape[-1] == NC:
            sv = sv.transpose(2, 0, 1)
        sv4 = sv.reshape(NC, len(Xex), W, F)
        return [np.abs(sv4[cls, k]).mean(axis=0) for k in range(len(pick))]

    def windowed_per_window(pick, cls):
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

    def timeshap_per_window(pick, cls):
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
                    # TimeSHAP labels features numerically when the input has
                    # no column names, so fall back to the digits in the label.
                    if lab in fc:
                        j = fc.index(lab)
                    else:
                        digits = "".join(ch for ch in lab if ch.isdigit())
                        j = int(digits) if digits else -1
                    if 0 <= j < F:
                        v[j] += abs(float(r[sc]))
                if v.sum() > 0:
                    out.append(v)
            except Exception:
                continue
        return out

    def perturb_per_window(pick, cls):
        out = []
        for i in pick:
            x = Xte[i]
            p0 = predict(x[None])[0, cls]
            masked = np.stack([np.concatenate([x[:t], mean_window[t:]])
                               for t in range(W)])
            raw = p0 - predict(masked)[:, cls]
            imp = np.abs(raw - np.append(raw[1:], 0.0))
            top_t = np.argsort(imp)[-3:]          # per window, not pooled
            per = np.zeros(F)
            for t in top_t:
                ref = x.copy()
                ref[t:] = mean_window[t:]
                p_ref = predict(ref[None])[0, cls]
                batch = np.repeat(ref[None], F, axis=0)
                for f in range(F):
                    batch[f, t, f] = x[t, f]
                per += np.abs(predict(batch)[:, cls] - p_ref)
            out.append(per / len(top_t))
        return out

    METHODS = [("flat", flat_per_window), ("windowed", windowed_per_window),
               ("timeshap", timeshap_per_window),
               ("perturbation", perturb_per_window)]
    if noflat:
        METHODS = METHODS[1:]

    out = {"n_requested": n_ex, "pairs": PAIRS, "groups": {}}
    for lab, sd, pick in groups:
        key = "%d_%s" % (lab, sd)
        rec = {"class": lab, "class_name": names[lab], "side": sd,
               "picked": [int(p) for p in pick]}
        for mname, fn in METHODS:
            t0 = time.time()
            feats = fn(pick, lab)
            lis = [lateralization(f, fc) for f in feats]
            lis = [v for v in lis if np.isfinite(v)]
            # Keep the mean channel attribution too, so the left/right
            # contrast can be drawn as a figure and not only as an index.
            mean_feat = (np.mean(feats, axis=0).tolist() if feats else None)
            rec[mname] = {"LI_mean": float(np.mean(lis)) if lis else None,
                          "LI_sem": float(stats.sem(lis)) if len(lis) > 1 else None,
                          "n": len(lis), "LI_all": lis,
                          "mean_feat": mean_feat,
                          "seconds": time.time() - t0}
            print("  [%-18s %s] %-13s LI = %+.3f +/- %.3f  (n=%d, %.0fs)"
                  % (names[lab], sd, mname,
                     rec[mname]["LI_mean"] if lis else float("nan"),
                     rec[mname]["LI_sem"] or 0.0, len(lis),
                     rec[mname]["seconds"]), flush=True)
        out["groups"][key] = rec
        print()

    print("=" * 78)
    print("dLI = LI(right) - LI(left), with Welch t-test over explained windows")
    print("=" * 78)
    summary = {}
    for lab in sorted(SIDES):
        L, R = out["groups"].get("%d_L" % lab), out["groups"].get("%d_R" % lab)
        if not (L and R):
            continue
        row = {}
        for m, _ in METHODS:
            a, b = L[m]["LI_all"], R[m]["LI_all"]
            if len(a) < 2 or len(b) < 2:
                row[m] = {"dLI": None, "p": None}
                continue
            t, p = stats.ttest_ind(b, a, equal_var=False)
            row[m] = {"dLI": float(np.mean(b) - np.mean(a)), "p": float(p)}
        summary[names[lab]] = row
        print("%-20s %s" % (names[lab], "  ".join(
            "%s %+.3f (p=%.3f)" % (m, row[m]["dLI"], row[m]["p"])
            if row[m]["dLI"] is not None else "%s n/a" % m
            for m, _ in METHODS)))
    out["summary"] = summary

    path = OUT / ((("side_scramble.json" if rseed == 123 else "side_scramble_s%d.json" % rseed))
                  if scramble else "side_analysis_v2.json")
    json.dump(out, open(path, "w"), indent=2)
    print("\nsaved %s" % path)


if __name__ == "__main__":
    main()
