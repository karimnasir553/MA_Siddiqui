"""The other half of the protocol: does the attribution ignore what it should?

The lateralization test asks whether attribution responds to a factor that
caused the fault. On its own that is only half a test, because a method can
pass it by being noisy: an attribution that wanders between any two groups of
windows will look side-sensitive without having found anything.

The missing half uses a factor that did NOT cause the fault. MoboFleet
recorded the fault-free and caster-jam classes both indoors and outdoors, on
different floor surfaces. The floor is a nuisance: the caster is still jammed
either way, so a method that found the jam should name the same channels in
both. A method whose answer changes with the floor is keying on operating
conditions rather than on damage.

Both halves use the same statistic, the Spearman correlation between the two
groups' per-channel attributions, with opposite expectations:

    causal contrast   (damaged side)   rho should be LOW   attribution moves
    nuisance contrast (floor surface)  rho should be HIGH  attribution holds

So a single score captures both:

    separation = rho_nuisance - rho_causal

and it fails two very different bad methods for opposite reasons. A degenerate
method that always answers the same thing has rho high in both, so separation
is near zero. A noisy method has rho low in both, so separation is near zero
again. Only a method that is selectively sensitive, moving when the physics
moves and holding still when it does not, scores high.

The causal half is read from side_analysis_v2.json rather than recomputed, so
both halves come from the same explained windows and the same settings.

Usage:
    python -I src/run_nuisance.py [n_windows_per_group]
"""

import json
import pathlib
import sys
import time
import warnings

import numpy as np
import torch
from scipy.stats import spearmanr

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

N_BG = 8
FLAT_NSAMPLES = 60
WIN_NSAMPLES = 512
N_BLOCKS = 6
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42

# Classes recorded in both environments. The other three were induced on a
# side instead, and carry the causal contrast.
NUISANCE_CLASSES = [0, 1]
CAUSAL_CLASSES = [2, 3, 4]


def env_of(subgroup):
    s = subgroup.lower()
    if "outside" in s:
        return "O"
    if "inside" in s:
        return "I"
    return ""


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
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]

    env = np.array([env_of(sessions[j].split("/")[2]) for j in idx_test])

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
        for c in range(NC)]).reshape(-1, W * F)
    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    pick_rng = np.random.default_rng(7)
    groups = []
    print("nuisance groups (same fault, different floor):")
    for lab in NUISANCE_CLASSES:
        for e in ("I", "O"):
            sel = np.where((yte == lab) & (env == e))[0]
            if len(sel) < 5:
                print("   class %d env %s : only %d windows, skipped"
                      % (lab, e, len(sel)))
                continue
            k = min(n_ex, len(sel))
            groups.append((lab, e, pick_rng.choice(sel, k, replace=False)))
            print("   %-18s %s : %4d available, %d explained"
                  % (names[lab], "indoor" if e == "I" else "outdoor",
                     len(sel), k))
    print()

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
        acc = np.zeros(n_units)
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
                ncol = [x for x in fe.columns if "feat" in x.lower()][0]
                v = np.zeros(F)
                for _, r in fe.iterrows():
                    lab2 = str(r[ncol])
                    if "pruned" in lab2.lower():
                        continue
                    if lab2 in fc:
                        j = fc.index(lab2)
                    else:
                        dg = "".join(ch for ch in lab2 if ch.isdigit())
                        j = int(dg) if dg else -1
                    if 0 <= j < F:
                        v[j] += abs(float(r[sc]))
                if v.sum() > 0:
                    acc += v
                    ok += 1
            except Exception:
                continue
        return acc / max(ok, 1)

    def perturb_feat(pick, cls):
        acc = np.zeros(F)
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
                for f2 in range(F):
                    batch[f2, t, f2] = x[t, f2]
                per += np.abs(predict(batch)[:, cls] - p_ref)
            acc += per / len(top_t)
        return acc / len(pick)

    METHODS = [("flat", flat_feat), ("windowed", windowed_feat),
               ("timeshap", timeshap_feat), ("perturbation", perturb_feat)]

    feats = {}
    for lab, e, pick in groups:
        for mname, fn in METHODS:
            t0 = time.time()
            v = fn(pick, lab)
            feats[(lab, e, mname)] = v
            print("  [%-18s %s] %-13s top1=%-28s (%.0fs)"
                  % (names[lab], e, mname, fc[int(np.argmax(v))],
                     time.time() - t0), flush=True)
        print()

    # ---- nuisance correlation: should be HIGH ----
    nuis = {}
    print("=" * 78)
    print("NUISANCE CONTRAST: same fault, indoor vs outdoor. HIGH rho is good.")
    print("=" * 78)
    print("%-20s %-14s %8s  %s" % ("class", "method", "rho", "same top-1?"))
    for lab in NUISANCE_CLASSES:
        if (lab, "I", "flat") not in feats or (lab, "O", "flat") not in feats:
            continue
        for mname, _ in METHODS:
            a, b = feats[(lab, "I", mname)], feats[(lab, "O", mname)]
            r = spearmanr(a, b).correlation
            same = int(np.argmax(a)) == int(np.argmax(b))
            nuis.setdefault(mname, []).append(r)
            print("%-20s %-14s %+8.3f  %s"
                  % (names[lab], mname, r, "yes" if same else "no"))

    # ---- causal correlation, read back from the side run: should be LOW ----
    caus = {}
    sp = OUT / "side_analysis_v2.json"
    if sp.exists():
        sd = json.loads(sp.read_text()).get("groups", {})
        for lab in CAUSAL_CLASSES:
            L = sd.get("%d_L" % lab, {})
            R = sd.get("%d_R" % lab, {})
            for mname, _ in METHODS:
                a = L.get(mname, {}).get("mean_feat")
                b = R.get(mname, {}).get("mean_feat")
                if a is None or b is None:
                    continue
                caus.setdefault(mname, []).append(
                    spearmanr(np.array(a), np.array(b)).correlation)

    print()
    print("=" * 78)
    print("THE TWO HALVES TOGETHER")
    print("=" * 78)
    print("%-14s %12s %12s %14s" % ("method", "rho nuisance", "rho causal",
                                    "separation"))
    print("%-14s %12s %12s %14s" % ("", "(want high)", "(want low)",
                                    "(want high)"))
    summary = {}
    for mname, _ in METHODS:
        rn = float(np.mean(nuis[mname])) if nuis.get(mname) else float("nan")
        rc = float(np.mean(caus[mname])) if caus.get(mname) else float("nan")
        summary[mname] = {"rho_nuisance": rn, "rho_causal": rc,
                          "separation": rn - rc}
        print("%-14s %+12.3f %+12.3f %+14.3f" % (mname, rn, rc, rn - rc))

    json.dump({"n_ex": n_ex, "nuisance": {k: list(map(float, v))
                                          for k, v in nuis.items()},
               "causal": {k: list(map(float, v)) for k, v in caus.items()},
               "summary": summary},
              open(OUT / "nuisance.json", "w"), indent=2)
    print("\nsaved %s" % (OUT / "nuisance.json"))
    print("\nA degenerate method scores high on both rows, so separation ~ 0.")
    print("A noisy method scores low on both, so separation ~ 0 again.")
    print("Only selective sensitivity produces a large separation.")


if __name__ == "__main__":
    main()
