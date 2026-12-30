"""Planted fault on one bearing end: does the end test recover an end we put there?

The same check as run_planted_side.py (MoboFleet), on the CWRU and MAFAULDA
bearing rigs. Copies of normal training and test windows get a bump of
+1.5 (about 1.5 sd, the features are standardised) during steps 11-16 of the
32 on one band of the first end's sensor in one half, and on the same band of
the second end's sensor in the other half. Both halves form one extra class,
"planted": the label carries no end. The originals stay normal.

  CWRU:     DE_band3 / FE_band3          LI = (DE - FE) / (DE + FE)
  MAFAULDA: UH_axial_b1 / OH_axial_b1    LI = (UH - OH) / (UH + OH)

An LSTM with the same architecture and settings as the fault model learns the
fault classes plus "planted". 20 planted test windows per end (correctly
classified) are explained for the planted class; LI is computed per window
over all channels of each end, as in run_cwru_side.py. dLI = mean LI(first-end
planted) - mean LI(second-end planted). The test works if dLI is large and
positive and random-weight LSTMs give about zero.

Usage: python -I src/run_planted_end.py cwru|mafaulda [--amp=A] [--scramble] [--seed=N] [--noflat]
--amp sets the bump size (default 1.5); --steps=a-b the bump steps (default 11-17, end exclusive).
Non-default settings add _amp<A> / _t<a>-<b> to the output names.
Writes results/<ds>/planted_end.json or planted_end_scramble[_s<N>].json
"""
import json, pathlib, sys, time, warnings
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
from src.models.lstm_classifier import LSTMClassifier, LSTMTrainer  # noqa: E402

DS = sys.argv[1]
OUT = ROOT / "results" / DS
ENDS, CH = {"cwru": (("DE", "FE"), ("DE_band3", "FE_band3")),
            "mafaulda": (("UH", "OH"), ("UH_axial_b1", "OH_axial_b1"))}[DS]
T0, T1 = next((tuple(int(v) for v in x.split("=")[1].split("-")) for x in sys.argv if x.startswith("--steps=")), (11, 17))
AMP = next((float(x.split("=")[1]) for x in sys.argv if x.startswith("--amp=")), 1.5)
TAG = ("" if AMP == 1.5 else "_amp%g" % AMP) + ("" if (T0, T1) == (11, 17) else "_t%d-%d" % (T0, T1))
N_EX, N_BG, FLAT_NSAMPLES, WIN_NSAMPLES, N_BLOCKS = 20, 8, 60, 512, 4
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
SCRAMBLE = "--scramble" in sys.argv
NOFLAT = "--noflat" in sys.argv
RSEED = next((int(x.split("=")[1]) for x in sys.argv if x.startswith("--seed=")), 123)

fc = [str(x) for x in np.load(OUT / "feature_cols.npy")]
cl, cr = fc.index(CH[0]), fc.index(CH[1])
LI_A = [i for i, c in enumerate(fc) if c.startswith(ENDS[0])]
LI_B = [i for i, c in enumerate(fc) if c.startswith(ENDS[1])]
Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
W, F = Xte.shape[1], Xte.shape[2]
PL = int(ytr.max()) + 1; NC = PL + 1


def plant(X, seed):
    """Half the copies get the bump on the first end, half on the second."""
    X = X.copy(); side = np.random.default_rng(seed).permutation(np.arange(len(X)) % 2)
    X[side == 0, T0:T1, cl] += AMP; X[side == 1, T0:T1, cr] += AMP
    return X, np.where(side == 0, "A", "B")


Ptr, _ = plant(Xtr[ytr == 0], 1)
Pte, side_pte = plant(Xte[yte == 0], 2)
Xtr6 = np.concatenate([Xtr, Ptr]).astype(np.float32); ytr6 = np.concatenate([ytr, np.full(len(Ptr), PL)])
X = np.concatenate([Xte, Pte]).astype(np.float32); yte6 = np.concatenate([yte, np.full(len(Pte), PL)])
side6 = np.concatenate([np.full(len(Xte), ""), side_pte])

ck = OUT / ("lstm_weights_planted_end%s.pth" % TAG)
torch.manual_seed(42)
cw = torch.tensor(len(ytr6) / (NC * np.bincount(ytr6, minlength=NC)), dtype=torch.float32)
tr = LSTMTrainer(F, 128, 2, NC, 0.3, lr=1e-3, epochs=40, batch_size=128, class_weights=cw)
if ck.exists():
    tr.model.load_state_dict(torch.load(ck))
else:
    t0 = time.time(); tr.fit(Xtr6, ytr6); print("trained in %.0fs" % (time.time() - t0))
    torch.save(tr.model.state_dict(), ck)
model = tr.model.eval()
pred = tr.predict(X)
acc = {"all": float((pred == yte6).mean()), "planted": float((pred[yte6 == PL] == PL).mean()),
       "normal": float((pred[yte6 == 0] == 0).mean())}
print("accuracy", acc, flush=True)
pick_rng = np.random.default_rng(7)
picks = {s: pick_rng.choice(np.where((yte6 == PL) & (pred == PL) & (side6 == s))[0], N_EX, replace=False)
         for s in ("A", "B")}
if SCRAMBLE:
    torch.manual_seed(RSEED); model = LSTMClassifier(F, 128, 2, NC, 0.3).eval()
    print("weights scrambled, seed", RSEED)


def predict(A):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(np.asarray(A, dtype=np.float32))), 1).numpy()


def li(v):
    a, b = v[LI_A].sum(), v[LI_B].sum()
    return float((a - b) / (a + b)) if a + b > 0 else np.nan


mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
bl, n_units = W // N_BLOCKS, N_BLOCKS * F
rng = np.random.default_rng(0)
bg_flat = np.concatenate([Xtr6[rng.choice(np.where(ytr6 == c)[0], N_BG, replace=False)]
                          for c in range(NC)]).reshape(-1, W * F)


def flat(pick):
    np.random.seed(1000)
    e = shap.KernelExplainer(lambda a: predict(np.asarray(a).reshape(-1, W, F)), bg_flat, link="identity")
    sv = np.array(e.shap_values(X[pick].reshape(-1, W * F), nsamples=FLAT_NSAMPLES, l1_reg=0, silent=True))
    if sv.shape[-1] == NC:
        sv = sv.transpose(2, 0, 1)
    return [s.sum(0) for s in np.abs(sv.reshape(NC, len(pick), W, F)[PL])]


def windowed(pick):
    out = []
    for n, i in enumerate(pick):
        np.random.seed(1000 + n); x = X[i]
        def f(m, _x=x):
            m = np.asarray(m)
            keep = np.repeat((m > 0.5).reshape(len(m), N_BLOCKS, F), bl, axis=1)
            return predict(np.where(keep, np.broadcast_to(_x, keep.shape), mean_window))
        ex = shap.KernelExplainer(f, np.zeros((1, n_units)), link="identity")
        s = np.array(ex.shap_values(np.ones(n_units), nsamples=WIN_NSAMPLES, l1_reg=0, silent=True))
        if s.ndim == 3:
            s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
        elif s.ndim == 2 and s.shape[0] == n_units:
            s = s.T
        out.append(np.abs(s[PL]).reshape(N_BLOCKS, F).sum(0))
    return out


def timeshap(pick):
    def fm(a):
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 2:
            a = a[None]
        return predict(a)[:, PL].reshape(-1, 1)
    out = []
    for i in pick:
        try:
            _, pr = tsx.local_pruning(fm, X[i:i + 1], {"tol": TS_TOL}, ts_baseline, 0, "entity")
            fe = tsx.local_feat(fm, X[i:i + 1], {"rs": TS_RS, "nsamples": TS_NSAMPLES},
                                0, "entity", ts_baseline, int(pr))
            sc = [x for x in fe.columns if "shap" in x.lower()][0]
            nc = [x for x in fe.columns if "feat" in x.lower()][0]
            v = np.zeros(F)
            for _, r in fe.iterrows():
                lab = str(r[nc])
                if "pruned" in lab.lower():
                    continue
                if lab in fc:
                    j = fc.index(lab)
                else:
                    dg = "".join(c for c in lab if c.isdigit()); j = int(dg) if dg else -1
                if 0 <= j < F:
                    v[j] += abs(float(r[sc]))
            if v.sum() > 0:
                out.append(v)
        except Exception:
            continue
    return out


def perturb(pick):
    out = []
    for i in pick:
        x = X[i]; p0 = predict(x[None])[0, PL]
        masked = np.stack([np.concatenate([x[:t], mean_window[t:]]) for t in range(W)])
        raw = p0 - predict(masked)[:, PL]
        imp = np.abs(raw - np.append(raw[1:], 0.0))
        per = np.zeros(F)
        for t in np.argsort(imp)[-3:]:
            ref = x.copy(); ref[t:] = mean_window[t:]
            p_ref = predict(ref[None])[0, PL]
            batch = np.repeat(ref[None], F, axis=0)
            for f in range(F):
                batch[f, t, f] = x[t, f]
            per += np.abs(predict(batch)[:, PL] - p_ref)
        out.append(per / 3)
    return out


METHODS = [("flat", flat), ("windowed", windowed), ("timeshap", timeshap), ("perturbation", perturb)]
if NOFLAT:
    METHODS = METHODS[1:]
res = {"scrambled": SCRAMBLE, "seed": RSEED if SCRAMBLE else None, "accuracy": acc,
       "picked": {s: [int(i) for i in p] for s, p in picks.items()}, "groups": {}, "summary": {}}
for m, fn in METHODS:
    t0 = time.time()
    lis = {s: [v for v in (li(f) for f in fn(picks[s])) if np.isfinite(v)] for s in ("A", "B")}
    res["groups"][m] = {s: {"LI_all": lis[s], "LI_mean": float(np.mean(lis[s]))} for s in lis}
    d = float(np.mean(lis["A"]) - np.mean(lis["B"]))
    p = float(stats.ttest_ind(lis["A"], lis["B"], equal_var=False).pvalue)
    correct = float(np.mean([v > 0 for v in lis["A"]] + [v < 0 for v in lis["B"]]))
    res["summary"][m] = {"dLI": d, "p": p, "LI_" + ENDS[0] + "_planted": float(np.mean(lis["A"])),
                         "LI_" + ENDS[1] + "_planted": float(np.mean(lis["B"])), "correct_sign": correct}
    print("%-13s LI %s-planted %+.3f %s-planted %+.3f  dLI %+.3f p=%.3g  correct end %.2f  (%.0fs)"
          % (m, ENDS[0], np.mean(lis["A"]), ENDS[1], np.mean(lis["B"]), d, p, correct, time.time() - t0), flush=True)
name = ("planted_end%s.json" % TAG) if not SCRAMBLE else (
    "planted_end%s_scramble.json" % TAG if RSEED == 123 else "planted_end%s_scramble_s%d.json" % (TAG, RSEED))
json.dump(res, open(OUT / name, "w"), indent=2)
print("saved", OUT / name)
