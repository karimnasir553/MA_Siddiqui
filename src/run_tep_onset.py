"""Fault-start test on the Tennessee Eastman Process: does the explanation put
its weight on the time steps after the fault starts?

In every TEP test file (d<NN>_te.dat) the fault starts at sample 160; samples
0-159 are normal. A window of 20 samples starting at s = 160 - k holds k normal
steps and 20 - k faulted ones. For each of the five faults used in
run_tep_root.py we take the windows with k = 4 ... 16 (13 per fault, 65 in
all) and explain the fault class with the trained LSTM from run_tep_root.py
(lstm_weights_tep.pth). Per window,

    post share = |attribution| on steps >= k / total |attribution| over time.

If the explanation ignored time it would give (20 - k) / 20 on average; that is
the chance level, and the excess over it is the score. The reference is the
same windows explained on random-weight LSTMs (--scramble [--seed=N]).

Time resolution: flat KernelSHAP and the perturbation method per step
(perturbation: the WinIT step importance), TimeSHAP per event (local_event, no
pruning), windowed SHAP per 5-step block, spread evenly over its steps.

Usage: python -I src/run_tep_onset.py [--scramble] [--seed=N] [--noflat]
Writes results/tep/onset_tep.json or onset_tep_scramble[_s<N>].json
"""
import json, pathlib, sys, time, warnings
import numpy as np
import torch

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)
warnings.filterwarnings("ignore")
import shap  # noqa: E402
import timeshap.explainer as tsx  # noqa: E402
from src.models.lstm_classifier import LSTMClassifier, LSTMTrainer  # noqa: E402

RAW, OUT = ROOT_DIR / "data" / "tep" / "raw", ROOT_DIR / "results" / "tep"
FAULTS, ONSET, KS = [4, 5, 6, 7, 14], 160, list(range(4, 17))
N_BG, FLAT_NSAMPLES, WIN_NSAMPLES, N_BLOCKS, TS_NSAMPLES, TS_RS = 8, 60, 512, 4, 100, 42
SCRAMBLE = "--scramble" in sys.argv
NOFLAT = "--noflat" in sys.argv
RSEED = next((int(x.split("=")[1]) for x in sys.argv if x.startswith("--seed=")), 123)

meta = json.load(open(OUT / "meta.json")); names = meta["classes"]; W = meta["window"]
Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
NC, F = len(names), Xtr.shape[2]


def load(i, test):
    a = np.loadtxt(RAW / ("d%02d%s.dat" % (i, "_te" if test else "")))
    return a.T if a.shape[0] == 52 else a


n0 = load(0, False); mu, sd = n0.mean(0), n0.std(0) + 1e-8   # as in tep_prepare.py
X, cls, kk = [], [], []
for c, f in enumerate(FAULTS, 1):
    a = (load(f, True) - mu) / sd
    for k in KS:
        s = ONSET - k; X.append(a[s:s + W]); cls.append(c); kk.append(k)
X, cls, kk = np.array(X, dtype=np.float32), np.array(cls), np.array(kk)

tr = LSTMTrainer(F, 128, 2, NC, 0.3)
tr.model.load_state_dict(torch.load(OUT / "lstm_weights_tep.pth")); model = tr.model.eval()
pred = tr.predict(X)
print("onset windows", len(X), "classified as their fault: %.2f" % (pred == cls).mean(), flush=True)
if SCRAMBLE:
    torch.manual_seed(RSEED); model = LSTMClassifier(F, 128, 2, NC, 0.3).eval()
    print("weights scrambled, seed", RSEED)


def predict(A):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(np.asarray(A, dtype=np.float32))), 1).numpy()


# Baseline = normal operation. The all-class mean would include IDV6, whose
# values reach about 90 sd, so "removing" an input would make it look faulty.
mean_window = np.tile(Xtr[ytr == 0].mean(axis=(0, 1)), (W, 1)).astype(np.float32)
ts_baseline = Xtr[ytr == 0].mean(axis=0, keepdims=True).astype(np.float32)
bl, n_units = W // N_BLOCKS, N_BLOCKS * F
brng = np.random.default_rng(0)
bg_flat = Xtr[brng.choice(np.where(ytr == 0)[0], N_BG * NC, replace=False)].reshape(-1, W * F)


def flat(i):
    np.random.seed(1000)
    e = shap.KernelExplainer(lambda a: predict(np.asarray(a).reshape(-1, W, F)), bg_flat, link="identity")
    sv = np.array(e.shap_values(X[i].reshape(1, -1), nsamples=FLAT_NSAMPLES, l1_reg=0, silent=True))
    if sv.shape[-1] == NC:
        sv = sv.transpose(2, 0, 1)
    return np.abs(sv.reshape(NC, W, F)[cls[i]]).sum(1)


def windowed(i):
    np.random.seed(1000 + int(i)); x = X[i]; c = cls[i]
    def f(m):
        m = np.asarray(m)
        keep = np.repeat((m > 0.5).reshape(len(m), N_BLOCKS, F), bl, axis=1)
        return predict(np.where(keep, np.broadcast_to(x, keep.shape), mean_window))
    ex = shap.KernelExplainer(f, np.zeros((1, n_units)), link="identity")
    s = np.array(ex.shap_values(np.ones(n_units), nsamples=WIN_NSAMPLES, l1_reg=0, silent=True))
    if s.ndim == 3:
        s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
    elif s.ndim == 2 and s.shape[0] == n_units:
        s = s.T
    blocks = np.abs(s[c]).reshape(N_BLOCKS, F).sum(1)
    return np.repeat(blocks / bl, bl)


def timeshap(i):
    c = cls[i]
    def fm(a):
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 2:
            a = a[None]
        return predict(a)[:, c].reshape(-1, 1)
    ev = tsx.local_event(fm, X[i:i + 1], {"rs": TS_RS, "nsamples": TS_NSAMPLES}, 0, "entity", ts_baseline, 0)
    v = np.zeros(W)
    for _, r in ev.iterrows():
        lab = str(r["Feature"])
        if lab.startswith("Event"):
            v[W + int(lab.split()[-1])] = abs(float(r["Shapley Value"]))
    return v


def perturb(i):
    x = X[i]; c = cls[i]; p0 = predict(x[None])[0, c]
    masked = np.stack([np.concatenate([x[:t], mean_window[t:]]) for t in range(W)])
    raw = p0 - predict(masked)[:, c]
    return np.abs(raw - np.append(raw[1:], 0.0))


METHODS = [("flat", flat), ("windowed", windowed), ("timeshap", timeshap), ("perturbation", perturb)]
if NOFLAT:
    METHODS = METHODS[1:]
res = {"scrambled": SCRAMBLE, "seed": RSEED if SCRAMBLE else None, "k": kk.tolist(),
       "cls": [names[c] for c in cls], "correct": (pred == cls).tolist(), "results": {}}
for m, fn in METHODS:
    t0 = time.time(); post, exc = [], []
    for i in range(len(X)):
        v = fn(i); k = kk[i]
        ps = float(v[k:].sum() / v.sum()) if v.sum() > 0 else np.nan
        post.append(ps); exc.append(ps - (W - k) / W)
    exc = np.array(exc); res["results"][m] = {"post_share": post, "excess": exc.tolist()}
    by = {names[c]: float(np.nanmean(exc[cls == c])) for c in range(1, NC)}
    print("%-13s excess over chance %+.3f  per fault %s  (%.0fs)" % (m, np.nanmean(exc),
          {a: round(b, 3) for a, b in by.items()}, time.time() - t0), flush=True)
name = "onset_tep.json" if not SCRAMBLE else (
    "onset_tep_scramble.json" if RSEED == 123 else "onset_tep_scramble_s%d.json" % RSEED)
json.dump(res, open(OUT / name, "w"), indent=2)
print("saved", OUT / name)
