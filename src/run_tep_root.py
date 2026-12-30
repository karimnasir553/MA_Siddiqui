"""Root-cause test on the Tennessee Eastman Process: does the explanation rank
the variable where the fault enters first?

For five TEP faults the variable the disturbance acts on is known from the
process (ROOT below; VERIFY the sets against Chiang, Russell and Braatz 2001
and the TEP root-cause literature before citing). The classifier is only told
the fault number. An LSTM with the same settings as on MoboFleet (2 x 128,
dropout 0.3, Adam 1e-3, batch 128, 40 epochs, class weights) is trained on
normal + the five faults (tep_prepare.py). For each fault, 20 correctly
classified test windows are explained for their own class with the four
methods. Per window we record whether the top-ranked variable is in the root
set (hit@1), whether any root variable is in the top 3 (hit@3), and the share
of total |attribution| on the root set. The reference is the same windows
explained on random-weight LSTMs (--scramble [--seed=N]).

Usage: python -I src/run_tep_root.py [--scramble] [--seed=N] [--noflat]
Writes results/tep/root_tep.json or root_tep_scramble[_s<N>].json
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

OUT = ROOT_DIR / "results" / "tep"
# Variables the disturbance acts on directly, or the manipulated variable
# that the control loop moves to reject it.
ROOT = {
    "IDV4": ["XMEAS9", "XMV10"],             # reactor cooling water inlet temperature step
    "IDV5": ["XMEAS22", "XMV11"],            # condenser cooling water inlet temperature step
    "IDV6": ["XMEAS1", "XMV3"],              # A feed loss (stream 1)
    "IDV7": ["XMEAS4", "XMV4"],              # C header pressure loss (stream 4)
    "IDV14": ["XMEAS9", "XMEAS21", "XMV10"], # reactor cooling water valve sticking
}
N_EX, N_BG, FLAT_NSAMPLES, WIN_NSAMPLES, N_BLOCKS = 20, 8, 60, 512, 4
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
SCRAMBLE = "--scramble" in sys.argv
NOFLAT = "--noflat" in sys.argv
RSEED = next((int(x.split("=")[1]) for x in sys.argv if x.startswith("--seed=")), 123)

meta = json.load(open(OUT / "meta.json")); names = meta["classes"]
fc = [str(x) for x in np.load(OUT / "feature_cols.npy")]
Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
X, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
NC, W, F = len(names), X.shape[1], X.shape[2]

ck = OUT / "lstm_weights_tep.pth"
torch.manual_seed(42)
cw = torch.tensor(len(ytr) / (NC * np.bincount(ytr, minlength=NC)), dtype=torch.float32)
tr = LSTMTrainer(F, 128, 2, NC, 0.3, lr=1e-3, epochs=40, batch_size=128, class_weights=cw)
if ck.exists():
    tr.model.load_state_dict(torch.load(ck))
else:
    t0 = time.time(); tr.fit(Xtr, ytr); print("trained in %.0fs" % (time.time() - t0))
    torch.save(tr.model.state_dict(), ck)
model = tr.model.eval()
pred = tr.predict(X)
per_class = {names[c]: float((pred[yte == c] == c).mean()) for c in range(NC)}
print("accuracy %.3f  per class %s" % ((pred == yte).mean(), per_class), flush=True)
rng = np.random.default_rng(7)
picks = {}
for c in range(1, NC):
    ok = np.where((yte == c) & (pred == c))[0]
    picks[c] = rng.choice(ok, min(N_EX, len(ok)), replace=False) if len(ok) else ok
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


def flat(pick, c):
    np.random.seed(1000)
    e = shap.KernelExplainer(lambda a: predict(np.asarray(a).reshape(-1, W, F)), bg_flat, link="identity")
    sv = np.array(e.shap_values(X[pick].reshape(-1, W * F), nsamples=FLAT_NSAMPLES, l1_reg=0, silent=True))
    if sv.shape[-1] == NC:
        sv = sv.transpose(2, 0, 1)
    return [s.sum(0) for s in np.abs(sv.reshape(NC, len(pick), W, F)[c])]


def windowed(pick, c):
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
        out.append(np.abs(s[c]).reshape(N_BLOCKS, F).sum(0))
    return out


def timeshap(pick, c):
    def fm(a):
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 2:
            a = a[None]
        return predict(a)[:, c].reshape(-1, 1)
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
                    dg = "".join(ch for ch in lab if ch.isdigit()); j = int(dg) if dg else -1
                if 0 <= j < F:
                    v[j] += abs(float(r[sc]))
            out.append(v)
        except Exception:
            out.append(np.full(F, np.nan))
    return out


def perturb(pick, c):
    out = []
    for i in pick:
        x = X[i]; p0 = predict(x[None])[0, c]
        masked = np.stack([np.concatenate([x[:t], mean_window[t:]]) for t in range(W)])
        raw = p0 - predict(masked)[:, c]
        imp = np.abs(raw - np.append(raw[1:], 0.0))
        per = np.zeros(F)
        for t in np.argsort(imp)[-3:]:
            ref = x.copy(); ref[t:] = mean_window[t:]
            p_ref = predict(ref[None])[0, c]
            batch = np.repeat(ref[None], F, axis=0)
            for f in range(F):
                batch[f, t, f] = x[t, f]
            per += np.abs(predict(batch)[:, c] - p_ref)
        out.append(per / 3)
    return out


METHODS = [("flat", flat), ("windowed", windowed), ("timeshap", timeshap), ("perturbation", perturb)]
if NOFLAT:
    METHODS = METHODS[1:]
res = {"scrambled": SCRAMBLE, "seed": RSEED if SCRAMBLE else None, "per_class_accuracy": per_class,
       "root": ROOT, "picked": {names[c]: [int(i) for i in p] for c, p in picks.items()}, "results": {}}
for m, fn in METHODS:
    for c in range(1, NC):
        nm = names[c]; ridx = [fc.index(v) for v in ROOT[nm]]
        if len(picks[c]) == 0:
            continue
        t0 = time.time(); vs = [v for v in fn(picks[c], c) if np.all(np.isfinite(v)) and v.sum() > 0]
        h1 = [int(np.argmax(v) in ridx) for v in vs]
        h3 = [int(len(set(np.argsort(v)[-3:]) & set(ridx)) > 0) for v in vs]
        sh = [float(v[ridx].sum() / v.sum()) for v in vs]
        top = [fc[int(np.argmax(v))] for v in vs]
        res["results"].setdefault(m, {})[nm] = {"hit1": h1, "hit3": h3, "root_share": sh, "top": top}
        print("%-13s %-6s n=%2d hit@1 %.2f hit@3 %.2f root share %.3f (chance %.3f) top %s (%.0fs)"
              % (m, nm, len(vs), np.mean(h1), np.mean(h3), np.mean(sh), len(ridx) / F,
                 max(set(top), key=top.count), time.time() - t0), flush=True)
name = "root_tep.json" if not SCRAMBLE else (
    "root_tep_scramble.json" if RSEED == 123 else "root_tep_scramble_s%d.json" % RSEED)
json.dump(res, open(OUT / name, "w"), indent=2)
print("saved", OUT / name)
