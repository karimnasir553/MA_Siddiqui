"""Phase test on the ITSC induction-motor data: which phase is short-circuited.

Same design as run_side_v2.py (MoboFleet) and run_cwru_side.py (CWRU). An LSTM
with the same architecture and training settings is trained on the severity
only (healthy, 10, 20, 30, 40 %); the faulted phase is never in the label.

For each phase p, 20 test windows with the fault in p are explained for their
own class by the four methods. Per window the score of each phase is the
summed |attribution| over time and over its four channels (RMS, 60, 120,
180 Hz), and share_p = s_p / (s_A + s_B + s_C).

    D_p = mean share_p (fault in p) - mean share_p (fault in another phase)

is the phase analogue of dLI: it cancels a fixed preference for one channel.
D = mean of D_A, D_B, D_C; positive means the explanation moves to the faulted
phase. Hit rate: windows whose largest share is the faulted phase (chance 1/3).

Control: the 17 healthy test windows have no faulted phase. The first 6 and
the last 6 (no overlap) are compared; every D_p should be zero.

--scramble [--seed=N]: same windows, LSTM with fresh random weights.
--noflat: skip flat KernelSHAP.

Usage: python -I src/run_itsc_phase.py [--scramble] [--seed=N] [--noflat]
Writes results/itsc/phase_itsc.json, or phase_itsc_scramble[_s<N>].json.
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

OUT = ROOT / "results" / "itsc"
N_EX, N_BG, FLAT_NSAMPLES, WIN_NSAMPLES, N_BLOCKS = 20, 8, 60, 512, 4
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
SCRAMBLE = "--scramble" in sys.argv
NOFLAT = "--noflat" in sys.argv
RSEED = next((int(x.split("=")[1]) for x in sys.argv if x.startswith("--seed=")), 123)

meta = json.load(open(OUT / "meta.json"))
names = meta["classes"]
fc = [str(x) for x in np.load(OUT / "feature_cols.npy")]
Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
ph_te = np.load(OUT / "phase_test.npy")
NC, W, F = len(names), Xte.shape[1], Xte.shape[2]
PHASE_OF = np.array(["ABC".index(c.split("_")[0]) for c in fc])   # channel -> phase


def phase_scores(v):
    return np.array([v[PHASE_OF == k].sum() for k in range(3)])

ck = OUT / "lstm_weights_itsc.pth"
torch.manual_seed(42)
cw = torch.tensor(len(ytr) / (NC * np.bincount(ytr, minlength=NC)), dtype=torch.float32)
tr = LSTMTrainer(F, 128, 2, NC, 0.3, lr=1e-3, epochs=40, batch_size=128, class_weights=cw)
if ck.exists():
    tr.model.load_state_dict(torch.load(ck))
else:
    t0 = time.time(); tr.fit(Xtr, ytr); print("trained in %.0fs" % (time.time() - t0))
    torch.save(tr.model.state_dict(), ck)
model = tr.model.eval()
pred = tr.predict(Xte)
acc = float((pred == yte).mean())
per_class = {names[c]: float((pred[yte == c] == c).mean()) for c in range(NC)}
per_phase = {p: float((pred[ph_te == p] == yte[ph_te == p]).mean()) for p in "ABC"}
print("accuracy %.3f  per class %s  per phase %s" % (acc, per_class, per_phase))

if SCRAMBLE:
    torch.manual_seed(RSEED)
    model = LSTMClassifier(F, 128, 2, NC, 0.3).eval()
    print("weights scrambled: fresh random LSTM, seed", RSEED)


def predict(X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(np.asarray(X, dtype=np.float32))), 1).numpy()


def predict_flat(a):
    return predict(np.asarray(a).reshape(-1, W, F))


rng = np.random.default_rng(0)
bg_flat = np.concatenate([Xtr[rng.choice(np.where(ytr == c)[0], N_BG, replace=False)]
                          for c in range(NC)]).reshape(-1, W * F)
mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
bl, n_units = W // N_BLOCKS, N_BLOCKS * F


def flat(pick, cls):
    out = []
    for c in np.unique(cls):
        idx = [k for k in range(len(pick)) if cls[k] == c]
        np.random.seed(1000)
        e = shap.KernelExplainer(predict_flat, bg_flat, link="identity")
        sv = np.array(e.shap_values(Xte[pick[idx]].reshape(-1, W * F), nsamples=FLAT_NSAMPLES,
                                    l1_reg=0, silent=True))
        if sv.shape[-1] == NC:
            sv = sv.transpose(2, 0, 1)
        sv4 = np.abs(sv.reshape(NC, len(idx), W, F)[c])
        out += list(zip(idx, [s.sum(0) for s in sv4]))
    return [v for _, v in sorted(out, key=lambda t: t[0])]


def windowed(pick, cls):
    out = []
    for n, (i, c) in enumerate(zip(pick, cls)):
        np.random.seed(1000 + n); x = Xte[i]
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


def timeshap(pick, cls):
    out = []
    for i, c in zip(pick, cls):
        def fm(a, _c=c):
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 2:
                a = a[None]
            return predict(a)[:, _c].reshape(-1, 1)
        v = np.full(F, np.nan)
        try:
            _, pr = tsx.local_pruning(fm, Xte[i:i + 1], {"tol": TS_TOL}, ts_baseline, 0, "entity")
            fe = tsx.local_feat(fm, Xte[i:i + 1], {"rs": TS_RS, "nsamples": TS_NSAMPLES},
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
            if v.sum() == 0:
                v = np.full(F, np.nan)
        except Exception:
            pass
        out.append(v)
    return out


def perturb(pick, cls):
    out = []
    for i, c in zip(pick, cls):
        x = Xte[i]; p0 = predict(x[None])[0, c]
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

pick_rng = np.random.default_rng(7)
groups = {}
for p in "ABC":
    sel = np.where(ph_te == p)[0]
    groups[p] = pick_rng.choice(sel, N_EX, replace=False)
hl = np.where(yte == 0)[0]
# 17 healthy test windows (stride 250, length 1000): the first and last 6 do not overlap
groups["healthy_first"], groups["healthy_last"] = hl[:6], hl[-6:]

res = {"scrambled": SCRAMBLE, "seed": RSEED if SCRAMBLE else None, "accuracy": acc,
       "per_class": per_class, "per_phase": per_phase, "groups": {}, "summary": {}}
for key, pick in groups.items():
    cls = yte[pick]
    rec = {"picked": [int(i) for i in pick]}
    for m, fn in METHODS:
        t0 = time.time()
        sh = []
        for v in fn(pick, cls):
            ok = np.all(np.isfinite(v)) and v.sum() > 0
            sh.append((phase_scores(v) / v.sum()).tolist() if ok else None)
        rec[m] = {"shares": sh, "seconds": time.time() - t0}
        ok = [s for s in sh if s is not None]
        print("  [%-13s] %-13s mean shares A/B/C %s (n=%d, %.0fs)"
              % (key, m, np.round(np.mean(ok, 0), 3) if ok else None, len(ok), rec[m]["seconds"]), flush=True)
    res["groups"][key] = rec


def sh_of(key, m, p):
    return np.array([s["ABC".index(p)] for s in res["groups"][key][m]["shares"] if s is not None])


for m, _ in METHODS:
    row, Ds = {}, []
    hits = []
    for p in "ABC":
        own = sh_of(p, m, p)
        other = np.concatenate([sh_of(q, m, p) for q in "ABC" if q != p])
        t, pv = stats.ttest_ind(own, other, equal_var=False)
        row["D_" + p] = {"D": float(own.mean() - other.mean()), "p": float(pv)}
        Ds.append(own.mean() - other.mean())
        hits += [int(np.argmax(s) == "ABC".index(p)) for s in res["groups"][p][m]["shares"] if s is not None]
    row["D"] = float(np.mean(Ds)); row["hit_rate"] = float(np.mean(hits)); row["n_hits"] = len(hits)
    ctrl = {}
    for p in "ABC":
        a, b = sh_of("healthy_first", m, p), sh_of("healthy_last", m, p)
        t, pv = stats.ttest_ind(a, b, equal_var=False)
        ctrl[p] = {"D": float(a.mean() - b.mean()), "p": float(pv)}
    row["control"] = ctrl
    res["summary"][m] = row
    print("%-13s D %+.3f  (A %+.3f p=%.3g, B %+.3f p=%.3g, C %+.3f p=%.3g)  hit %.2f  control max|D| %.3f min p %.3g"
          % (m, row["D"], row["D_A"]["D"], row["D_A"]["p"], row["D_B"]["D"], row["D_B"]["p"],
             row["D_C"]["D"], row["D_C"]["p"], row["hit_rate"],
             max(abs(c["D"]) for c in ctrl.values()), min(c["p"] for c in ctrl.values())), flush=True)

name = "phase_itsc.json" if not SCRAMBLE else (
    "phase_itsc_scramble.json" if RSEED == 123 else "phase_itsc_scramble_s%d.json" % RSEED)
json.dump(res, open(OUT / name, "w"), indent=2)
print("saved", OUT / name)
