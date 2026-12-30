"""Side test on the CWRU bearing data: drive end versus fan end.

Same design as run_side_v2.py on MoboFleet. An LSTM with the same
architecture and training settings (2 x 128, dropout 0.3, Adam 1e-3, batch
128, 40 epochs, inverse-frequency class weights) is trained on the fault type
only. For each fault type, 20 test windows with the fault at the drive end and
20 with it at the fan end are explained by the four methods, and

    LI = (DE - FE) / (DE + FE)

is computed per window from the summed |attribution| of the 8 DE and the 8 FE
channels. dLI = mean LI(drive-end faults) - mean LI(fan-end faults), Welch
test. Positive dLI means the explanation moves to the end that carries the
fault.

Control: normal windows have no faulty end. They are split by motor load
(0-1 HP against 2-3 HP), and dLI between the halves should be zero.

--scramble: same windows, LSTM with fresh random weights (seed 123), as the
random-weight reference. --seed=N sets that seed (other seeds write
side_cwru_scramble_s<N>.json). --noflat skips flat KernelSHAP.

Usage: python -I src/run_cwru_side.py [n_per_group] [--scramble]
Writes results/cwru/side_cwru.json (or side_cwru_scramble.json).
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

OUT = ROOT / "results" / "cwru"
N_BG, FLAT_NSAMPLES, WIN_NSAMPLES, N_BLOCKS = 8, 60, 512, 4
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SCRAMBLE = "--scramble" in sys.argv
NOFLAT = "--noflat" in sys.argv
RSEED = next((int(x.split("=")[1]) for x in sys.argv if x.startswith("--seed=")), 123)
n_ex = int(args[0]) if args else 20

meta = json.load(open(OUT / "meta.json"))
names = meta["classes"]
fc = [str(x) for x in np.load(OUT / "feature_cols.npy")]
Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
side_te, load_te = np.load(OUT / "side_test.npy"), np.load(OUT / "load_test.npy")
NC, W, F = len(names), Xte.shape[1], Xte.shape[2]
DE_IDX = [i for i, c in enumerate(fc) if c.startswith("DE")]
FE_IDX = [i for i, c in enumerate(fc) if c.startswith("FE")]

ck = OUT / "lstm_weights_cwru.pth"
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
per_end = {e: float((pred[side_te == e] == yte[side_te == e]).mean()) for e in ("DE", "FE")}
print("accuracy %.3f  per class %s  per end %s" % (acc, per_class, per_end))

if SCRAMBLE:
    torch.manual_seed(RSEED)
    model = LSTMClassifier(F, 128, 2, NC, 0.3).eval()
    print("weights scrambled: fresh random LSTM")


def predict(X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(np.asarray(X, dtype=np.float32))), 1).numpy()


def predict_flat(a):
    return predict(np.asarray(a).reshape(-1, W, F))


def li(v):
    de, fe = v[DE_IDX].sum(), v[FE_IDX].sum()
    return float((de - fe) / (de + fe)) if de + fe > 0 else np.nan


rng = np.random.default_rng(0)
bg_flat = np.concatenate([Xtr[rng.choice(np.where(ytr == c)[0], N_BG, replace=False)]
                          for c in range(NC)]).reshape(-1, W * F)
mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
bl, n_units = W // N_BLOCKS, N_BLOCKS * F


def flat(pick, cls):
    np.random.seed(1000)
    e = shap.KernelExplainer(predict_flat, bg_flat, link="identity")
    sv = np.array(e.shap_values(Xte[pick].reshape(-1, W * F), nsamples=FLAT_NSAMPLES,
                                l1_reg=0, silent=True))
    if sv.shape[-1] == NC:
        sv = sv.transpose(2, 0, 1)
    sv4 = np.abs(sv.reshape(NC, len(pick), W, F)[cls])
    return [s.sum(0) for s in sv4]


def windowed(pick, cls):
    out = []
    for n, i in enumerate(pick):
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
        out.append(np.abs(s[cls]).reshape(N_BLOCKS, F).sum(0))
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
            if v.sum() > 0:
                out.append(v)
        except Exception:
            continue
    return out


def perturb(pick, cls):
    out = []
    for i in pick:
        x = Xte[i]; p0 = predict(x[None])[0, cls]
        masked = np.stack([np.concatenate([x[:t], mean_window[t:]]) for t in range(W)])
        raw = p0 - predict(masked)[:, cls]
        imp = np.abs(raw - np.append(raw[1:], 0.0))
        per = np.zeros(F)
        for t in np.argsort(imp)[-3:]:
            ref = x.copy(); ref[t:] = mean_window[t:]
            p_ref = predict(ref[None])[0, cls]
            batch = np.repeat(ref[None], F, axis=0)
            for f in range(F):
                batch[f, t, f] = x[t, f]
            per += np.abs(predict(batch)[:, cls] - p_ref)
        out.append(per / 3)
    return out


METHODS = [("flat", flat), ("windowed", windowed), ("timeshap", timeshap), ("perturbation", perturb)]
if NOFLAT:
    METHODS = METHODS[1:]
pick_rng = np.random.default_rng(7)
groups = []
for c in (1, 2, 3):
    for e in ("DE", "FE"):
        sel = np.where((yte == c) & (side_te == e))[0]
        groups.append(("%s_%s" % (names[c], e), c, pick_rng.choice(sel, min(n_ex, len(sel)), replace=False)))
for half, loads in (("low", (0, 1)), ("high", (2, 3))):
    sel = np.where((yte == 0) & np.isin(load_te, loads))[0]
    groups.append(("normal_%s" % half, 0, pick_rng.choice(sel, min(n_ex, len(sel)), replace=False)))

res = {"scrambled": SCRAMBLE, "accuracy": acc, "per_class": per_class, "per_end": per_end,
       "groups": {}, "summary": {}}
for key, c, pick in groups:
    rec = {"picked": [int(p) for p in pick]}
    for m, fn in METHODS:
        t0 = time.time()
        feats = fn(pick, c)
        lis = [v for v in (li(f) for f in feats) if np.isfinite(v)]
        rec[m] = {"LI_all": lis, "LI_mean": float(np.mean(lis)) if lis else None,
                  "mean_feat": np.mean(feats, 0).tolist() if feats else None,
                  "n": len(lis), "seconds": time.time() - t0}
        print("  [%-16s] %-13s LI %+.3f (n=%d, %.0fs)" % (key, m, rec[m]["LI_mean"] or 0, len(lis),
                                                        rec[m]["seconds"]), flush=True)
    res["groups"][key] = rec

for a, b, label in [("inner_race_DE", "inner_race_FE", "inner_race"), ("ball_DE", "ball_FE", "ball"),
                    ("outer_race_DE", "outer_race_FE", "outer_race"),
                    ("normal_low", "normal_high", "normal_control")]:
    row = {}
    for m, _ in METHODS:
        x, y = res["groups"][a][m]["LI_all"], res["groups"][b][m]["LI_all"]
        t, p = stats.ttest_ind(x, y, equal_var=False)
        row[m] = {"dLI": float(np.mean(x) - np.mean(y)), "p": float(p)}
    res["summary"][label] = row
    print("%-15s %s" % (label, "  ".join("%s %+.3f (p=%.3g)" % (m, row[m]["dLI"], row[m]["p"])
                                          for m, _ in METHODS)), flush=True)
path = OUT / (("side_cwru_scramble.json" if RSEED == 123 else "side_cwru_scramble_s%d.json" % RSEED)
              if SCRAMBLE else "side_cwru.json")
json.dump(res, open(path, "w"), indent=2)
print("saved", path)
