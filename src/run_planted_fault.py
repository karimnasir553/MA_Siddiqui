"""Planted-fault test: a ground truth we put there ourselves.

Copies of normal windows get an artificial bump of +1.5 (standardised units,
i.e. 1.5 sd) on ONE channel (imu_imu_angvel_x) during ONE second (time steps
20-29 of 60) and become a sixth class, "planted". The originals stay in the
normal class, so a planted window differs from a normal one ONLY by the bump:
any model that separates the two must use that channel at that time.

An LSTM with the fault model's architecture and settings is trained on the six
classes. Each of the four methods (same settings as run_side_v2.py) explains
20 planted test windows for the planted class. Scored:
  - rank of the planted channel among 26 (1 = top), hit@1, hit@3
  - time: does the top time block (windowed SHAP) / top time step
    (perturbation) fall inside the planted second
  - deletion: blank the planted channel vs a random other channel

Usage: python -I src/run_planted_fault.py [amplitude] [--scramble]
  --scramble: pick the same windows with the trained model, then replace its
  weights with a fresh random initialisation and explain those windows again
  amplitude defaults to 1.5; other values write planted_fault_amp<a>.json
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
from src.models.lstm_classifier import LSTMTrainer  # noqa: E402

OUT = ROOT / "results" / "robo_fleet"
CHAN, T0, T1 = "imu_imu_angvel_x", 20, 30
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
SCRAMBLE = "--scramble" in sys.argv  # weight-randomisation sanity check
AMP = float(_args[0]) if _args else 1.5
TAG = ("" if AMP == 1.5 else "_amp%g" % AMP)
OTAG = TAG + ("_scramble" if SCRAMBLE else "")
N_EX, N_BG, FLAT_NSAMPLES, WIN_NSAMPLES, N_BLOCKS = 20, 8, 60, 512, 6
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
PL = 5

fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
ci = fc.index(CHAN)
Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
W, F = Xte.shape[1], Xte.shape[2]


def plant(X):
    X = X.copy(); X[:, T0:T1, ci] += AMP; return X


Ptr, Pte = plant(Xtr[ytr == 0]), plant(Xte[yte == 0])
Xtr6 = np.concatenate([Xtr, Ptr]).astype(np.float32)
ytr6 = np.concatenate([ytr, np.full(len(Ptr), PL)])
Xte6 = np.concatenate([Xte, Pte]).astype(np.float32)
yte6 = np.concatenate([yte, np.full(len(Pte), PL)])
print("planted train %d test %d" % (len(Ptr), len(Pte)))

ck = OUT / ("lstm_weights_planted%s.pth" % TAG)
torch.manual_seed(42)
tr = LSTMTrainer(F, 128, 2, 6, 0.3, lr=1e-3, epochs=40, batch_size=128)
if ck.exists():
    tr.model.load_state_dict(torch.load(ck))
else:
    t0 = time.time(); tr.fit(Xtr6, ytr6); print("trained in %.0fs" % (time.time() - t0))
    torch.save(tr.model.state_dict(), ck)
model = tr.model.eval()
pred = tr.predict(Xte6)
acc_all = float((pred == yte6).mean())
acc_pl = float((pred[yte6 == PL] == PL).mean())
acc_norm = float((pred[yte6 == 0] == 0).mean())
print("accuracy all %.3f  planted %.3f  normal %.3f" % (acc_all, acc_pl, acc_norm))


def predict(X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(np.asarray(X, dtype=np.float32))), 1).numpy()


def predict_flat(a):
    return predict(np.asarray(a).reshape(-1, W, F))


mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
bl, n_units = W // N_BLOCKS, N_BLOCKS * F
rng = np.random.default_rng(0)
bg_flat = np.concatenate([Xtr6[rng.choice(np.where(ytr6 == c)[0], N_BG, replace=False)]
                          for c in range(6)]).reshape(-1, W * F)
# explain planted test windows the model classifies correctly
cand = np.where((yte6 == PL) & (pred == PL))[0]
pick = np.random.default_rng(7).choice(cand, min(N_EX, len(cand)), replace=False)
X = Xte6
if SCRAMBLE:
    from src.models.lstm_classifier import LSTMClassifier
    torch.manual_seed(123)
    model = LSTMClassifier(F, 128, 2, 6, 0.3).eval()
    print("weights scrambled: fresh random LSTM")


def flat(pick, cls):
    np.random.seed(1000)
    e = shap.KernelExplainer(predict_flat, bg_flat, link="identity")
    sv = np.array(e.shap_values(X[pick].reshape(-1, W * F), nsamples=FLAT_NSAMPLES, l1_reg=0, silent=True))
    if sv.shape[-1] == 6:
        sv = sv.transpose(2, 0, 1)
    sv4 = np.abs(sv.reshape(6, len(pick), W, F)[cls])
    return [s.sum(0) for s in sv4], [s.sum(1) for s in sv4]


def windowed(pick, cls):
    ch, tm = [], []
    for n, i in enumerate(pick):
        np.random.seed(1000 + n); x = X[i]
        def f(m, _x=x):
            m = np.asarray(m)
            keep = np.repeat((m > 0.5).reshape(len(m), N_BLOCKS, F), bl, axis=1)
            return predict(np.where(keep, np.broadcast_to(_x, keep.shape), mean_window))
        ex = shap.KernelExplainer(f, np.zeros((1, n_units)), link="identity")
        s = np.array(ex.shap_values(np.ones(n_units), nsamples=WIN_NSAMPLES, l1_reg=0, silent=True))
        if s.ndim == 3:
            s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(6, -1)
        elif s.ndim == 2 and s.shape[0] == n_units:
            s = s.T
        u = np.abs(s[cls]).reshape(N_BLOCKS, F)
        ch.append(u.sum(0)); tm.append(np.repeat(u.sum(1), bl))
    return ch, tm


def timeshap(pick, cls):
    def fm(a):
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 2:
            a = a[None]
        return predict(a)[:, cls].reshape(-1, 1)
    ch = []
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
                ch.append(v)
        except Exception:
            continue
    return ch, None


def perturb(pick, cls):
    ch, tm = [], []
    for i in pick:
        x = X[i]; p0 = predict(x[None])[0, cls]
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
        ch.append(per / 3); tm.append(imp)
    return ch, tm


# deletion: blank the planted channel vs each other channel
Xp = Pte; p0 = predict(Xp)[:, PL]
def blank(c):
    Xb = Xp.copy(); Xb[:, :, c] = mean_window[0, c]; return float((p0 - predict(Xb)[:, PL]).mean())
del_planted = blank(ci)
del_others = [blank(c) for c in range(F) if c != ci]
print("deletion: planted channel %.3f, other channels mean %.3f max %.3f"
      % (del_planted, np.mean(del_others), np.max(del_others)))

res = {"scrambled": SCRAMBLE, "channel": CHAN, "time_steps": [T0, T1], "amplitude": AMP,
       "accuracy_all": acc_all, "accuracy_planted": acc_pl, "accuracy_normal": acc_norm,
       "deletion_planted_channel": del_planted, "deletion_other_mean": float(np.mean(del_others)),
       "deletion_other_max": float(np.max(del_others)), "methods": {}}
for name, fn in [("Windowed SHAP", windowed), ("TimeSHAP", timeshap),
                 ("Perturbation", perturb), ("Flat KernelSHAP", flat)]:
    t0 = time.time()
    ch, tm = fn(pick, PL)
    ranks = [int((np.argsort(-v) == ci).nonzero()[0][0]) + 1 for v in ch]
    mean_v = np.mean(ch, axis=0)
    rec = {"n": len(ch), "rank_per_window": ranks,
           "hit1": float(np.mean([r == 1 for r in ranks])),
           "hit3": float(np.mean([r <= 3 for r in ranks])),
           "median_rank": float(np.median(ranks)),
           "top3_of_mean": [fc[i] for i in np.argsort(-mean_v)[:3]],
           "seconds": time.time() - t0}
    if tm is not None:
        rec["time_hit"] = float(np.mean([T0 <= int(np.argmax(t)) < T1 for t in tm]))
    res["methods"][name] = rec
    print("%-16s hit@1 %.2f hit@3 %.2f median rank %.0f  time-hit %s  top3 %s  (%.0fs)"
          % (name, rec["hit1"], rec["hit3"], rec["median_rank"],
             "%.2f" % rec["time_hit"] if "time_hit" in rec else "n/a",
             rec["top3_of_mean"], rec["seconds"]), flush=True)
    (OUT / ("planted_fault%s.json" % OTAG)).write_text(json.dumps(res, indent=2))
print("saved", OUT / ("planted_fault%s.json" % OTAG))
