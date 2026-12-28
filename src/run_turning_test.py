"""Turning-direction test: a second ground truth with a known physical cause.

The robot drives the two routes (map_inside, map_outside) in opposite turning
directions: on map_inside the right wheel runs faster, on map_outside the left.
A model trained to tell the routes apart should therefore rely on the turning
channels. Fixed before looking at any attribution (physics, not data):

  TURNING = wheel speed L/R, yaw rate (imu angvel_z, odom angtw_z),
            heading (odom orient z/w, imu orient z/w)       -> 8 of 26 channels

Steps: train an LSTM (same architecture and settings as the fault model) on the
route label, explain 20 test windows per route with windowed SHAP, TimeSHAP and
the perturbation method (same settings as run_side_v2.py), then score
precision@k against TURNING and against the channels that measurably differ
between routes, and run a deletion test.

Usage: python -I src/run_turning_test.py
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
from sklearn.model_selection import train_test_split  # noqa: E402
from src.models.lstm_classifier import LSTMTrainer  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"
N_EX, WIN_NSAMPLES, N_BLOCKS = 20, 512, 6
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
TURNING = ["wheel_vels_velocity_left", "wheel_vels_velocity_right",
           "imu_imu_angvel_z", "odom_odo_angtw_z",
           "odom_odo_orient_z", "odom_odo_orient_w",
           "imu_imu_orient_z", "imu_imu_orient_w"]
KS = (1, 3, 5)

y_all = np.load(DATA / "targets.npy")
sessions = json.loads((DATA / "window_session_names.json").read_text())
route_all = np.array([0 if "map_inside" in s else 1 for s in sessions])
idx_tr, idx_te = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                  random_state=42, stratify=y_all)
Xtr, Xte = np.load(OUT / "X_train.npy"), np.load(OUT / "X_test.npy")
rtr, rte = route_all[idx_tr], route_all[idx_te]
fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
W, F = Xte.shape[1], Xte.shape[2]
print("routes train", np.bincount(rtr), "test", np.bincount(rte))

# ---- train the route model ------------------------------------------------
ck = OUT / "lstm_weights_route.pth"
torch.manual_seed(42)
tr = LSTMTrainer(F, 128, 2, 2, 0.3, lr=1e-3, epochs=40, batch_size=128)
if ck.exists():
    tr.model.load_state_dict(torch.load(ck))
else:
    t0 = time.time(); tr.fit(Xtr, rtr); print("trained in %.0fs" % (time.time() - t0))
    torch.save(tr.model.state_dict(), ck)
model = tr.model.eval()
acc = float((tr.predict(Xte) == rte).mean())
print("route accuracy %.3f" % acc)


def predict(X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(np.asarray(X, dtype=np.float32))), 1).numpy()


# ---- channels that measurably differ between routes (raw data) ------------
m = Xtr.mean(axis=1)
d = np.abs(m[rtr == 0].mean(0) - m[rtr == 1].mean(0)) / (m.std(0) + 1e-9)
measured = [fc[i] for i in np.argsort(-d)[:len(TURNING)]]
print("measured top-8:", measured)

# ---- explainers (same as run_side_v2.py) ----------------------------------
mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
bl, n_units = W // N_BLOCKS, N_BLOCKS * F


def windowed(pick, cls):
    out = []
    for n, i in enumerate(pick):
        np.random.seed(1000 + n); x = Xte[i]
        def f(mm, _x=x):
            mm = np.asarray(mm)
            keep = np.repeat((mm > 0.5).reshape(len(mm), N_BLOCKS, F), bl, axis=1)
            return predict(np.where(keep, np.broadcast_to(_x, keep.shape), mean_window))
        ex = shap.KernelExplainer(f, np.zeros((1, n_units)), link="identity")
        s = np.array(ex.shap_values(np.ones(n_units), nsamples=WIN_NSAMPLES, l1_reg=0, silent=True))
        if s.ndim == 3:
            s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(2, -1)
        elif s.ndim == 2 and s.shape[0] == n_units:
            s = s.T
        out.append(np.abs(s[cls]).reshape(N_BLOCKS, F).sum(axis=0))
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


def prec(v, ref):
    g = {fc.index(x) for x in ref}
    return [len(set(np.argsort(v)[-k:]) & g) / k for k in KS]


rng = np.random.default_rng(7)
picks = {r: rng.choice(np.where(rte == r)[0], N_EX, replace=False) for r in (0, 1)}
res = {"accuracy": acc, "turning_set": TURNING, "measured_top8": measured,
       "random_baseline": len(TURNING) / F, "methods": {}}
for name, fn in [("Windowed SHAP", windowed), ("TimeSHAP", timeshap), ("Perturbation", perturb)]:
    t0 = time.time(); rec = {}
    feats = {r: fn(picks[r], r) for r in (0, 1)}
    mean_v = np.mean([np.mean(feats[r], axis=0) for r in (0, 1)], axis=0)
    rec["top5"] = [fc[i] for i in np.argsort(-mean_v)[:5]]
    rec["P_turning"] = prec(mean_v, TURNING)
    rec["P_measured"] = prec(mean_v, measured)
    # deletion: blank top-5 vs random 5, on all test windows of each route
    drops, rdrops = [], []
    for r in (0, 1):
        X = Xte[rte == r]; p0 = predict(X)[:, r]
        top = np.argsort(-np.mean(feats[r], axis=0))[:5]
        Xb = X.copy(); Xb[:, :, top] = mean_window[0, top]
        drops.append(float((p0 - predict(Xb)[:, r]).mean()))
        rr = []
        for _ in range(100):
            ch = rng.choice(F, 5, replace=False); Xb = X.copy(); Xb[:, :, ch] = mean_window[0, ch]
            rr.append(float((p0 - predict(Xb)[:, r]).mean()))
        rdrops.append(float(np.mean(rr)))
    rec["deletion_top5"], rec["deletion_random5"] = float(np.mean(drops)), float(np.mean(rdrops))
    rec["seconds"] = time.time() - t0
    res["methods"][name] = rec
    print("%-14s top5 %s" % (name, rec["top5"]))
    print("               P@1/3/5 turning %s  measured %s  deletion %.3f vs random %.3f  (%.0fs)"
          % (["%.2f" % x for x in rec["P_turning"]], ["%.2f" % x for x in rec["P_measured"]],
             rec["deletion_top5"], rec["deletion_random5"], rec["seconds"]), flush=True)

(OUT / "turning_test.json").write_text(json.dumps(res, indent=2))
print("saved", OUT / "turning_test.json")
