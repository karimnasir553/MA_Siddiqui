"""Ablation for TimeSHAP and the perturbation method.

The block/budget ablation (run_ablation.py) covers flat and windowed SHAP. This
one varies the settings of the other two methods and re-runs, on the SAME 20
windows per side as side_analysis_v2.json:
  - the side test (dLI per lateral fault, Welch t-test)
  - a deletion test (top-5 channels of the per-class mean attribution vs 100
    random 5-channel sets, on all test windows of that class)

Settings:
  TimeSHAP      nsamples in {50, 100*, 200, 500} at tol 0.025*;
                tol in {0.0, 0.025*, 0.1} at nsamples 100*
  Perturbation  top time steps in {1, 3*, 5}
  (* = the setting used in the thesis)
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
import timeshap.explainer as tsx  # noqa: E402
from scipy import stats  # noqa: E402
from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

OUT = ROOT / "results" / "robo_fleet"
PAIRS = [("wheel_vels_velocity_left", "wheel_vels_velocity_right"),
         ("wheel_status_current_ma_left", "wheel_status_current_ma_right"),
         ("wheel_status_pwm_left", "wheel_status_pwm_right")]
fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
Xtr = np.load(OUT / "X_train.npy")
W, F = Xte.shape[1], Xte.shape[2]
model = LSTMClassifier(F, 128, 2, 5, 0.3)
model.load_state_dict(torch.load(OUT / "lstm_weights.pth")); model.eval()
mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
side = json.loads((OUT / "side_analysis_v2.json").read_text())["groups"]
NAMES = {2: "added_load", 3: "cable", 4: "thumbtack"}
rng = np.random.default_rng(0)


def predict(X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(np.asarray(X, dtype=np.float32))), 1).numpy()


def LI(v):
    l = sum(v[fc.index(a)] for a, _ in PAIRS); r = sum(v[fc.index(b)] for _, b in PAIRS)
    return float((r - l) / (l + r)) if l + r > 0 else np.nan


def timeshap(i, cls, nsamples, tol):
    def fm(a):
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 2:
            a = a[None]
        return predict(a)[:, cls].reshape(-1, 1)
    try:
        if tol > 0:
            _, pr = tsx.local_pruning(fm, Xte[i:i + 1], {"tol": tol}, ts_baseline, 0, "entity")
            pr = int(pr)
        else:
            pr = 0
        fe = tsx.local_feat(fm, Xte[i:i + 1], {"rs": 42, "nsamples": nsamples},
                            0, "entity", ts_baseline, pr)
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
        return v if v.sum() > 0 else None
    except Exception:
        return None


def perturb(i, cls, topt):
    x = Xte[i]; p0 = predict(x[None])[0, cls]
    masked = np.stack([np.concatenate([x[:t], mean_window[t:]]) for t in range(W)])
    raw = p0 - predict(masked)[:, cls]
    imp = np.abs(raw - np.append(raw[1:], 0.0))
    per = np.zeros(F)
    for t in np.argsort(imp)[-topt:]:
        ref = x.copy(); ref[t:] = mean_window[t:]
        p_ref = predict(ref[None])[0, cls]
        batch = np.repeat(ref[None], F, axis=0)
        for f in range(F):
            batch[f, t, f] = x[t, f]
        per += np.abs(predict(batch)[:, cls] - p_ref)
    return per / topt


def run(label, fn):
    t0 = time.time(); rec = {}
    for c in (2, 3, 4):
        feats = {}
        for sd in ("L", "R"):
            feats[sd] = [v for v in (fn(i, c) for i in side["%d_%s" % (c, sd)]["picked"]) if v is not None]
        a = [LI(v) for v in feats["L"]]; b = [LI(v) for v in feats["R"]]
        _, p = stats.ttest_ind(b, a, equal_var=False)
        # deletion on all test windows of class c, ranking = mean over the 40 explained windows
        top = np.argsort(-np.mean(feats["L"] + feats["R"], axis=0))[:5]
        X = Xte[yte == c]; p0 = predict(X)[:, c]
        Xb = X.copy(); Xb[:, :, top] = mean_window[0, top]
        dt = float((p0 - predict(Xb)[:, c]).mean())
        rr = []
        for _ in range(100):
            ch = rng.choice(F, 5, replace=False); Xb = X.copy(); Xb[:, :, ch] = mean_window[0, ch]
            rr.append(float((p0 - predict(Xb)[:, c]).mean()))
        rec[NAMES[c]] = {"dLI": float(np.mean(b) - np.mean(a)), "p": float(p),
                         "n": [len(a), len(b)], "deletion_top5": dt, "deletion_random5": float(np.mean(rr))}
    rec["seconds"] = time.time() - t0
    print("%-28s " % label + "  ".join("%s dLI %+.3f (p=%.3g) del %.2f/%.2f" % (
        k, rec[k]["dLI"], rec[k]["p"], rec[k]["deletion_top5"], rec[k]["deletion_random5"])
        for k in NAMES.values()) + "  (%.0fs)" % rec["seconds"], flush=True)
    return rec


out = {"timeshap": {}, "perturbation": {}}
for ns in (50, 100, 200, 500):
    out["timeshap"]["nsamples=%d,tol=0.025" % ns] = run("TimeSHAP n=%d tol=0.025" % ns,
                                                         lambda i, c, ns=ns: timeshap(i, c, ns, 0.025))
    (OUT / "ablation_ts_pert.json").write_text(json.dumps(out, indent=2))
for tol in (0.0, 0.1):
    out["timeshap"]["nsamples=100,tol=%g" % tol] = run("TimeSHAP n=100 tol=%g" % tol,
                                                        lambda i, c, tol=tol: timeshap(i, c, 100, tol))
    (OUT / "ablation_ts_pert.json").write_text(json.dumps(out, indent=2))
for k in (1, 3, 5):
    out["perturbation"]["top_steps=%d" % k] = run("Perturbation top-steps=%d" % k,
                                                   lambda i, c, k=k: perturb(i, c, k))
    (OUT / "ablation_ts_pert.json").write_text(json.dumps(out, indent=2))
print("saved", OUT / "ablation_ts_pert.json")
