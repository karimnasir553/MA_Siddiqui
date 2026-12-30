"""Fleet-size curve again, against the random-weight reference.

run_fleet_size.py measured dLI with windowed SHAP and TimeSHAP against zero.
Windowed SHAP later failed the random-weight check (run_scramble_compare.py),
so this script re-scores the same 11 cached federations (1, 2, 3 and 4
robots, 50 rounds, seed 42) on the same windows (15 per side, rng 77, picked
exactly as in run_fleet_size.py) with the two methods that passed, TimeSHAP
and the perturbation method, and subtracts the mean dLI of five random-weight
LSTMs (seeds 123, 1, 2, 3, 4) explained on the same windows.

Readout per federation and fault: dLI(trained) - mean dLI(random), with a
bootstrap interval over windows. The curve of that excess against fleet size
is the fleet-size result with the free part removed.

Usage: python -I src/run_fed_recheck.py
Writes results/robo_fleet/fed_recheck.json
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
from sklearn.model_selection import train_test_split  # noqa: E402
from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"
N_EX = 15
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
RSEEDS = [123, 1, 2, 3, 4]
SUBSETS = [(0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 2),
           (0, 1, 2), (1, 2, 3), (0, 2, 3), (0, 1, 2, 3)]
PAIRS = [("wheel_vels_velocity_left", "wheel_vels_velocity_right"),
         ("wheel_status_current_ma_left", "wheel_status_current_ma_right"),
         ("wheel_status_pwm_left", "wheel_status_pwm_right")]
SIDES = {2: {"left_load_2.5kg": "L", "right_load_2.5kg": "R"},
         3: {"Left Wheel Cable": "L", "Right Wheel Cable": "R"},
         4: {"left_wheel": "L", "right_wheel": "R"}}

meta = json.loads((DATA / "metadata.json").read_text())
fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
names = [meta["class_names"][str(i)] for i in range(meta["num_classes"])]
y_all = np.load(DATA / "targets.npy").astype(np.int64)
sessions = json.loads((DATA / "window_session_names.json").read_text())
client_ids = np.load(OUT / "client_ids.npy")
_, idx_test = train_test_split(np.arange(len(y_all)), test_size=0.2, random_state=42, stratify=y_all)
Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
Xtr = np.load(OUT / "X_train.npy")
NC, W, F = meta["num_classes"], Xte.shape[1], Xte.shape[2]
side_of = np.array([SIDES.get(int(y_all[j]), {}).get(sessions[j].split("/")[2], "") for j in idx_test])
client_of = client_ids[idx_test]
LI_L = [fc.index(a) for a, _ in PAIRS]
LI_R = [fc.index(b) for _, b in PAIRS]
mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)


def cache_for(sub):
    if len(sub) == 1:
        return OUT / ("lstm_weights_local_c%d.pth" % sub[0])
    if len(sub) == 4:
        return OUT / "lstm_weights_fedavg_r50.pth"
    return OUT / ("lstm_weights_fleet_%s.pth" % "".join(map(str, sub)))


def li(v):
    l, r = v[LI_L].sum(), v[LI_R].sum()
    return float((r - l) / (r + l)) if r + l > 0 else np.nan


def make_predict(m):
    def predict(X):
        with torch.no_grad():
            return torch.softmax(m(torch.tensor(np.asarray(X, dtype=np.float32))), 1).numpy()
    return predict


def timeshap_lis(predict, pick, cls):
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
                out.append(li(v))
        except Exception:
            continue
    return [x for x in out if np.isfinite(x)]


def perturb_lis(predict, pick, cls):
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
        out.append(li(per / 3))
    return [x for x in out if np.isfinite(x)]


METHODS = [("timeshap", timeshap_lis), ("perturbation", perturb_lis)]

# picks exactly as run_fleet_size.py
rng = np.random.default_rng(77)
picks = {}
for lab in sorted(SIDES):
    for sub in SUBSETS:
        sel = {}
        for s in ("L", "R"):
            pool = np.where((yte == lab) & (side_of == s) & np.isin(client_of, sub))[0]
            sel[s] = rng.choice(pool, min(N_EX, len(pool)), replace=False) if len(pool) else pool
        picks[(lab, sub)] = sel

models = {}
for sub in SUBSETS:
    m = LSTMClassifier(F, 128, 2, NC, 0.3); m.load_state_dict(torch.load(cache_for(sub))); models[sub] = m.eval()
randoms = {}
for s in RSEEDS:
    torch.manual_seed(s); randoms[s] = LSTMClassifier(F, 128, 2, NC, 0.3).eval()

boot = np.random.default_rng(0)
res = {"n_ex": N_EX, "random_seeds": RSEEDS, "cells": [], "curves": {}}
prev = {}
if (OUT / "fed_recheck.json").exists():   # resume: keep cells already done
    for c in json.load(open(OUT / "fed_recheck.json"))["cells"]:
        prev[(c["method"], c["fault"], tuple(c["subset"]))] = c
for mname, fn in METHODS:
    for lab in sorted(SIDES):
        by_size = {}
        for sub in SUBSETS:
            sel = picks[(lab, sub)]
            key = (mname, names[lab], tuple(int(c) for c in sub))
            if key in prev:
                res["cells"].append(prev[key]); by_size.setdefault(len(sub), []).append(prev[key]["excess"])
                continue
            t0 = time.time()
            tL, tR = fn(make_predict(models[sub]), sel["L"], lab), fn(make_predict(models[sub]), sel["R"], lab)
            rr = [(fn(make_predict(randoms[s]), sel["L"], lab), fn(make_predict(randoms[s]), sel["R"], lab))
                  for s in RSEEDS]
            dt = np.mean(tR) - np.mean(tL)
            dr = float(np.mean([np.mean(r) - np.mean(l) for l, r in rr]))
            smp = lambda x: np.asarray(x)[boot.integers(0, len(x), len(x))].mean()
            bs = np.array([(smp(tR) - smp(tL)) - np.mean([smp(r) - smp(l) for l, r in rr]) for _ in range(2000)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
            p0 = float(stats.ttest_ind(tR, tL, equal_var=False).pvalue)
            cell = {"method": mname, "fault": names[lab], "subset": list(sub), "size": len(sub),
                    "dLI_trained": float(dt), "p_vs_zero": p0, "dLI_random_mean": dr,
                    "excess": float(dt - dr), "ci95": [float(lo), float(hi)], "p_excess": p}
            res["cells"].append(cell)
            json.dump(res, open(OUT / "fed_recheck.json", "w"), indent=2)
            by_size.setdefault(len(sub), []).append(dt - dr)
            print("%-12s %-18s %-12s trained %+.3f random %+.3f excess %+.3f [%+.3f,%+.3f] p=%.3f (%.0fs)"
                  % (mname, names[lab], str(sub), dt, dr, dt - dr, lo, hi, p, time.time() - t0), flush=True)
        curve = {str(k): float(np.mean(v)) for k, v in sorted(by_size.items())}
        res["curves"]["%s|%s" % (mname, names[lab])] = curve
        print("  curve (excess by fleet size):", curve, flush=True)
        json.dump(res, open(OUT / "fed_recheck.json", "w"), indent=2)
        json.dump(res, open(OUT / "fed_recheck.json", "w"), indent=2)
print("saved", OUT / "fed_recheck.json")
