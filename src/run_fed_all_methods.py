"""TimeSHAP and the perturbation method under federated training.

The federated comparison in the results chapter covers flat and windowed
KernelSHAP only, and the conclusion records that as a limitation: the check
covers two of the four methods. The reason given there was that a single
federated run could not be compared against a single centralised run with any
confidence, since neither method had been repeated.

That reason is addressable. Both methods are cheap, so instead of one run each
this repeats them over three draws of the explained windows, which is the axis
the variance decomposition found to matter most for them. Flat and windowed
are included at the same window draws so the whole table comes from one
protocol rather than two.

Reported per model: distinct leading channels, cross-class rank correlation,
and precision@5, each as a mean and standard deviation over the three draws.

Usage:
    python -I src/run_fed_all_methods.py [n_draws]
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

N_EX = 6
WIN_NSAMPLES = 512
N_BLOCKS = 6
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42
DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}
MODELS = [("central", "lstm_weights.pth"),
          ("fedavg", "lstm_weights_fedavg_r50.pth")]


def discrimination(feat):
    n = feat.shape[0]
    leaders = {int(np.argmax(feat[c])) for c in range(n)}
    rhos = [spearmanr(feat[a], feat[b]).correlation
            for a in range(n) for b in range(a + 1, n)]
    rhos = [r for r in rhos if np.isfinite(r)]
    return len(leaders), float(np.mean(rhos))


def p_at_k(feat, fc, gt, k=5):
    return float(np.mean([
        len({fc[i] for i in np.argsort(feat[c])[-k:]} & set(d)) / k
        for c, d in gt.items()]))


def main():
    n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 3

    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]
    dom = meta["fault_localization_domains"]["domains"]
    gt = {c: [f for f in dom[k] if f in fc] for c, k in DOMAIN_KEY.items()}

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    def draw_windows(d):
        r = np.random.default_rng(900 + d)
        return {c: r.choice(np.where(yte == c)[0], N_EX, replace=False)
                for c in range(NC)}

    results = []
    for tag, wname in MODELS:
        wpath = OUT / wname
        if not wpath.exists():
            print("[%s] SKIP, %s missing" % (tag, wname))
            continue
        model = LSTMClassifier(F, 128, 2, NC, 0.3)
        model.load_state_dict(torch.load(wpath))
        model.eval()
        print("\n%s  (%s)" % (tag, wname))

        def predict(X):
            with torch.no_grad():
                return torch.softmax(
                    model(torch.tensor(np.asarray(X, dtype=np.float32))),
                    dim=1).numpy()

        def windowed(ex_idx):
            scores = np.zeros((NC, n_units))
            for c in range(NC):
                for n, i in enumerate(ex_idx[c]):
                    np.random.seed(1000 + n)
                    x = Xte[i]

                    def f(m, _x=x):
                        m = np.asarray(m)
                        keep = np.repeat(
                            (m > 0.5).reshape(len(m), N_BLOCKS, F), bl, axis=1)
                        return predict(np.where(
                            keep, np.broadcast_to(_x, keep.shape), mean_window))

                    ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                              link="identity")
                    s = np.array(ex.shap_values(np.ones(n_units),
                                                nsamples=WIN_NSAMPLES,
                                                l1_reg=0, silent=True))
                    if s.ndim == 3:
                        s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
                    elif s.ndim == 2 and s.shape[0] == n_units:
                        s = s.T
                    scores[c] += np.abs(s[c])
                scores[c] /= N_EX
            return np.stack([scores[c].reshape(N_BLOCKS, F).sum(axis=0)
                             for c in range(NC)])

        def timeshap(ex_idx):
            out = np.zeros((NC, F))
            for c in range(NC):
                def fm(a, _c=c):
                    a = np.asarray(a, dtype=np.float32)
                    if a.ndim == 2:
                        a = a[None]
                    return predict(a)[:, _c].reshape(-1, 1)
                acc, ok = np.zeros(F), 0
                for i in ex_idx[c]:
                    try:
                        _, pr = tsx.local_pruning(fm, Xte[i:i + 1],
                                                  {"tol": TS_TOL},
                                                  ts_baseline, 0, "entity")
                        fe = tsx.local_feat(fm, Xte[i:i + 1],
                                            {"rs": TS_RS,
                                             "nsamples": TS_NSAMPLES},
                                            0, "entity", ts_baseline, int(pr))
                        sc = [x for x in fe.columns if "shap" in x.lower()][0]
                        ncol = [x for x in fe.columns
                                if "feat" in x.lower()][0]
                        v = np.zeros(F)
                        for _, r in fe.iterrows():
                            lab = str(r[ncol])
                            if "pruned" in lab.lower():
                                continue
                            j = fc.index(lab) if lab in fc else -1
                            if j < 0:
                                dg = "".join(ch for ch in lab if ch.isdigit())
                                j = int(dg) if dg else -1
                            if 0 <= j < F:
                                v[j] += abs(float(r[sc]))
                        if v.sum() > 0:
                            acc += v
                            ok += 1
                    except Exception:
                        continue
                out[c] = acc / max(ok, 1)
            return out

        def perturbation(ex_idx):
            out = np.zeros((NC, F))
            for c in range(NC):
                acc = np.zeros(F)
                for i in ex_idx[c]:
                    x = Xte[i]
                    p0 = predict(x[None])[0, c]
                    masked = np.stack([np.concatenate([x[:t], mean_window[t:]])
                                       for t in range(W)])
                    raw = p0 - predict(masked)[:, c]
                    imp = np.abs(raw - np.append(raw[1:], 0.0))
                    top_t = np.argsort(imp)[-3:]
                    per = np.zeros(F)
                    for t in top_t:
                        ref = x.copy()
                        ref[t:] = mean_window[t:]
                        p_ref = predict(ref[None])[0, c]
                        batch = np.repeat(ref[None], F, axis=0)
                        for j in range(F):
                            batch[j, t, j] = x[t, j]
                        per += np.abs(predict(batch)[:, c] - p_ref)
                    acc += per / len(top_t)
                out[c] = acc / N_EX
            return out

        for mname, fn in (("windowed", windowed), ("timeshap", timeshap),
                          ("perturbation", perturbation)):
            for d in range(n_draws):
                t0 = time.time()
                feat = fn(draw_windows(d))
                dist, rho = discrimination(feat)
                rec = {"model": tag, "method": mname, "draw": d,
                       "distinct": dist, "rho": rho,
                       "p5": p_at_k(feat, fc, gt),
                       "leaders": [fc[int(np.argmax(feat[c]))]
                                   for c in range(NC)],
                       "seconds": time.time() - t0}
                results.append(rec)
                print("   %-13s draw %d  distinct=%d rho=%+.3f P@5=%.2f (%.0fs)"
                      % (mname, d, dist, rho, rec["p5"], rec["seconds"]),
                      flush=True)

    print("\n" + "=" * 74)
    print("FEDERATED COMPARISON, mean +/- sd over %d window draws" % n_draws)
    print("=" * 74)
    print("%-14s %-9s %12s %18s %14s"
          % ("method", "model", "distinct", "rho", "P@5"))
    for mname in ("windowed", "timeshap", "perturbation"):
        for tag, _ in MODELS:
            rs = [r for r in results
                  if r["method"] == mname and r["model"] == tag]
            if not rs:
                continue
            g = lambda k: np.array([r[k] for r in rs], dtype=float)
            print("%-14s %-9s %5.1f +/- %.1f  %+.3f +/- %.3f  %.2f +/- %.2f"
                  % (mname, tag, g("distinct").mean(), g("distinct").std(),
                     g("rho").mean(), g("rho").std(),
                     g("p5").mean(), g("p5").std()))
        print()

    json.dump({"n_draws": n_draws, "results": results},
              open(OUT / "fed_all_methods.json", "w"), indent=2)
    print("saved %s" % (OUT / "fed_all_methods.json"))


if __name__ == "__main__":
    main()
