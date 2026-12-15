"""Which random draw actually moves the result?

Every dispersion figure in the thesis comes from run_shap_seeds.py, which
varies one thing: the seed SHAP uses to sample coalitions. The background set
and the explained windows are held fixed there. So "0.48 +/- 0.04" is the
spread over coalition sampling alone.

Three independent draws feed a KernelSHAP result:

    A  coalition seed      which coalitions SHAP samples
    B  background draw     which 40 training windows form the reference set
    C  explained windows   which 30 test windows get explained

This varies each one while holding the other two fixed, five draws per block,
and reports the spread within each. The comparison of the three spreads is the
point: if B or C is much wider than A, the intervals in the thesis are
measured on the least informative axis and have to be restated.

There is a structural asymmetry worth noting in the result. Flat KernelSHAP
imputes absent cells from 40 sampled training windows, so it has a background
draw. Windowed SHAP uses the per-channel mean of the whole training set, which
is deterministic, so block B does not apply to it at all. If the background
draw turns out to dominate, that is a property the windowed configuration does
not share, and it is a second reason to prefer it beyond cost.

Usage:
    python -I src/run_draw_variance.py [draws_per_block]
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

import shap  # noqa: E402

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

N_BG, N_EX = 8, 6              # per class: 40 background, 30 explained
FLAT_NSAMPLES = 60
WIN_NSAMPLES = 512
N_BLOCKS = 6
DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}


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
    n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 5

    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]
    dom = meta["fault_localization_domains"]["domains"]
    gt = {c: [f for f in dom[k] if f in fc] for c, k in DOMAIN_KEY.items()}

    model = LSTMClassifier(F, 128, 2, NC, 0.3)
    model.load_state_dict(torch.load(OUT / "lstm_weights.pth"))
    model.eval()

    def predict(X):
        with torch.no_grad():
            return torch.softmax(
                model(torch.tensor(np.asarray(X, dtype=np.float32))),
                dim=1).numpy()

    def predict_flat(a):
        return predict(np.asarray(a).reshape(-1, W, F))

    def draw_background(d):
        r = np.random.default_rng(500 + d)
        return np.concatenate([
            Xtr[r.choice(np.where(ytr == c)[0], N_BG, replace=False)]
            for c in range(NC)]).reshape(-1, W * F)

    def draw_windows(d):
        r = np.random.default_rng(900 + d)
        return {c: r.choice(np.where(yte == c)[0], N_EX, replace=False)
                for c in range(NC)}

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    def run_flat(bg, ex_idx, seed):
        np.random.seed(seed)
        Xex = np.concatenate([Xte[ex_idx[c]] for c in range(NC)]
                             ).reshape(-1, W * F)
        e = shap.KernelExplainer(predict_flat, bg, link="identity")
        sv = np.array(e.shap_values(Xex, nsamples=FLAT_NSAMPLES, l1_reg=0,
                                    silent=True))
        if sv.shape[-1] == NC:
            sv = sv.transpose(2, 0, 1)
        sv4 = sv.reshape(NC, len(Xex), W, F)
        return np.stack([np.abs(sv4[c]).mean(axis=(0, 1)) for c in range(NC)])

    def run_windowed(ex_idx, seed):
        np.random.seed(seed)
        scores = np.zeros((NC, n_units))
        for c in range(NC):
            for i in ex_idx[c]:
                x = Xte[i]

                def f(m, _x=x):
                    m = np.asarray(m)
                    keep = np.repeat((m > 0.5).reshape(len(m), N_BLOCKS, F),
                                     bl, axis=1)
                    return predict(np.where(keep,
                                            np.broadcast_to(_x, keep.shape),
                                            mean_window))

                ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                          link="identity")
                s = np.array(ex.shap_values(np.ones(n_units),
                                            nsamples=WIN_NSAMPLES, l1_reg=0,
                                            silent=True))
                if s.ndim == 3:
                    s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(NC, -1)
                elif s.ndim == 2 and s.shape[0] == n_units:
                    s = s.T
                scores[c] += np.abs(s[c])
            scores[c] /= N_EX
        return np.stack([scores[c].reshape(N_BLOCKS, F).sum(axis=0)
                         for c in range(NC)])

    # Block definitions: (name, applies_to, how to build the three draws)
    BLOCKS = [
        ("A coalition seed", ("flat", "windowed"),
         lambda d: (0, 0, 1000 + d)),
        ("B background draw", ("flat",),
         lambda d: (d, 0, 1000)),
        ("C explained windows", ("flat", "windowed"),
         lambda d: (0, d, 1000)),
    ]

    results = []
    for bname, applies, mk in BLOCKS:
        print("\n%s  (%d draws)" % (bname, n_draws))
        for method in ("flat", "windowed"):
            if method not in applies:
                print("   %-9s not applicable (baseline is the training mean, "
                      "which has no draw)" % method)
                continue
            recs = []
            for d in range(n_draws):
                bg_d, win_d, seed = mk(d)
                ex_idx = draw_windows(win_d)
                t0 = time.time()
                if method == "flat":
                    feat = run_flat(draw_background(bg_d), ex_idx, seed)
                else:
                    feat = run_windowed(ex_idx, seed)
                dist, rho = discrimination(feat)
                rec = {"block": bname, "method": method, "draw": d,
                       "bg_draw": bg_d, "win_draw": win_d, "seed": seed,
                       "distinct": dist, "rho": rho,
                       "p5": p_at_k(feat, fc, gt),
                       "leader0": fc[int(np.argmax(feat[0]))],
                       "seconds": time.time() - t0}
                recs.append(rec)
                results.append(rec)
                print("   %-9s draw %d  distinct=%d rho=%+.3f P@5=%.2f (%.0fs)"
                      % (method, d, dist, rho, rec["p5"], rec["seconds"]),
                      flush=True)
            g = lambda k: np.array([r[k] for r in recs], dtype=float)
            print("   %-9s SPREAD   distinct %.1f+/-%.1f   rho %+.3f+/-%.3f"
                  "   P@5 %.2f+/-%.2f"
                  % (method, g("distinct").mean(), g("distinct").std(),
                     g("rho").mean(), g("rho").std(),
                     g("p5").mean(), g("p5").std()), flush=True)

    print("\n" + "=" * 78)
    print("WHICH DRAW MOVES THE ANSWER?   standard deviation within each block")
    print("=" * 78)
    print("%-22s %-10s %10s %10s %10s" % ("varying", "method", "sd distinct",
                                          "sd rho", "sd P@5"))
    for bname, applies, _ in BLOCKS:
        for method in ("flat", "windowed"):
            rs = [r for r in results
                  if r["block"] == bname and r["method"] == method]
            if not rs:
                continue
            g = lambda k: np.array([r[k] for r in rs], dtype=float)
            print("%-22s %-10s %10.2f %10.3f %10.3f"
                  % (bname, method, g("distinct").std(), g("rho").std(),
                     g("p5").std()))

    path = OUT / "draw_variance.json"
    json.dump({"n_draws": n_draws, "results": results},
              open(path, "w"), indent=2)
    print("\nsaved %s" % path)
    print("\nThe thesis currently reports block A only. If B or C is wider, "
          "every interval has to be restated.")


if __name__ == "__main__":
    main()
