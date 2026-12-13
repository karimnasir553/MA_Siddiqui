"""A block-aligned federated background for windowed SHAP.

The federated configuration of Section 3.3 gives every absent coalition unit
the per-channel training mean. Each client sends F = 26 scalars, the server
averages them weighted by sample count, and the baseline window is that mean
vector repeated across all 60 timesteps.

That baseline is flat in time, while the coalition unit of windowed SHAP is a
(block, channel) pair. So a unit covering timesteps 0-9 and a unit covering
timesteps 50-59 are both replaced by the same value, even though the two
positions in a window are not interchangeable: a robot entering a turn reads
differently at the start of a window than at the end. The baseline therefore
carries less structure than the partition it is serving.

The block-aligned background matches the two. Each client sends a (B, F) table
of per-block, per-channel means instead of an (F,) vector, the server averages
those weighted by sample count, and an absent unit (b, j) is replaced by the
fleet mean of channel j over block b.

    disclosure      flat mean        B * F = 156 scalars  (B = 6)
                    block-aligned    F = 26 scalars
    both            one round, no raw window, no generative model

Still nothing but summary statistics leaves a robot, and the whole exchange is
one round. The question this script answers is whether the extra 130 numbers
buy anything.

Usage:
    python -I src/run_fed_background.py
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

N_EX = 6
N_BLOCKS = 6
NSAMPLES = 512
SEEDS = 3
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
        len(set(fc[i] for i in np.argsort(feat[c])[-k:]) & set(d)) / k
        for c, d in gt.items()
    ]))


def client_baselines(Xtr, client_tr, n_clients, W, F, n_blocks):
    """What each client would send, and what the server would average.

    Returns (flat_mean, block_mean, disclosure) where flat_mean is (W, F) with
    every row identical and block_mean is (W, F) built from a (B, F) table.
    Both are computed as a sample-count weighted average of per-client
    statistics, which is exactly what the server can form from the messages.
    """
    bl = W // n_blocks
    per_client_flat = np.zeros((n_clients, F))
    per_client_block = np.zeros((n_clients, n_blocks, F))
    counts = np.zeros(n_clients)

    for k in range(n_clients):
        sel = client_tr == k
        counts[k] = sel.sum()
        if counts[k] == 0:
            continue
        xk = Xtr[sel]                                   # (n_k, W, F)
        per_client_flat[k] = xk.mean(axis=(0, 1))       # F scalars sent
        per_client_block[k] = xk.reshape(-1, n_blocks, bl, F).mean(axis=(0, 2))

    w = counts / counts.sum()
    flat_vec = (per_client_flat * w[:, None]).sum(axis=0)
    block_tab = (per_client_block * w[:, None, None]).sum(axis=0)

    flat_mean = np.tile(flat_vec, (W, 1)).astype(np.float32)
    block_mean = np.repeat(block_tab, bl, axis=0).astype(np.float32)
    disclosure = {"flat_scalars_per_client": int(F),
                  "block_scalars_per_client": int(n_blocks * F),
                  "clients": int(n_clients),
                  "client_window_counts": counts.astype(int).tolist()}
    return flat_mean, block_mean, disclosure


def main():
    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F
    dom = meta["fault_localization_domains"]["domains"]
    gt = {c: [f for f in dom[k] if f in fc] for c, k in DOMAIN_KEY.items()}

    # Recover which client each training window came from.
    from sklearn.model_selection import train_test_split
    y_all = np.load(DATA / "targets.npy")
    client_ids = np.load(OUT / "client_ids.npy")
    idx_train, _ = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                    random_state=42, stratify=y_all)
    client_tr = client_ids[idx_train]
    n_clients = int(client_ids.max()) + 1

    flat_mean, block_mean, disclosure = client_baselines(
        Xtr, client_tr, n_clients, W, F, N_BLOCKS)
    print("clients: %s" % disclosure["client_window_counts"])
    print("disclosure per client: flat %d scalars, block-aligned %d scalars"
          % (disclosure["flat_scalars_per_client"],
             disclosure["block_scalars_per_client"]))
    drift = np.abs(block_mean - flat_mean).mean()
    print("mean |block mean - flat mean| over the window: %.4f "
          "(standardised units)\n" % drift)

    rng = np.random.default_rng(0)
    _ = {c: rng.choice(np.where(ytr == c)[0], 8, replace=False)
         for c in range(NC)}                 # keep the draw order aligned
    ex_idx = {c: rng.choice(np.where(yte == c)[0], N_EX, replace=False)
              for c in range(NC)}

    results = {"disclosure": disclosure, "drift": float(drift), "runs": []}

    for tag, wname in MODELS:
        wpath = OUT / wname
        if not wpath.exists():
            print("[%s] SKIP, %s missing" % (tag, wname))
            continue
        model = LSTMClassifier(F, 128, 2, NC, 0.3)
        model.load_state_dict(torch.load(wpath))
        model.eval()

        def predict(X):
            with torch.no_grad():
                return torch.softmax(
                    model(torch.tensor(np.asarray(X, dtype=np.float32))),
                    dim=1).numpy()

        for bname, ref in (("flat_mean", flat_mean),
                           ("block_aligned", block_mean)):
            recs = []
            for seed in range(SEEDS):
                np.random.seed(2000 + seed)
                t0 = time.time()
                scores = np.zeros((NC, n_units))
                for c in range(NC):
                    for i in ex_idx[c]:
                        x = Xte[i]

                        def f(m, _x=x, _ref=ref):
                            m = np.asarray(m)
                            keep = np.repeat(
                                (m > 0.5).reshape(len(m), N_BLOCKS, F), bl,
                                axis=1)
                            return predict(np.where(
                                keep, np.broadcast_to(_x, keep.shape), _ref))

                        ex = shap.KernelExplainer(f, np.zeros((1, n_units)),
                                                  link="identity")
                        s = np.array(ex.shap_values(np.ones(n_units),
                                                    nsamples=NSAMPLES,
                                                    l1_reg=0, silent=True))
                        if s.ndim == 3:
                            s = s[:, 0, :] if s.shape[1] == 1 \
                                else s.reshape(NC, -1)
                        elif s.ndim == 2 and s.shape[0] == n_units:
                            s = s.T
                        scores[c] += np.abs(s[c])
                    scores[c] /= N_EX
                feat = np.stack([scores[c].reshape(N_BLOCKS, F).sum(axis=0)
                                 for c in range(NC)])
                d, rho = discrimination(feat)
                recs.append({"model": tag, "baseline": bname, "seed": seed,
                             "distinct": d, "rho": rho,
                             "p5": p_at_k(feat, fc, gt),
                             "seconds": time.time() - t0,
                             "leaders": [fc[int(np.argmax(feat[c]))]
                                         for c in range(NC)]})
                print("[%-7s %-13s seed %d] distinct=%d rho=%+.3f P@5=%.2f "
                      "(%.1fs)" % (tag, bname, seed, d, rho, recs[-1]["p5"],
                                   recs[-1]["seconds"]), flush=True)
            results["runs"].extend(recs)

    print("\n" + "=" * 68)
    print("%-9s %-14s %7s %18s %14s" % ("model", "baseline", "distinct",
                                        "rho", "P@5"))
    print("=" * 68)
    for tag, _ in MODELS:
        for bname in ("flat_mean", "block_aligned"):
            rs = [r for r in results["runs"]
                  if r["model"] == tag and r["baseline"] == bname]
            if not rs:
                continue
            g = lambda k: np.array([r[k] for r in rs], dtype=float)
            print("%-9s %-14s %3.1f+/-%.1f  %+.3f +/- %.3f  %.2f +/- %.2f"
                  % (tag, bname, g("distinct").mean(), g("distinct").std(),
                     g("rho").mean(), g("rho").std(),
                     g("p5").mean(), g("p5").std()))

    path = OUT / "fed_background.json"
    json.dump(results, open(path, "w"), indent=2)
    print("\nsaved %s" % path)


if __name__ == "__main__":
    main()
