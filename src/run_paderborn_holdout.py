"""Does the participation result reproduce on Paderborn?

E9 on MoboFleet found that holding a robot out of training costs a lot of
accuracy and almost no side signal: 0.959 to 0.839 on accuracy, 0.206 to 0.212
on the attribution. The participation gap of Yuan et al. (ICLR 2022), defined
on expected risk, did not appear on the explanation.

This is the same test on bearings. Four leave-one-client-out federations, each
trained on three of the four (healthy, outer, inner) code triples and evaluated
twice:

    seen     the test windows of the three codes that contributed
    unseen   the test windows of the held-out client's three codes

The readout is the discrimination measure defined in run_paderborn_fleet.py:

    D = rho_null - rho_fault

with rho_fault the Spearman correlation between the outer-ring and inner-ring
attribution vectors over 36 units, and rho_null the same correlation between
two random halves of the healthy class, which is the noise floor and the
control. A participation gap on the explanation would show as D falling from
seen to unseen. A gap on accuracy alone, with D flat, is the MoboFleet result
reproduced on different hardware.

Three of the four federations are already trained by run_paderborn_fleet.py and
are reused from its checkpoints, so only (0,1,3) is new. Run the fleet script
first.

Usage:
    python -I src/run_paderborn_holdout.py [n_windows_per_class]
"""

import json
import pathlib
import sys
import time
import warnings

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

warnings.filterwarnings("ignore")

from scipy import stats  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.models.fedavg import fedavg_train, predict_proba  # noqa: E402
from src.models.lstm_classifier import LSTMClassifier  # noqa: E402
from src.run_paderborn_fleet import (CLIENT_CODES, N_BLOCKS,  # noqa: E402
                                     ROUNDS, LOCAL_EPOCHS, SEED,
                                     WIN_NSAMPLES, windowed_attrib)

OUT = ROOT / "results" / "paderborn"
CKPT = OUT / "fleet_ckpt"


def score(model, X, y, pick, baseline, W, F, n_ex):
    """Return accuracy-free attribution scores for one population."""
    a_out = windowed_attrib(model, X, pick[1], 1, baseline, W, F,
                            N_BLOCKS, WIN_NSAMPLES)
    a_inn = windowed_attrib(model, X, pick[2], 2, baseline, W, F,
                            N_BLOCKS, WIN_NSAMPLES)
    a_h1 = windowed_attrib(model, X, pick[0][:n_ex], 0, baseline, W, F,
                           N_BLOCKS, WIN_NSAMPLES)
    a_h2 = windowed_attrib(model, X, pick[0][n_ex:], 0, baseline, W, F,
                           N_BLOCKS, WIN_NSAMPLES)
    rf = float(spearmanr(a_out, a_inn).correlation)
    rn = float(spearmanr(a_h1, a_h2).correlation)
    return {"rho_fault": rf, "rho_null": rn, "D": rn - rf}


def main():
    n_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    CKPT.mkdir(parents=True, exist_ok=True)

    meta = json.loads((OUT / "metadata.json").read_text())
    code_names = [str(x) for x in np.load(OUT / "code_names.npy",
                                          allow_pickle=True)]
    cidx = {c: i for i, c in enumerate(code_names)}

    Xtr = np.load(OUT / "X_train.npy")
    ytr = np.load(OUT / "y_train.npy")
    Xte = np.load(OUT / "X_test.npy")
    yte = np.load(OUT / "y_test.npy")
    ctr = np.load(OUT / "code_train.npy")
    cte = np.load(OUT / "code_test.npy")

    NC = len(meta["classes"])
    W, F = Xte.shape[1], Xte.shape[2]
    baseline = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)

    print("Paderborn participation test: %d explained windows per class\n"
          % n_ex)

    client_train = {}
    for k, codes in CLIENT_CODES.items():
        m = np.isin(ctr, [cidx[c] for c in codes])
        client_train[k] = (Xtr[m], ytr[m])

    results = []
    for held in sorted(CLIENT_CODES):
        sub = tuple(k for k in sorted(CLIENT_CODES) if k != held)
        tag = "".join(str(s) for s in sub)
        t0 = time.time()

        wpath = CKPT / ("fed_%s.pth" % tag)
        if wpath.exists():
            model = LSTMClassifier(F, 128, 2, NC, 0.3)
            model.load_state_dict(torch.load(wpath))
            print("[hold %d] reused checkpoint fed_%s.pth" % (held, tag),
                  flush=True)
        else:
            print("[hold %d] training on clients %s" % (held, sub), flush=True)
            model, _, _ = fedavg_train(
                [client_train[k][0] for k in sub],
                [client_train[k][1] for k in sub],
                input_size=F, num_classes=NC, rounds=ROUNDS,
                local_epochs=LOCAL_EPOCHS, seed=SEED, verbose=False)
            torch.save(model.state_dict(), wpath)
        model.eval()

        rec = {"held_out": held,
               "held_codes": CLIENT_CODES[held],
               "trained_on": list(sub)}
        rng = np.random.default_rng(SEED)
        ok = True
        for name, codes in [("seen", [c for k in sub
                                      for c in CLIENT_CODES[k]]),
                            ("unseen", CLIENT_CODES[held])]:
            m = np.isin(cte, [cidx[c] for c in codes])
            Xs, ys = Xte[m], yte[m]
            pred = predict_proba(model, Xs).argmax(1)
            rec["acc_" + name] = float((pred == ys).mean())

            need = {0: 2 * n_ex, 1: n_ex, 2: n_ex}
            pick = {}
            for c, n in need.items():
                avail = np.where(ys == c)[0]
                if len(avail) < n:
                    print("   not enough class-%d windows in %s (%d < %d)"
                          % (c, name, len(avail), n))
                    ok = False
                    break
                pick[c] = rng.choice(avail, n, replace=False)
            if not ok:
                break
            s = score(model, Xs, ys, pick, baseline, W, F, n_ex)
            for key, v in s.items():
                rec[key + "_" + name] = v
            rec["n_" + name] = int(m.sum())
        if not ok:
            continue

        rec["seconds"] = time.time() - t0
        results.append(rec)
        print("[hold %d] acc %.3f -> %.3f   D %+.3f -> %+.3f   (%.0fs)"
              % (held, rec["acc_seen"], rec["acc_unseen"],
                 rec["D_seen"], rec["D_unseen"], rec["seconds"]), flush=True)
        json.dump({"n_ex": n_ex, "rounds": ROUNDS, "seed": SEED,
                   "client_codes": CLIENT_CODES, "results": results},
                  open(OUT / "holdout_transfer.json", "w"), indent=2)

    if len(results) < 2:
        print("\ntoo few completed federations for a paired test")
        return

    print("\n" + "=" * 72)
    print("%-16s %10s %10s %10s" % ("measure", "seen", "unseen", "paired p"))
    for key in ["acc", "D", "rho_fault", "rho_null"]:
        a = np.array([r[key + "_seen"] for r in results], dtype=float)
        b = np.array([r[key + "_unseen"] for r in results], dtype=float)
        p = float(stats.ttest_rel(a, b).pvalue)
        print("%-16s %10.3f %10.3f %10.4f" % (key, a.mean(), b.mean(), p))
    print("\nD = rho_null - rho_fault, higher is better discrimination.")
    print("saved %s" % (OUT / "holdout_transfer.json"))


if __name__ == "__main__":
    main()
