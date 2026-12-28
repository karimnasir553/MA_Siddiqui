"""Does the fleet-size effect reproduce on a second dataset?

E8 on MoboFleet found that the side signal in a SHAP attribution grows with the
number of robots in the federation while accuracy slightly falls. That was one
fleet of four robots, one chassis, one set of faults. The obvious objection is
that the effect belongs to those machines.

Paderborn is the independent test. Different machine (a bearing test rig, not a
mobile robot), different sensors (vibration and phase current, not wheel
encoders), different physics, collected by different people in a different
decade. If the fleet effect is real it should appear here too.

The answer key. A bearing has no left and right, so the lateralization index
has nothing to work with. What it does have is two damage LOCATIONS that share
one declared domain: outer ring and inner ring both show up in vibration and
motor current, and six channels cannot say which. So the question is not "did
the attribution point at the right channel" but "did it tell the two locations
apart at all", which is the discrimination measure already used in Section 5.6.

    rho_fault = Spearman correlation between the outer-ring attribution
                vector and the inner-ring attribution vector, over all
                6 blocks x 6 channels = 36 units. LOW means the method gives
                the two faults different explanations.

That number alone is not interpretable, because a noisy explainer also scores
low. So it is paired with a null drawn from the same pipeline:

    rho_null  = Spearman correlation between two random halves of the HEALTHY
                class, explained separately. Two halves of one class have no
                real difference to find, so this is the noise floor.

    D = rho_null - rho_fault

D is a difference of differences, exactly as Delta-LI is on the robots. It is
positive only when the two fault locations differ by more than two samples of
one class do. The healthy split is the control here and plays the part the
thumbtack fault plays on MoboFleet.

Clients. The 12 bearing codes are 4 healthy, 4 outer and 4 inner, so a
federation in which every client holds all three classes has four clients, the
same number as the robot fleet. This is worth stating plainly: Paderborn tests
whether the effect generalises across hardware, and it does NOT relieve the
n = 4 limitation.

    client 0   K001  KA04  KI04
    client 1   K002  KA15  KI14
    client 2   K003  KA16  KI16
    client 3   K004  KA22  KI17

Power is held fixed: the same number of explained windows per class at every
fleet size, drawn from the test windows of the codes in that subset.

Usage:
    python -I src/run_paderborn_fleet.py [n_windows_per_class]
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

import shap  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.models.fedavg import fedavg_train, predict_proba  # noqa: E402
from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

OUT = ROOT / "results" / "paderborn"
CKPT = OUT / "fleet_ckpt"

WIN_NSAMPLES = 512
N_BLOCKS = 6
ROUNDS, LOCAL_EPOCHS, SEED = 50, 2, 42

# client k holds one bearing code of each class
CLIENT_CODES = {
    0: ["K001", "KA04", "KI04"],
    1: ["K002", "KA15", "KI14"],
    2: ["K003", "KA16", "KI16"],
    3: ["K004", "KA22", "KI17"],
}

SUBSETS = [(0,), (1,), (2,), (3,),
           (0, 1), (2, 3), (0, 2),
           (0, 1, 2), (1, 2, 3), (0, 2, 3),
           (0, 1, 2, 3)]


def windowed_attrib(model, X, idx, cls, baseline, W, F, n_blocks, nsamples):
    """Mean |phi| over the given windows, as an (n_blocks * F) vector."""
    bl = W // n_blocks
    n_units = n_blocks * F
    NC = model.fc.out_features if hasattr(model, "fc") else None

    def predict(a):
        with torch.no_grad():
            return torch.softmax(
                model(torch.tensor(np.asarray(a, dtype=np.float32))),
                dim=1).numpy()

    acc = np.zeros(n_units)
    for i in idx:
        x = X[i]

        def f(m, _x=x):
            m = np.asarray(m)
            keep = np.repeat((m > 0.5).reshape(len(m), n_blocks, F),
                             bl, axis=1)
            return predict(np.where(keep, np.broadcast_to(_x, keep.shape),
                                    baseline))

        ex = shap.KernelExplainer(f, np.zeros((1, n_units)), link="identity")
        s = np.array(ex.shap_values(np.ones(n_units), nsamples=nsamples,
                                    l1_reg=0, silent=True))
        if s.ndim == 3:
            s = s[:, 0, :] if s.shape[1] == 1 else s.reshape(s.shape[0], -1)
        elif s.ndim == 2 and s.shape[0] == n_units:
            s = s.T
        acc += np.abs(s[cls])
    return acc / len(idx)


def main():
    n_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    CKPT.mkdir(parents=True, exist_ok=True)

    meta = json.loads((OUT / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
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

    print("Paderborn federated fleet-size test")
    print("train %s  test %s  %d classes  %d channels" % (Xtr.shape, Xte.shape,
                                                          NC, F))
    print("units per explanation: %d blocks x %d channels = %d"
          % (N_BLOCKS, F, N_BLOCKS * F))
    print("explained windows per class: %d\n" % n_ex)

    client_train = {}
    for k, codes in CLIENT_CODES.items():
        m = np.isin(ctr, [cidx[c] for c in codes])
        client_train[k] = (Xtr[m], ytr[m])
        print("client %d  %-18s %6d train windows  classes %s"
              % (k, ",".join(codes), m.sum(),
                 dict(zip(*np.unique(ytr[m], return_counts=True)))))
    print()

    results = []
    for sub in SUBSETS:
        tag = "".join(str(s) for s in sub)
        t0 = time.time()

        # ---- train (or reuse) ----
        wpath = CKPT / ("fed_%s.pth" % tag)
        if wpath.exists():
            model = LSTMClassifier(F, 128, 2, NC, 0.3)
            model.load_state_dict(torch.load(wpath))
            model.eval()
            print("[%s] loaded cached weights" % tag, flush=True)
        else:
            cx = [client_train[k][0] for k in sub]
            cy = [client_train[k][1] for k in sub]
            print("[%s] training %d client(s), %d windows"
                  % (tag, len(sub), sum(len(a) for a in cx)), flush=True)
            model, _, _ = fedavg_train(
                cx, cy, input_size=F, num_classes=NC,
                rounds=ROUNDS, local_epochs=LOCAL_EPOCHS, seed=SEED,
                verbose=False)
            torch.save(model.state_dict(), wpath)
        model.eval()

        # ---- test population: the codes held by this subset ----
        codes = [cidx[c] for k in sub for c in CLIENT_CODES[k]]
        tm = np.isin(cte, codes)
        Xs, ys, = Xte[tm], yte[tm]

        pred = predict_proba(model, Xs).argmax(1)
        acc = float((pred == ys).mean())

        rng = np.random.default_rng(SEED)
        need = {0: 2 * n_ex, 1: n_ex, 2: n_ex}
        pick = {}
        ok = True
        for c, n in need.items():
            avail = np.where(ys == c)[0]
            if len(avail) < n:
                print("[%s] not enough class-%d windows (%d < %d), skipping"
                      % (tag, c, len(avail), n))
                ok = False
                break
            pick[c] = rng.choice(avail, n, replace=False)
        if not ok:
            continue

        # ---- attributions ----
        a_out = windowed_attrib(model, Xs, pick[1], 1, baseline, W, F,
                                N_BLOCKS, WIN_NSAMPLES)
        a_inn = windowed_attrib(model, Xs, pick[2], 2, baseline, W, F,
                                N_BLOCKS, WIN_NSAMPLES)
        half = pick[0][:n_ex], pick[0][n_ex:]
        a_h1 = windowed_attrib(model, Xs, half[0], 0, baseline, W, F,
                               N_BLOCKS, WIN_NSAMPLES)
        a_h2 = windowed_attrib(model, Xs, half[1], 0, baseline, W, F,
                               N_BLOCKS, WIN_NSAMPLES)

        rho_fault = float(spearmanr(a_out, a_inn).correlation)
        rho_null = float(spearmanr(a_h1, a_h2).correlation)

        # channel-collapsed versions, for continuity with Section 5.6
        col = lambda v: v.reshape(N_BLOCKS, F).sum(axis=0)
        rho_fault_ch = float(spearmanr(col(a_out), col(a_inn)).correlation)
        rho_null_ch = float(spearmanr(col(a_h1), col(a_h2)).correlation)

        rec = {
            "subset": list(sub), "size": len(sub), "tag": tag,
            "n_train": int(sum(len(client_train[k][0]) for k in sub)),
            "n_test": int(tm.sum()), "accuracy": acc,
            "rho_fault": rho_fault, "rho_null": rho_null,
            "D": rho_null - rho_fault,
            "rho_fault_ch": rho_fault_ch, "rho_null_ch": rho_null_ch,
            "D_ch": rho_null_ch - rho_fault_ch,
            "leader_outer": fc[int(np.argmax(col(a_out)))],
            "leader_inner": fc[int(np.argmax(col(a_inn)))],
            "seconds": time.time() - t0,
        }
        results.append(rec)
        print("[%s] size %d  acc %.3f  rho_fault %+.3f  rho_null %+.3f  "
              "D %+.3f   (%.0fs)"
              % (tag, len(sub), acc, rho_fault, rho_null, rec["D"],
                 rec["seconds"]), flush=True)

        json.dump({"n_ex": n_ex, "rounds": ROUNDS, "seed": SEED,
                   "client_codes": CLIENT_CODES, "results": results},
                  open(OUT / "fleet_size.json", "w"), indent=2)

    # ---- summary by fleet size ----
    print("\n" + "=" * 72)
    print("%-6s %8s %10s %10s %10s" % ("size", "acc", "rho_fault", "rho_null",
                                       "D"))
    for sz in sorted({r["size"] for r in results}):
        rs = [r for r in results if r["size"] == sz]
        g = lambda k: np.array([r[k] for r in rs], dtype=float)
        print("%-6d %8.3f %10.3f %10.3f %10.3f"
              % (sz, g("accuracy").mean(), g("rho_fault").mean(),
                 g("rho_null").mean(), g("D").mean()))
    print("\nD = rho_null - rho_fault. Higher means the two damage locations "
          "get\nmore different explanations than two halves of one class do.")
    print("saved %s" % (OUT / "fleet_size.json"))


if __name__ == "__main__":
    main()
