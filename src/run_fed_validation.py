"""Federated validation of explanations: each client checks locally.

The federated SHAP literature federates the COMPUTATION of explanations. The
background set is the obstacle there, because SHAP needs a reference and no
single client holds a representative one, so the proposals build one without
pooling (federated clustering, a federated GAN, a differentially private
amortised explainer).

Nobody federates the VALIDATION of explanations, and validation is the part
that decides whether the explanation can be trusted at all.

The contrast protocol happens to be local by construction. Every client
recorded both sides of every lateral fault, so each robot can run the whole
test on its own windows against the shared global model, and then send a
scalar. Nothing else leaves the machine:

    computed locally   attributions, per-window indices, the t-test
    transmitted        one dLI per fault, or one pass/fail bit
    never transmitted  raw windows, per-window attributions, the model inputs

Two questions this answers. Whether a single client has enough data to reach
the conclusion that the pooled test reaches, which decides if the idea is
usable at all. And whether the clients agree, which decides whether the
aggregate is meaningful or whether one robot could outvote the others.

Runs on the FedAvg model, since that is the setting the question belongs to.

Usage:
    python -I src/run_fed_validation.py [n_windows_per_group_per_client]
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
import timeshap.explainer as tsx  # noqa: E402
from scipy import stats  # noqa: E402

from src.models.lstm_classifier import LSTMClassifier  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"

WIN_NSAMPLES = 512
N_BLOCKS = 6
TS_TOL, TS_NSAMPLES, TS_RS = 0.025, 100, 42

PAIRS = [("wheel_vels_velocity_left", "wheel_vels_velocity_right"),
         ("wheel_status_current_ma_left", "wheel_status_current_ma_right"),
         ("wheel_status_pwm_left", "wheel_status_pwm_right")]

SIDES = {
    2: {"left_load_2.5kg": "L", "right_load_2.5kg": "R"},
    3: {"Left Wheel Cable": "L", "Right Wheel Cable": "R"},
    4: {"left_wheel": "L", "right_wheel": "R"},
}


def lateralization(feat, fc):
    l = sum(feat[fc.index(a)] for a, _ in PAIRS)
    r = sum(feat[fc.index(b)] for _, b in PAIRS)
    tot = l + r
    return float((r - l) / tot) if tot > 0 else np.nan


def main():
    from sklearn.model_selection import train_test_split

    n_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 15

    meta = json.loads((DATA / "metadata.json").read_text())
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    names = [meta["class_names"][str(i)] for i in range(meta["num_classes"])]
    y_all = np.load(DATA / "targets.npy")
    sessions = json.loads((DATA / "window_session_names.json").read_text())
    client_ids = np.load(OUT / "client_ids.npy")

    _, idx_test = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                   random_state=42, stratify=y_all)
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    Xtr = np.load(OUT / "X_train.npy")
    NC = meta["num_classes"]
    W, F = Xte.shape[1], Xte.shape[2]

    side_of = np.array([SIDES.get(int(y_all[j]), {}).get(
        sessions[j].split("/")[2], "") for j in idx_test])
    client_of = client_ids[idx_test]
    n_clients = int(client_ids.max()) + 1

    wpath = OUT / "lstm_weights_fedavg_r50.pth"
    if not wpath.exists():
        wpath = OUT / "lstm_weights.pth"
        print("FedAvg weights missing, falling back to the central model\n")
    model = LSTMClassifier(F, 128, 2, NC, 0.3)
    model.load_state_dict(torch.load(wpath))
    model.eval()
    print("model: %s\n" % wpath.name)

    def predict(X):
        with torch.no_grad():
            return torch.softmax(
                model(torch.tensor(np.asarray(X, dtype=np.float32))),
                dim=1).numpy()

    mean_window = np.tile(Xtr.mean(axis=(0, 1)), (W, 1)).astype(np.float32)
    ts_baseline = Xtr.mean(axis=0, keepdims=True).astype(np.float32)
    bl = W // N_BLOCKS
    n_units = N_BLOCKS * F

    def windowed_li(pick, cls):
        out = []
        for n, i in enumerate(pick):
            np.random.seed(1000 + n)
            x = Xte[i]

            def f(m, _x=x):
                m = np.asarray(m)
                keep = np.repeat((m > 0.5).reshape(len(m), N_BLOCKS, F), bl,
                                 axis=1)
                return predict(np.where(keep, np.broadcast_to(_x, keep.shape),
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
            v = np.abs(s[cls]).reshape(N_BLOCKS, F).sum(axis=0)
            out.append(lateralization(v, fc))
        return [v for v in out if np.isfinite(v)]

    def timeshap_li(pick, cls):
        def fm(a):
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 2:
                a = a[None]
            return predict(a)[:, cls].reshape(-1, 1)
        out = []
        for i in pick:
            try:
                _, pr = tsx.local_pruning(fm, Xte[i:i + 1], {"tol": TS_TOL},
                                          ts_baseline, 0, "entity")
                fe = tsx.local_feat(fm, Xte[i:i + 1],
                                    {"rs": TS_RS, "nsamples": TS_NSAMPLES},
                                    0, "entity", ts_baseline, int(pr))
                sc = [x for x in fe.columns if "shap" in x.lower()][0]
                ncol = [x for x in fe.columns if "feat" in x.lower()][0]
                v = np.zeros(F)
                for _, r in fe.iterrows():
                    lab = str(r[ncol])
                    if "pruned" in lab.lower():
                        continue
                    if lab in fc:
                        j = fc.index(lab)
                    else:
                        dg = "".join(c for c in lab if c.isdigit())
                        j = int(dg) if dg else -1
                    if 0 <= j < F:
                        v[j] += abs(float(r[sc]))
                if v.sum() > 0:
                    out.append(lateralization(v, fc))
            except Exception:
                continue
        return [v for v in out if np.isfinite(v)]

    METHODS = [("windowed", windowed_li), ("timeshap", timeshap_li)]

    rng = np.random.default_rng(13)
    results = {"n_ex": n_ex, "model": wpath.name, "per_client": {},
               "pooled": {}}

    print("PER-CLIENT validation: each robot runs the test on its own windows")
    print("=" * 76)
    for mname, fn in METHODS:
        print("\n%s" % mname)
        print("%-20s %s" % ("fault", "  ".join("rob_%02d" % k
                                               for k in range(n_clients))))
        for lab in sorted(SIDES):
            cells, store = [], {}
            for k in range(n_clients):
                a, b = [], []
                for sd, bucket in (("L", "a"), ("R", "b")):
                    sel = np.where((yte == lab) & (side_of == sd)
                                   & (client_of == k))[0]
                    pick = rng.choice(sel, min(n_ex, len(sel)), replace=False)
                    vals = fn(pick, lab)
                    (a if bucket == "a" else b).extend(vals)
                if len(a) > 1 and len(b) > 1:
                    d = float(np.mean(b) - np.mean(a))
                    t, p = stats.ttest_ind(b, a, equal_var=False)
                    store[k] = {"dLI": d, "p": float(p),
                                "n_left": len(a), "n_right": len(b)}
                    cells.append("%+6.2f%s" % (d, "*" if p < 0.05 else " "))
                else:
                    store[k] = None
                    cells.append("   n/a")
            results["per_client"].setdefault(mname, {})[names[lab]] = store
            print("%-20s %s" % (names[lab], "  ".join(cells)))
    print("\n   * = p < 0.05 on that client's own data alone")

    print("\n" + "=" * 76)
    print("AGREEMENT: do the clients reach the same verdict?")
    print("=" * 76)
    for mname, _ in METHODS:
        for fault, store in results["per_client"][mname].items():
            ds = [v["dLI"] for v in store.values() if v]
            sig = [v for v in store.values() if v and v["p"] < 0.05]
            same = all(d > 0 for d in ds) or all(d < 0 for d in ds)
            print("%-11s %-20s mean %+0.3f  sd %0.3f  %d/%d significant  "
                  "same sign: %s"
                  % (mname, fault, np.mean(ds), np.std(ds), len(sig),
                     len(ds), "yes" if same else "NO"))

    print("\n" + "=" * 76)
    print("DISCLOSURE")
    print("=" * 76)
    nf = len(SIDES)
    print("   transmitted per client : %d scalars (one dLI per lateral fault)"
          % nf)
    print("   or, as a verdict only  : %d bits" % nf)
    print("   raw windows shared     : none")
    print("   attributions shared    : none")
    print("   for comparison, the model exchanged during training was "
          "212,613 parameters per round over 50 rounds")

    path = OUT / "fed_validation.json"
    json.dump(results, open(path, "w"), indent=2, default=float)
    print("\nsaved %s" % path)


if __name__ == "__main__":
    main()
