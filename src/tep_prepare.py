"""Tennessee Eastman Process (Braatz data) to windows for the root-cause test.

Data: d00..d21 (.dat training, _te.dat test) from the Braatz TEP distribution,
mirror github.com/camaramm/tennessee-eastman-profBraatz, in data/tep/raw.
52 variables per sample (XMEAS 1-41, XMV 1-11), one sample every 3 min.
Training fault files hold 480 samples after the fault starts; test files hold
960 samples with the fault starting after sample 160. d00.dat is stored
transposed.

We keep normal and the five faults whose root-cause variables are physically
clear (see ROOT in run_tep_root.py): IDV 4, 5, 6, 7, 14. Windows of 20 samples
(1 h); stride 1 in the training files (separate simulation runs from the
test files, so overlap does not leak), stride 5 in the test files. Test windows of a fault file start at sample 160 or later, so
the fault is present in every step. Standardised with the normal training
mean and sd.

Writes results/tep/{X,y}_{train,test}.npy, feature_cols.npy, meta.json
"""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "tep" / "raw", ROOT / "results" / "tep"
FAULTS = [4, 5, 6, 7, 14]
W, STRIDE, ONSET = 20, 5, 160
COLS = ["XMEAS%d" % i for i in range(1, 42)] + ["XMV%d" % i for i in range(1, 12)]


def load(i, test):
    a = np.loadtxt(RAW / ("d%02d%s.dat" % (i, "_te" if test else "")))
    return a.T if a.shape[0] == 52 else a


def windows(a, start=0, stride=STRIDE):
    return np.stack([a[s:s + W] for s in range(start, len(a) - W + 1, stride)])


OUT.mkdir(parents=True, exist_ok=True)
norm_tr = load(0, False)
mu, sd = norm_tr.mean(0), norm_tr.std(0) + 1e-8
Xtr, ytr, Xte, yte = [windows(norm_tr, 0, 1)], [], [windows(load(0, True))], []
ytr.append(np.zeros(len(Xtr[0]), int)); yte.append(np.zeros(len(Xte[0]), int))
for c, f in enumerate(FAULTS, 1):
    a = windows(load(f, False), 0, 1); Xtr.append(a); ytr.append(np.full(len(a), c))
    b = windows(load(f, True), ONSET); Xte.append(b); yte.append(np.full(len(b), c))
Xtr = ((np.concatenate(Xtr) - mu) / sd).astype(np.float32); ytr = np.concatenate(ytr)
Xte = ((np.concatenate(Xte) - mu) / sd).astype(np.float32); yte = np.concatenate(yte)
for n, v in (("X_train", Xtr), ("y_train", ytr), ("X_test", Xte), ("y_test", yte)):
    np.save(OUT / (n + ".npy"), v)
np.save(OUT / "feature_cols.npy", np.array(COLS))
json.dump({"classes": ["normal"] + ["IDV%d" % f for f in FAULTS], "window": W, "stride": STRIDE},
          open(OUT / "meta.json", "w"), indent=2)
print("train", Xtr.shape, np.bincount(ytr), "test", Xte.shape, np.bincount(yte))
