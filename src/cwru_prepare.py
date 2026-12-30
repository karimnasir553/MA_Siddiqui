"""Prepare the CWRU bearing data as a second side test.

The CWRU rig has two accelerometers, one at the drive end (DE) and one at the
fan end (FE). Faults were seeded in the drive-end bearing in some recordings
and in the fan-end bearing in others. The classifier is trained on the fault
type only (normal, inner race, ball, outer race); the end that carries the
fault is kept aside, the way MoboFleet's wheel side is.

Input per window: 2048 samples (0.17 s at 12 kHz), cut into 32 frames of 64
samples. Each frame becomes a log band energy in 8 bands of 750 Hz for each
accelerometer (Hann window, FFT), so a window is 32 steps x 16 channels:
8 DE channels and 8 FE channels.

Split: within every recording, windows from the first 80 % of the signal go
to training and windows from the last 20 % to test, with no window crossing
the boundary. Train and test windows therefore never overlap. Channels are
standardised with training statistics.

Files: 12 kHz, fault sizes 0.007, 0.014, 0.021 in, motor loads 0-3 HP.
Drive-end outer race faults are all at 6 o'clock; the fan-end page has 6
o'clock for 0.007 in and a mix of 6 and 3 o'clock for the larger sizes.
File 99 also stores a copy of file 98, so only each file's own variables
(X<number>_DE_time, X<number>_FE_time) are read.

Usage: python -I src/cwru_prepare.py
Writes results/cwru/{X,y,side,load,size,file}_{train,test}.npy, feature_cols.npy,
meta.json
"""
import json, pathlib, re
import numpy as np
import scipy.io as sio

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "cwru" / "raw"
OUT = ROOT / "results" / "cwru"
OUT.mkdir(parents=True, exist_ok=True)

WIN, STRIDE, FRAME, NB = 2048, 1024, 64, 8
CLASSES = ["normal", "inner_race", "ball", "outer_race"]
SIZES = [0.007, 0.014, 0.021]
# file numbers ordered by size (3) x load (4), from the CWRU Bearing Data Center pages
DE = {1: [105, 106, 107, 108, 169, 170, 171, 172, 209, 210, 211, 212],
      2: [118, 119, 120, 121, 185, 186, 187, 188, 222, 223, 224, 225],
      3: [130, 131, 132, 133, 197, 198, 199, 200, 234, 235, 236, 237]}
FE = {1: [278, 279, 280, 281, 274, 275, 276, 277, 270, 271, 272, 273],
      2: [282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293],
      3: [294, 295, 296, 297, 313, 309, 311, 312, 315, 316, 317, 318]}
NORMAL = [97, 98, 99, 100]

recs = [(n, 0, "", -1.0, i) for i, n in enumerate(NORMAL)]
for side, tab in (("DE", DE), ("FE", FE)):
    for c, ns in tab.items():
        for k, n in enumerate(ns):
            recs.append((n, c, side, SIZES[k // 4], k % 4))


def signal(n, s):
    m = sio.loadmat(RAW / ("%d.mat" % n))
    key = [k for k in m if re.match(r"X0*%d_%s_time$" % (n, s), k)]
    assert len(key) == 1, (n, s, list(m))
    return m[key[0]].ravel().astype(np.float64)


hann = np.hanning(FRAME)
edges = np.linspace(1, FRAME // 2 + 1, NB + 1).astype(int)   # skip DC


def features(x):
    """x: (WIN,) -> (WIN // FRAME, NB) log band energies."""
    fr = x.reshape(-1, FRAME) * hann
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    return np.log(np.stack([p[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])], 1) + 1e-12)


parts = {"train": [], "test": []}
for n, c, side, size, load in recs:
    de, fe = signal(n, "DE"), signal(n, "FE")
    L = min(len(de), len(fe)); cut = int(0.8 * L)
    for part, lo, hi in (("train", 0, cut), ("test", cut, L)):
        for s in range(lo, hi - WIN + 1, STRIDE):
            f = np.concatenate([features(de[s:s + WIN]), features(fe[s:s + WIN])], 1)
            parts[part].append((f, c, side, load, size, n))

mu = sd = None
for part in ("train", "test"):
    rows = parts[part]
    X = np.stack([r[0] for r in rows]).astype(np.float32)
    if mu is None:
        mu, sd = X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-8
    X = ((X - mu) / sd).astype(np.float32)
    np.save(OUT / ("X_%s.npy" % part), X)
    np.save(OUT / ("y_%s.npy" % part), np.array([r[1] for r in rows]))
    np.save(OUT / ("side_%s.npy" % part), np.array([r[2] for r in rows]))
    np.save(OUT / ("load_%s.npy" % part), np.array([r[3] for r in rows]))
    np.save(OUT / ("size_%s.npy" % part), np.array([r[4] for r in rows]))
    np.save(OUT / ("file_%s.npy" % part), np.array([r[5] for r in rows]))
    y = np.array([r[1] for r in rows]); sd_ = np.array([r[2] for r in rows])
    print(part, X.shape, {CLASSES[k]: int((y == k).sum()) for k in range(4)},
          "DE", int((sd_ == "DE").sum()), "FE", int((sd_ == "FE").sum()))

cols = ["DE_band%d" % b for b in range(NB)] + ["FE_band%d" % b for b in range(NB)]
np.save(OUT / "feature_cols.npy", np.array(cols))
json.dump({"classes": CLASSES, "window": WIN, "stride": STRIDE, "frame": FRAME,
           "bands": NB, "band_edges_bins": edges.tolist(), "fs": 12000,
           "split": "first 80% of each recording train, last 20% test",
           "files": [{"file": n, "class": CLASSES[c], "end": side, "size_in": size,
                      "load_hp": load} for n, c, side, size, load in recs]},
          open(OUT / "meta.json", "w"), indent=1)
print("saved", OUT)
