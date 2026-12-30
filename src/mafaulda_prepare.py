"""Prepare the MAFAULDA bearing data as a fourth side test: underhang vs overhang.

MAFAULDA (UFRJ SMT lab): a rotor rig with two bearings, one between rotor and
motor (underhang) and one outside the rotor (overhang), each with a triaxial
accelerometer. Bearing faults (cage, outer race, ball) were fitted in one
position at a time, with 0, 6, 20 or 35 g of added imbalance. 5 s per
recording at 50 kHz, 8 columns: tachometer, underhang axial/radial/tangential,
overhang axial/radial/tangential, microphone.

The classifier is trained on the fault type only (normal, cage, outer race,
ball); which bearing carries it is kept aside, the way MoboFleet's wheel side
is.

Input per window: 8192 samples (0.16 s), 32 frames of 256 samples, log band
energy in 4 log-spaced bands (bins 1-2, 3-8, 9-32, 33-128, i.e. up to about
0.4, 1.6, 6.3 and 25 kHz) for each of the six accelerometer axes: 32 steps x
24 channels, 12 underhang and 12 overhang. 30 non-overlapping windows per
recording.

Split by recording: 80 % of the recordings of every (class, position, mass)
cell train, 20 % test (seed 42), so test windows come from recordings the
model never saw. Channels standardised with training statistics.

Usage: python -I src/mafaulda_prepare.py
Writes results/mafaulda/{X,y,end,mass,rec}_{train,test}.npy, feature_cols.npy, meta.json
"""
import io, json, pathlib, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "mafaulda"
OUT = ROOT / "results" / "mafaulda"
WIN, FRAME = 8192, 256
EDGES = [1, 3, 9, 33, 129]
CLASSES = ["normal", "cage_fault", "outer_race", "ball_fault"]
AXES = ["axial", "radial", "tangential"]
hann = np.hanning(FRAME)


def features(sig):
    """sig: (WIN, 6) -> (WIN // FRAME, 24) log band energies, UH axes then OH axes."""
    fr = sig.reshape(-1, FRAME, 6) * hann[None, :, None]
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2                    # (32, 129, 6)
    bands = np.stack([p[:, a:b, :].sum(1) for a, b in zip(EDGES[:-1], EDGES[1:])], 1)  # (32, 4, 6)
    return np.log(bands.transpose(0, 2, 1).reshape(len(fr), 24) + 1e-12)


def work(args):
    zpath, member = args
    with zipfile.ZipFile(zpath) as z:
        x = pd.read_csv(io.BytesIO(z.read(member)), header=None).to_numpy(np.float64)[:, 1:7]
    n = len(x) // WIN
    return member, np.stack([features(x[k * WIN:(k + 1) * WIN]) for k in range(n)]).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, info = [], []
    for zname, end in (("normal", ""), ("underhang", "UH"), ("overhang", "OH")):
        zpath = RAW / ("%s.zip" % zname)
        with zipfile.ZipFile(zpath) as z:
            for m in sorted(x for x in z.namelist() if x.endswith(".csv")):
                parts = m.split("/")
                cls = 0 if zname == "normal" else CLASSES.index(parts[1])
                mass = 0 if zname == "normal" else int(parts[2].rstrip("g"))
                jobs.append((str(zpath), m)); info.append((m, cls, end, mass))
    print("recordings", len(jobs), flush=True)
    feats = {}
    with ProcessPoolExecutor(4) as ex:
        for k, (m, f) in enumerate(ex.map(work, jobs, chunksize=4)):
            feats[m] = f
            if (k + 1) % 100 == 0:
                print("  %d / %d" % (k + 1, len(jobs)), flush=True)
    # split by recording within each (class, end, mass) cell
    rng = np.random.default_rng(42)
    cells = {}
    for r in info:
        cells.setdefault(r[1:], []).append(r)
    part_of = {}
    for key, rs in cells.items():
        order = rng.permutation(len(rs)); n_test = max(1, int(round(0.2 * len(rs))))
        for j, k in enumerate(order):
            part_of[rs[k][0]] = "test" if j < n_test else "train"
    mu = sd = None
    for part in ("train", "test"):
        rows = [r for r in info if part_of[r[0]] == part]
        X = np.concatenate([feats[r[0]] for r in rows])
        reps = [len(feats[r[0]]) for r in rows]
        if mu is None:
            mu, sd = X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-8
        X = ((X - mu) / sd).astype(np.float32)
        np.save(OUT / ("X_%s.npy" % part), X)
        for name, i in (("y", 1), ("end", 2), ("mass", 3), ("rec", 0)):
            np.save(OUT / ("%s_%s.npy" % (name, part)), np.repeat(np.array([r[i] for r in rows]), reps))
        y = np.repeat(np.array([r[1] for r in rows]), reps); e = np.repeat(np.array([r[2] for r in rows]), reps)
        print(part, X.shape, len(rows), "recordings", {CLASSES[c]: int((y == c).sum()) for c in range(4)},
              {k: int((e == k).sum()) for k in ("UH", "OH")}, flush=True)
    cols = ["UH_%s_b%d" % (a, b) for a in AXES for b in range(4)] + ["OH_%s_b%d" % (a, b) for a in AXES for b in range(4)]
    np.save(OUT / "feature_cols.npy", np.array(cols))
    json.dump({"classes": CLASSES, "window": WIN, "frame": FRAME, "band_edges_bins": EDGES, "fs": 50000,
               "split": "by recording, 20% of each (class, end, mass) cell to test, seed 42",
               "source": "https://www02.smt.ufrj.br/~offshore/mfs/ normal.zip, underhang.zip, overhang.zip"},
              open(OUT / "meta.json", "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
