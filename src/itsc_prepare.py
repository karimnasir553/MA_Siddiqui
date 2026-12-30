"""Prepare the ITSC induction-motor data as a third side test: which phase.

ITSC-UDG (github.com/ibarram/ITSC, MIT licence): three stator phase currents
(A, B, C) of a 0.75 hp squirrel-cage induction motor at 1 kHz, 5 s per
recording, healthy or with an inter-turn short circuit of 10, 20, 30 or 40 %
in one phase, five repetitions each (65 recordings). File names encode the
faulted phase: SC_A<a>_B<b>_C<c>_<rep>.csv, healthy SC_HLT_<rep>.csv.

The classifier is trained on the severity only (healthy, 10, 20, 30, 40 %);
the faulted phase is kept aside, the way MoboFleet's wheel side is. In the raw
data the faulted phase does not stand out by RMS (its share of the three RMS
values is 0.31 to 0.37, chance 0.33).

Windows: 1000 samples (1 s), stride 250, cut into 20 frames of 50 samples
(3 mains cycles at 60 Hz, FFT resolution 20 Hz). Per frame and phase: log RMS
and the log FFT magnitude at 60, 120 and 180 Hz (bins 3, 6, 9), so a window is
20 steps x 12 channels, 4 per phase. Channels standardised with training
statistics. (A first attempt on raw 200-sample current waves reached 27 %
test accuracy against 20 % chance and was set aside; results/itsc/raw_attempt.) Split by repetition:
repetitions 1-4 train, repetition 5 test, so test windows come from recordings
the model never saw.

Usage: python -I src/itsc_prepare.py
Writes results/itsc/{X,y,phase,rep,file}_{train,test}.npy, feature_cols.npy,
meta.json
"""
import io, json, pathlib, re, zipfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "itsc" / "RAW_Signals.zip"
OUT = ROOT / "results" / "itsc"
OUT.mkdir(parents=True, exist_ok=True)
WIN, STRIDE, TEST_REP, FRAME = 1000, 250, 5, 50
hann = np.hanning(FRAME)
CLASSES = ["healthy", "itsc_10", "itsc_20", "itsc_30", "itsc_40"]

z = zipfile.ZipFile(ZIP)
recs = []
for n in sorted(z.namelist()):
    if n.startswith("__MACOSX"):
        continue
    m = re.match(r"RAW_Signals/SC_A(\d)_B(\d)_C(\d)_(\d+)\.csv$", n)
    h = re.match(r"RAW_Signals/SC_HLT_(\d+)\.csv$", n)
    if m:
        lv = list(map(int, m.groups()[:3])); rep = int(m.group(4))
        assert sum(v > 0 for v in lv) == 1, n
        ph = "ABC"[[i for i, v in enumerate(lv) if v][0]]; sev = max(lv)
    elif h:
        ph, sev, rep = "", 0, int(h.group(1))
    else:
        continue
    x = np.loadtxt(io.StringIO(z.read(n).decode()), delimiter=",")
    recs.append((n.split("/")[-1], x, sev, ph, rep))
print("recordings", len(recs))

def features(w):
    """w: (WIN, 3) -> (WIN // FRAME, 12): per phase log RMS, log |FFT| at 60/120/180 Hz."""
    fr = w.reshape(-1, FRAME, 3)
    rms = np.sqrt((fr ** 2).mean(1))
    mag = np.abs(np.fft.rfft(fr * hann[None, :, None], axis=1))[:, [3, 6, 9], :]
    f = np.concatenate([rms[:, None, :], mag], 1)                 # (frames, 4, 3)
    return np.log(f.transpose(0, 2, 1).reshape(len(fr), 12) + 1e-9)


parts = {"train": [], "test": []}
for name, x, sev, ph, rep in recs:
    part = "test" if rep == TEST_REP else "train"
    for s in range(0, len(x) - WIN + 1, STRIDE):
        parts[part].append((features(x[s:s + WIN]), sev, ph, rep, name))

mu = sd = None
for part in ("train", "test"):
    rows = parts[part]
    X = np.stack([r[0] for r in rows]).astype(np.float32)
    if mu is None:
        mu, sd = X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-8
    X = ((X - mu) / sd).astype(np.float32)
    np.save(OUT / ("X_%s.npy" % part), X)
    for k, i in (("y", 1), ("phase", 2), ("rep", 3), ("file", 4)):
        np.save(OUT / ("%s_%s.npy" % (k, part)), np.array([r[i] for r in rows]))
    y = np.array([r[1] for r in rows]); ph = np.array([r[2] for r in rows])
    print(part, X.shape, {CLASSES[k]: int((y == k).sum()) for k in range(5)},
          {p: int((ph == p).sum()) for p in "ABC"})
np.save(OUT / "feature_cols.npy", np.array(["%s_%s" % (p, k) for p in "ABC"
                                            for k in ("rms", "h60", "h120", "h180")]))
json.dump({"classes": CLASSES, "window": WIN, "stride": STRIDE, "frame": FRAME, "fs": 1000,
           "split": "repetitions 1-4 train, repetition 5 test",
           "source": "https://github.com/ibarram/ITSC RAW_Signals.zip (md5 54914b0d0612d8ca7b4f6ab5169f5c0e)"},
          open(OUT / "meta.json", "w"), indent=1)
print("saved", OUT)
