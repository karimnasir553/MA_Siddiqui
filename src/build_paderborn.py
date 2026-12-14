"""Build a supervised 3-class windowed dataset from the Paderborn KAt bearings.

Purpose. The ablation of Section 5.6 attributes the flat-KernelSHAP degeneracy
to the sample-to-unit ratio n_s / M, with M = T * F. That claim makes a
prediction which MoboFleet alone cannot test, because F is fixed at 26 there.
Paderborn has six usable channels. Holding T = 60, the same window length as
MoboFleet, gives

    MoboFleet   M = 60 * 26 = 1560    ratio at n_s = 60 : 0.04   degenerate
    Paderborn   M = 60 *  6 =  360    ratio at n_s = 60 : 0.17   ?

If the diagnosis is right, flat KernelSHAP should be markedly less degenerate
here. T is therefore held at 60 deliberately: the channel count is the only
thing that moves.

Data. 12 bearing codes, downloaded as .rar from the KAt BearingDataCenter
(Lessmeier et al., PHM Europe 2016). Only real accelerated-lifetime damage is
used, never the artificially machined bearings, so the three classes are
physically comparable.

    healthy      K001 K002 K003 K004
    outer ring   KA04 KA15 KA16 KA22
    inner ring   KI04 KI14 KI16 KI17

Channels. Each .mat holds 7 signals at 3 rates. Six are usable:

    vibration_1, phase_current_1, phase_current_2   ~64 kHz  (256823 samples)
    force, speed, torque                            ~4 kHz   (16008 samples)

(temp_2_bearing_module has 5 samples per file and is dropped.) The two rates
are decimated onto one common axis of 1500 steps per file, so a window of 60
spans 0.15 s at an effective 400 Hz, covering two to four shaft revolutions at
the 900 and 1500 rpm operating points.

Decimation differs by signal type, and deliberately. Vibration and phase
current are AC signals oscillating about zero; mean-decimating them destroys
the quantity of interest, so they are reduced by RMS per block, which is the
standard current-envelope convention in motor-current-signature analysis. The
mechanical channels are DC-like operating-point values and are reduced by mean.
Yongxu's adapter keeps mean decimation for vibration_1 for continuity with
earlier work; this script departs from that, and says so.

Splitting is grouped by FILE, not by window. Windows cut from one 4-second
recording overlap and are not independent, so a stratified window split would
leak. This also fixes, for this dataset, the limitation recorded for MoboFleet
in Section 6.3.

Usage:
    python -I src/build_paderborn.py <path to data/paderborn_bearing_data>
"""

import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

import scipy.io as sio  # noqa: E402

OUT = ROOT / "results" / "paderborn"

CLASSES = {
    0: ("healthy", ["K001", "K002", "K003", "K004"]),
    1: ("outer_ring", ["KA04", "KA15", "KA16", "KA22"]),
    2: ("inner_ring", ["KI04", "KI14", "KI16", "KI17"]),
}

HI_CHANNELS = ["vibration_1", "phase_current_1", "phase_current_2"]
LO_CHANNELS = ["force", "speed", "torque"]
CHANNELS = HI_CHANNELS + LO_CHANNELS

RAW_HI = 240000          # safely below the observed minimum of 249940
RAW_LO = 15000           # same ratio, 16:1
TARGET_LEN = 1500        # common decimated length per file
DEC_HI = RAW_HI // TARGET_LEN      # 160
DEC_LO = RAW_LO // TARGET_LEN      # 10

WINDOW = 60              # matched to MoboFleet on purpose
STRIDE = 32              # matched to MoboFleet on purpose

# Declared ground truth, transcribed from Yongxu's
# diagnose_paderborn_localization_federated.py. All three damage categories
# share one domain: six channels cannot distinguish damage location, only that
# vibration is the affected signal.
DOMAINS = {
    "direct": ["vibration_1"],
    "indirect": ["phase_current_1", "phase_current_2"],
    "other": ["force", "speed", "torque"],
}
# The scored domain, as for MoboFleet, is direct plus indirect.
FAULT_DOMAIN = DOMAINS["direct"] + DOMAINS["indirect"]

_COND = re.compile(r"^(N\d+_M\d+_F\d+)_")


def load_file(path):
    """Return (TARGET_LEN, 6) float32, or None if the file is unusable."""
    d = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    keys = [k for k in d if not k.startswith("__")]
    if not keys:
        return None
    by_name = {}
    for ch in d[keys[0]].Y:
        by_name[str(ch.Name)] = np.asarray(ch.Data, dtype=np.float64).ravel()

    cols = []
    for name in HI_CHANNELS:
        v = by_name.get(name)
        if v is None or v.size < RAW_HI:
            return None
        b = v[:RAW_HI].reshape(TARGET_LEN, DEC_HI)
        cols.append(np.sqrt((b ** 2).mean(axis=1)))        # RMS envelope
    for name in LO_CHANNELS:
        v = by_name.get(name)
        if v is None or v.size < RAW_LO:
            return None
        b = v[:RAW_LO].reshape(TARGET_LEN, DEC_LO)
        cols.append(b.mean(axis=1))                        # DC-like
    return np.stack(cols, axis=1).astype(np.float32)


def window(series):
    n = (len(series) - WINDOW) // STRIDE + 1
    return np.stack([series[i * STRIDE:i * STRIDE + WINDOW] for i in range(n)])


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    data_dir = pathlib.Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)

    X, y, file_id, code_of, cond_of = [], [], [], [], []
    fid = 0
    per_code = {}

    for label, (cname, codes) in CLASSES.items():
        for code in codes:
            d = data_dir / code
            if not d.is_dir():
                d = data_dir / code / code      # some archives nest
            files = sorted(d.glob("*.mat")) if d.is_dir() else []
            if not files:
                print("  MISSING %s (looked in %s)" % (code, d))
                continue
            n_ok = 0
            for f in files:
                try:
                    s = load_file(f)
                except Exception as e:
                    print("    unreadable %s: %s" % (f.name, type(e).__name__))
                    continue
                if s is None:
                    continue
                w = window(s)
                X.append(w)
                y.append(np.full(len(w), label, dtype=np.int64))
                file_id.append(np.full(len(w), fid, dtype=np.int64))
                m = _COND.match(f.name)
                cond_of.append(np.full(len(w), hash(m.group(1)) % 4 if m else 0,
                                       dtype=np.int64))
                code_of.append(np.full(len(w), len(code_of), dtype=np.int64))
                fid += 1
                n_ok += len(w)
            per_code[code] = n_ok
            print("  %-6s %-11s %5d windows from %3d files"
                  % (code, cname, n_ok, len(files)))

    if not X:
        print("no data found; is the archive extracted?")
        sys.exit(1)

    X = np.concatenate(X)
    y = np.concatenate(y)
    file_id = np.concatenate(file_id)

    # Grouped split by FILE. Windows from one recording overlap, so a window
    # split would leak across it.
    rng = np.random.default_rng(42)
    files_by_class = {}
    for f in np.unique(file_id):
        files_by_class.setdefault(int(y[file_id == f][0]), []).append(int(f))
    test_files = set()
    for lab, fl in files_by_class.items():
        fl = np.array(sorted(fl))
        pick = rng.choice(fl, max(1, int(round(0.2 * len(fl)))), replace=False)
        test_files.update(int(p) for p in pick)
    is_test = np.isin(file_id, list(test_files))

    Xtr, ytr = X[~is_test], y[~is_test]
    Xte, yte = X[is_test], y[is_test]

    # Standardise on the training partition only.
    mu = Xtr.reshape(-1, len(CHANNELS)).mean(axis=0)
    sd = Xtr.reshape(-1, len(CHANNELS)).std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = ((Xtr - mu) / sd).astype(np.float32)
    Xte = ((Xte - mu) / sd).astype(np.float32)

    np.save(OUT / "X_train.npy", Xtr)
    np.save(OUT / "y_train.npy", ytr)
    np.save(OUT / "X_test.npy", Xte)
    np.save(OUT / "y_test.npy", yte)
    np.save(OUT / "file_id_test.npy", file_id[is_test])
    np.save(OUT / "feature_cols.npy", np.array(CHANNELS, dtype=object))

    meta = {
        "source": "Paderborn KAt BearingDataCenter (Lessmeier et al. 2016)",
        "classes": {str(k): v[0] for k, v in CLASSES.items()},
        "codes": {v[0]: v[1] for v in CLASSES.values()},
        "channels": CHANNELS,
        "window": WINDOW, "stride": STRIDE,
        "decimation": {"high_rate": DEC_HI, "low_rate": DEC_LO,
                       "method_high": "rms", "method_low": "mean",
                       "effective_hz": 64000 // DEC_HI},
        "domains": DOMAINS,
        "fault_domain": FAULT_DOMAIN,
        "split": "grouped by recording file, 20 percent of files held out",
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "n_files": int(fid),
        "windows_per_code": per_code,
        "class_counts_train": {str(c): int((ytr == c).sum())
                               for c in sorted(set(y.tolist()))},
        "class_counts_test": {str(c): int((yte == c).sum())
                              for c in sorted(set(y.tolist()))},
        "M_at_T60": WINDOW * len(CHANNELS),
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))

    print()
    print("train %s   test %s   files %d" % (Xtr.shape, Xte.shape, fid))
    print("class counts train:", meta["class_counts_train"])
    print("class counts test :", meta["class_counts_test"])
    print("M = T * F = %d * %d = %d  (MoboFleet: 1560)"
          % (WINDOW, len(CHANNELS), WINDOW * len(CHANNELS)))
    print("saved to %s" % OUT)


if __name__ == "__main__":
    main()
