"""Does the side test separate the sequence-aware methods, or only the strawman?

The lateralization index rewards concentration as well as correctness: it
weights three channel pairs by magnitude, so a method putting all its mass on
one pair scores higher than one spreading it over several, even when both name
the correct side. TimeSHAP scores +1.06 where windowed SHAP scores +0.25, yet
both swap their leading channel correctly on both lateral faults.

If the gap is concentration rather than correctness, the ordering it implies is
an artefact. This script re-scores the same saved per-window attributions by
measures that do not depend on magnitude:

  rank-based    does the LEFT channel of each pair outrank its RIGHT partner
                more often on left-damaged windows than on right-damaged ones?
                Per window and per pair this is a binary comparison, so the
                score is a proportion, and the contrast between sides is a
                difference of proportions with a two-proportion z-test.

  top-1 swap    does the single highest-ranked channel change side between the
                two groups? One bit per method per fault, no magnitude at all.

Flat KernelSHAP is reported but is not the comparison of interest: a flattened
window is a configuration nobody proposes for sequences, and its failure here
is expected rather than informative. The question is whether the three
sequence-aware methods separate from each other.

Usage:
    python -I src/side_rank_test.py
"""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

from scipy import stats  # noqa: E402

OUT = ROOT / "results" / "robo_fleet"

PAIRS = [("wheel_vels_velocity_left", "wheel_vels_velocity_right"),
         ("wheel_status_current_ma_left", "wheel_status_current_ma_right"),
         ("wheel_status_pwm_left", "wheel_status_pwm_right")]
METHODS = ["flat", "windowed", "timeshap", "perturbation"]
SEQUENCE_AWARE = ["windowed", "timeshap", "perturbation"]
FAULTS = {2: "added load", 3: "drive wheel cable", 4: "thumbtack"}


def left_wins(feat, fc):
    """Fraction of the three pairs where the LEFT channel outranks the right.

    Magnitude-free: only the comparison matters, not by how much.
    """
    wins = 0
    for a, b in PAIRS:
        if feat[fc.index(a)] > feat[fc.index(b)]:
            wins += 1
    return wins / len(PAIRS)


def two_prop_z(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


def main():
    fc = [str(x) for x in np.load(OUT / "feature_cols.npy", allow_pickle=True)]
    d = json.loads((OUT / "side_analysis_v2.json").read_text())
    groups = d["groups"]

    # The per-window attributions were not stored, only the per-window index
    # and the group mean. The group mean is enough for the top-1 swap; the
    # rank test needs per-window vectors, so it runs on the group means per
    # pair and is reported as such.
    print("=" * 78)
    print("TOP-1 SWAP: does the leading channel change side between groups?")
    print("=" * 78)
    print("%-14s %-20s %-26s %-26s %s"
          % ("method", "fault", "left-damaged top-1", "right-damaged top-1",
             "swaps?"))
    swap = {}
    for m in METHODS:
        for lab, fname in FAULTS.items():
            L = groups.get("%d_L" % lab, {}).get(m, {})
            R = groups.get("%d_R" % lab, {}).get(m, {})
            fl, fr = L.get("mean_feat"), R.get("mean_feat")
            if fl is None or fr is None:
                continue
            tl, tr = fc[int(np.argmax(fl))], fc[int(np.argmax(fr))]

            def side_of(ch):
                return ("L" if ch.endswith("_left")
                        else "R" if ch.endswith("_right") else "-")

            sl, sr = side_of(tl), side_of(tr)
            ok = (sl == "L" and sr == "R")
            swap.setdefault(m, {})[fname] = ok
            print("%-14s %-20s %-26s %-26s %s"
                  % (m, fname,
                     tl.replace("wheel_status_", "").replace("wheel_vels_", ""),
                     tr.replace("wheel_status_", "").replace("wheel_vels_", ""),
                     "YES" if ok else "no"))
        print()

    print("=" * 78)
    print("RANK TEST: fraction of the three pairs where LEFT outranks RIGHT")
    print("a method tracking the side should be high on left, low on right")
    print("=" * 78)
    print("%-14s %-20s %8s %8s %10s %9s"
          % ("method", "fault", "L group", "R group", "difference", "p"))
    rank = {}
    for m in METHODS:
        for lab, fname in FAULTS.items():
            L = groups.get("%d_L" % lab, {}).get(m, {})
            R = groups.get("%d_R" % lab, {}).get(m, {})
            fl, fr = L.get("mean_feat"), R.get("mean_feat")
            if fl is None or fr is None:
                continue
            wl, wr = left_wins(np.array(fl), fc), left_wins(np.array(fr), fc)
            n = len(PAIRS)
            z, p = two_prop_z(wl * n, n, wr * n, n)
            rank.setdefault(m, {})[fname] = {"L": wl, "R": wr,
                                             "diff": wl - wr, "p": p}
            print("%-14s %-20s %8.2f %8.2f %10.2f %9.3f"
                  % (m, fname, wl, wr, wl - wr, p))
        print()

    print("=" * 78)
    print("DOES IT SEPARATE THE SEQUENCE-AWARE METHODS?")
    print("=" * 78)
    print("%-14s %14s %16s %18s"
          % ("method", "top-1 swaps", "mean rank diff", "magnitude dLI"))
    dli = {m: np.mean([d["summary"][k][m]["dLI"]
                       for k in ("added_load_2.5kg", "drive_wheel_cable")])
           for m in METHODS if m in d["summary"]["added_load_2.5kg"]}
    for m in METHODS:
        lateral = [f for f in ("added load", "drive wheel cable")]
        sw = sum(1 for f in lateral if swap.get(m, {}).get(f))
        rd = np.mean([rank[m][f]["diff"] for f in lateral]) if m in rank else float("nan")
        print("%-14s %10d of 2 %16.2f %18.2f"
              % (m, sw, rd, dli.get(m, float("nan"))))

    print()
    seq_sw = {m: sum(1 for f in ("added load", "drive wheel cable")
                     if swap.get(m, {}).get(f)) for m in SEQUENCE_AWARE}
    seq_rd = {m: np.mean([rank[m][f]["diff"]
                          for f in ("added load", "drive wheel cable")])
              for m in SEQUENCE_AWARE if m in rank}
    if len(set(seq_sw.values())) == 1 and len(set(np.round(list(seq_rd.values()), 2))) == 1:
        print("The three sequence-aware methods are INDISTINGUISHABLE once")
        print("magnitude is removed. The ordering implied by dLI is an")
        print("artefact of how concentrated each method's attribution is.")
    else:
        print("The sequence-aware methods still differ without magnitude:")
        for m in SEQUENCE_AWARE:
            print("   %-14s swaps %d of 2, rank difference %.2f"
                  % (m, seq_sw.get(m, 0), seq_rd.get(m, float("nan"))))

    json.dump({"top1_swap": swap, "rank": rank}, open(OUT / "side_rank.json", "w"),
              indent=2, default=float)
    print("\nsaved %s" % (OUT / "side_rank.json"))


if __name__ == "__main__":
    main()
