"""Are the declared fault domains right? Measure them.

Every localization score in this thesis, and in the published work on these
datasets, is computed against domains that were declared before anyone looked
at the data: a person named the mechanical subsystem each fault loads, and the
channels of that subsystem became the answer key. That key has never been
checked against the recordings.

It can be. For each fault, compare every channel's distribution against the
fault-free class and rank the channels by how far they actually move. Cohen's
d is the natural statistic:

    d_j = (mean_fault(x_j) - mean_healthy(x_j)) / pooled_sd(x_j)

computed per channel over the windows of that class. The result is a MEASURED
domain: the channels that genuinely respond to the fault, ordered by how
strongly. No model is involved, so this is not circular in the way a
perturbation proxy is; it compares raw sensor distributions.

Three outcomes, and all three matter.

  agreement    the declared domains are validated and every score that uses
               them stands as reported
  disagreement the answer key is partly wrong, and methods have been scored
               against channels that do not move
  partial      scores can be reported against both, and any method penalised
               for naming a channel that does move can be identified

The comparison also gives a second reading. If a channel sits in the declared
domain but has a small effect size, no attribution method can reasonably be
expected to find it, and a method is being punished for a key that overreaches.

Usage:
    python -I src/measured_domains.py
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

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"
PB = ROOT / "results" / "paderborn"

DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}


def short(n):
    # Keep a one-letter source marker: imu_imu_orient_y and odom_odo_orient_y
    # are different channels and must not collapse to the same label.
    src = ""
    for p, tag in (("wheel_status_", ""), ("imu_imu_", "i:"),
                   ("odom_odo_", "o:"), ("wheel_vels_", "")):
        if n.startswith(p):
            n, src = n[len(p):], tag
            break
    return src + n.replace("_left", "_L").replace("_right", "_R")


def _d(ma, va, na, mb, vb, nb):
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    pooled[pooled == 0] = np.finfo(float).eps
    return (ma - mb) / pooled


def cohens_d(a, b):
    """Effect size on the channel MEAN, between window sets of shape (n,T,F).

    This detects a fault that shifts a channel's level, such as a mass that
    makes one motor draw more current. It is blind to a fault that changes
    only variability, which is why it must be paired with the function below.
    """
    na, nb = a.shape[0] * a.shape[1], b.shape[0] * b.shape[1]
    return _d(a.mean(axis=(0, 1)), a.var(axis=(0, 1)), na,
              b.mean(axis=(0, 1)), b.var(axis=(0, 1)), nb)


def cohens_d_spread(a, b):
    """Effect size on WITHIN-WINDOW variability, same shapes.

    A thumbtack striking the floor once per revolution leaves the mean of an
    accelerometer channel essentially unchanged while raising its spread. The
    statistic is the per-window standard deviation along time, compared across
    window sets, so a vibrational fault registers where the mean cannot see it.
    """
    sa, sb = a.std(axis=1), b.std(axis=1)          # (n, F) per window
    return _d(sa.mean(axis=0), sa.var(axis=0), sa.shape[0],
              sb.mean(axis=0), sb.var(axis=0), sb.shape[0])


def analyse(name, X, y, channels, domains, healthy_class, out_path):
    print("=" * 78)
    print(name)
    print("=" * 78)
    healthy = X[y == healthy_class]
    report = {"dataset": name, "faults": {}}
    agree_counts = []

    for c, declared in domains.items():
        fault_w = X[y == c]
        d_mean = np.abs(cohens_d(fault_w, healthy))
        d_spread = np.abs(cohens_d_spread(fault_w, healthy))
        # A channel responds if it moves in EITHER location or spread.
        d = np.maximum(d_mean, d_spread)
        order = np.argsort(d)[::-1]
        k = len(declared)
        measured = [channels[i] for i in order[:k]]
        inter = set(measured) & set(declared)

        print("\n%s   |declared| = %d" % (name_of(c, domains), k))
        print("   %-22s %7s %7s %7s   %s"
              % ("channel", "|d|", "mean", "spread", "declared?"))
        for i in order[:max(k, 10)]:
            mark = "yes <" if channels[i] in declared else "no"
            print("   %-22s %7.3f %7.3f %7.3f   %s"
                  % (short(channels[i]), d[i], d_mean[i], d_spread[i], mark))

        missed = [ch for ch in declared if ch not in measured]
        if missed:
            print("   declared but NOT in the measured top-%d:" % k)
            for ch in missed:
                j = channels.index(ch)
                rank = int(np.where(order == j)[0][0]) + 1
                print("      %-22s |d| = %.3f (mean %.3f, spread %.3f)  "
                      "rank %d of %d"
                      % (short(ch), d[j], d_mean[j], d_spread[j], rank,
                         len(channels)))

        overlap = len(inter) / k
        agree_counts.append(overlap)
        print("   overlap at |D| = %d: %d of %d  (%.0f%%)"
              % (k, len(inter), k, 100 * overlap))

        report["faults"][name_of(c, domains)] = {
            "declared": list(declared),
            "measured_topk": measured,
            "overlap": overlap,
            "effect_sizes": {channels[i]: float(d[i])
                             for i in range(len(channels))},
            "effect_sizes_mean": {channels[i]: float(d_mean[i])
                                  for i in range(len(channels))},
            "effect_sizes_spread": {channels[i]: float(d_spread[i])
                                    for i in range(len(channels))},
            "declared_effect_sizes": {ch: float(d[channels.index(ch)])
                                      for ch in declared},
        }

    print("\n" + "-" * 78)
    print("mean overlap between declared and measured domains: %.0f%%"
          % (100 * float(np.mean(agree_counts))))
    report["mean_overlap"] = float(np.mean(agree_counts))

    # Which declared channels are weak? A method cannot be expected to find a
    # channel that barely moves.
    print("\nDECLARED CHANNELS WITH A SMALL EFFECT")
    print("   a method naming these would be correct by the key and wrong by "
          "the data")
    weak = []
    for fault, r in report["faults"].items():
        for ch, dv in sorted(r["declared_effect_sizes"].items(),
                             key=lambda kv: kv[1]):
            if dv < 0.2:
                weak.append((fault, ch, dv))
    if weak:
        for fault, ch, dv in weak:
            print("   %-22s %-26s |d| = %.3f" % (fault, short(ch), dv))
    else:
        print("   none below |d| = 0.2")
    report["weak_declared"] = [(f, c, v) for f, c, v in weak]

    json.dump(report, open(out_path, "w"), indent=2)
    print("\nsaved %s\n" % out_path)
    return report


def name_of(c, domains):
    return str(c)


def main():
    meta = json.loads((DATA / "metadata.json").read_text())
    channels = [str(x) for x in np.load(OUT / "feature_cols.npy",
                                        allow_pickle=True)]
    X = np.concatenate([np.load(OUT / "X_train.npy"),
                        np.load(OUT / "X_test.npy")])
    y = np.concatenate([np.load(OUT / "y_train.npy"),
                        np.load(OUT / "y_test.npy")])
    dom_raw = meta["fault_localization_domains"]["domains"]
    names = {c: meta["class_names"][str(c)] for c in DOMAIN_KEY}
    domains = {names[c]: [f for f in dom_raw[k] if f in channels]
               for c, k in DOMAIN_KEY.items()}
    ymap = {names[c]: c for c in DOMAIN_KEY}

    # re-key y so the loop can use the readable names
    class _Y:
        def __init__(self, y, ymap):
            self.y, self.ymap = y, ymap

        def __eq__(self, other):
            return self.y == (self.ymap[other] if other in self.ymap else other)

    analyse("MoboFleet", X, _Y(y, ymap), channels, domains, 0,
            OUT / "measured_domains.json")


if __name__ == "__main__":
    main()
