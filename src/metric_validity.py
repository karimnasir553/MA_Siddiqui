"""When is precision@k capable of saying anything?

Localization is scored by whether a method's top-k channels fall inside the
declared domain of the class being explained. On deliberately induced fault
datasets the domains overlap, because the faults share mechanical consequences.
That overlap has a consequence nobody appears to state.

    Claim. Let F be the channel set, D_c the declared domain of class c, and
    I = intersection over c of D_c. A constant strategy that ranks the channels
    of I highest attains precision@k = 1 for every class and every k <= |I|,
    without reading the input.

    Proof. For k <= |I| the top-k set is contained in I, and I is contained in
    D_c for every c, so every one of the k channels is inside the domain.

    Corollary 1. For k <= |I|, precision@k cannot distinguish a class-sensitive
    method from a class-blind one. Both attain 1.

    Corollary 2. Reporting a random baseline does not detect this. The constant
    strategy is not random; it attains the maximum, far above the hypergeometric
    expectation |D_c| / |F|. The usual mitigation is therefore insufficient.

The practical consequence is a one-line check, computable from the domain
definitions before any method is run: compute |I|, and report only k > |I|.

This script computes |I| for both datasets, verifies the claim empirically by
constructing the constant strategy and scoring it, and sweeps k to locate the
point at which the measure regains any power.

Usage:
    python -I src/metric_validity.py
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

from scipy.special import comb  # noqa: E402

RF = ROOT / "results" / "robo_fleet"
PB = ROOT / "results" / "paderborn"
DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"

DOMAIN_KEY = {1: "caster_wheel_jam", 2: "right_side_added_load_2.5kg",
              3: "right_drive_wheel_cable", 4: "thumbtack_fault"}
METHODS = [("kernelshap", "Flat KernelSHAP"),
           ("partitionshap", "Windowed SHAP"),
           ("timeshap", "TimeSHAP"),
           ("winit", "Following WinIT")]


def random_precision(n, g, k):
    """Expected precision@k for a uniformly random ranking: just g/n."""
    return g / n if n else 0.0


def analyse(name, channels, domains, out_path, method_vectors=None):
    F = len(channels)
    inter = set.intersection(*[set(d) for d in domains.values()])
    union_out = [c for c in channels
                 if all(c not in d for d in domains.values())]

    print("=" * 74)
    print("%s: %d channels, %d domains" % (name, F, len(domains)))
    print("=" * 74)
    for k, d in domains.items():
        print("   %-30s |D| = %2d" % (k, len(d)))
    print()
    print("   intersection of all domains: |I| = %d" % len(inter))
    for c in sorted(inter):
        print("      %s" % c)
    print()
    print("   => precision@k is uninformative for every k <= %d" % len(inter))
    print()

    # Two constant strategies, both input-blind.
    #
    # The adversarial one puts the intersection first and then the channels in
    # NO domain, which is the weakest possible continuation and therefore a
    # lower bound on what any constant strategy achieves.
    #
    # The optimal one ranks every channel by how many domains contain it. It
    # needs only the domain definitions, no model and no data, and it is the
    # best a method could do without reading its input.
    order = sorted(inter) + union_out
    order += [c for c in channels if c not in order]

    from collections import Counter
    cnt = Counter()
    for d in domains.values():
        for c in d:
            cnt[c] += 1
    order_opt = sorted(channels, key=lambda c: (-cnt[c], c))

    ks = [1, 2, 3, 4, 5, 6, 8, 10]
    ks = [k for k in ks if k <= F]
    rows = []
    print("   %-26s %s" % ("", "  ".join("@%-4d" % k for k in ks)))
    const = []
    for k in ks:
        top = set(order[:k])
        const.append(float(np.mean([len(top & set(d)) / k
                                    for d in domains.values()])))
    print("   %-26s %s" % ("CONSTANT strategy",
                           "  ".join("%-5.2f" % v for v in const)))
    rnd = [float(np.mean([random_precision(F, len(d), k)
                          for d in domains.values()])) for k in ks]
    print("   %-26s %s" % ("random baseline",
                           "  ".join("%-5.2f" % v for v in rnd)))
    opt = []
    for k in ks:
        top = set(order_opt[:k])
        opt.append(float(np.mean([len(top & set(d)) / k
                                  for d in domains.values()])))
    print("   %-26s %s" % ("OPTIMAL constant",
                           "  ".join("%-5.2f" % v for v in opt)))
    rows.append(("constant_adversarial", const))
    rows.append(("constant_optimal", opt))
    rows.append(("random", rnd))

    if method_vectors:
        print()
        for key, label in METHODS:
            if key not in method_vectors:
                continue
            feats = method_vectors[key]
            vals = []
            for k in ks:
                per = []
                for c, d in domains.items():
                    v = feats.get(c)
                    if v is None:
                        continue
                    top = {channels[i] for i in np.argsort(v)[-k:]}
                    per.append(len(top & set(d)) / k)
                vals.append(float(np.mean(per)) if per else float("nan"))
            print("   %-26s %s" % (label,
                                   "  ".join("%-5.2f" % v for v in vals)))
            rows.append((key, vals))

    print()
    first = next((k for k, c in zip(ks, const) if c < 0.999), None)
    print("   constant strategy stops scoring 1.00 at k = %s" % first)
    if method_vectors:
        beaten = []
        for i, k in enumerate(ks):
            wins = [lab for key, lab in METHODS
                    for name, vals in rows if name == key
                    and vals[i] > opt[i] + 1e-9]
            if wins:
                beaten.append("@%d: %s" % (k, ", ".join(wins)))
        if beaten:
            print("   real methods that beat the OPTIMAL constant: %s"
                  % "; ".join(beaten))
        else:
            print("   NO real method beats the optimal constant at ANY k.")
            print("   The measure's best strategy on this dataset is to "
                  "ignore the input.")

    json.dump({"dataset": name, "n_channels": F,
               "domain_sizes": {k: len(v) for k, v in domains.items()},
               "intersection": sorted(inter), "I": len(inter),
               "ks": ks, "curves": dict(rows),
               "smallest_usable_k": first},
              open(out_path, "w"), indent=2)
    print("\n   saved %s\n" % out_path)
    return len(inter), first


def main():
    # ---- MoboFleet ----
    meta = json.loads((DATA / "metadata.json").read_text())
    channels = [str(x) for x in np.load(RF / "feature_cols.npy",
                                        allow_pickle=True)]
    dom_raw = meta["fault_localization_domains"]["domains"]
    domains = {c: [f for f in dom_raw[k] if f in channels]
               for c, k in DOMAIN_KEY.items()}

    mv = {}
    for key, _ in METHODS:
        d = {}
        for c in DOMAIN_KEY:
            p = RF / ("%s_feat_cls%d.npy" % (key, c))
            if p.exists():
                d[c] = np.load(p)
        if d:
            mv[key] = d
    analyse("MoboFleet", channels, domains, RF / "metric_validity.json", mv)

    # ---- Paderborn ----
    if (PB / "metadata.json").exists():
        pmeta = json.loads((PB / "metadata.json").read_text())
        pch = pmeta["channels"]
        # Both damage categories share one declared domain.
        pdom = {1: pmeta["fault_domain"], 2: pmeta["fault_domain"]}
        analyse("Paderborn", pch, pdom, PB / "metric_validity.json")

    print("=" * 74)
    print("The check is one line of code and needs no model, no explanations")
    print("and no data, only the domain definitions. It should be run before")
    print("precision@k is reported, not after.")
    print("=" * 74)


if __name__ == "__main__":
    main()
