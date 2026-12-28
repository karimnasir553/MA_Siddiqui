"""Precision@k against MEASURED fault domains instead of the declared ones.

measured_domains.json (from measured_domains.py) lists, per fault, the |D|
channels whose raw values differ most from normal (effect size), with |D| equal
to the declared list's size. Same scoring as the declared-domain figure in
make_figures.py, so the two can be compared directly.
"""
import json
from pathlib import Path
import numpy as np

RES = Path(__file__).resolve().parents[1] / "results" / "robo_fleet"
meta = json.loads((RES.parents[1] / "data/FLMemGraph-main/data/robo_fleet/metadata.json").read_text())
cols = meta["feature_columns"]
names = [meta["class_names"][str(i)] for i in range(meta["num_classes"])]
md = json.loads((RES / "measured_domains.json").read_text())["faults"]
METHODS = [("Flat KernelSHAP", "kernelshap"), ("Windowed SHAP", "partitionshap"),
           ("TimeSHAP", "timeshap"), ("Perturbation", "winit")]
KS = (1, 3, 5)

out = {}
for which in ("declared", "measured_topk"):
    out[which] = {}
    for label, pre in METHODS:
        rows = []
        for c in range(1, 5):
            g = {cols.index(x) for x in md[names[c]][which]}
            v = np.load(RES / f"{pre}_feat_cls{c}.npy")
            rows.append([len(set(np.argsort(v)[-k:]) & g) / k for k in KS])
        out[which][label] = {"per_fault": rows, "mean": np.mean(rows, axis=0).tolist()}
    out[which]["random"] = float(np.mean([len(md[names[c]][which]) / len(cols) for c in range(1, 5)]))

(RES / "measured_precision.json").write_text(json.dumps(out, indent=2))
for which in out:
    print(f"\n{which}   (random {out[which]['random']:.2f})")
    print("%-16s" % "method" + "".join("   P@%d" % k for k in KS))
    for label, _ in METHODS:
        print("%-16s" % label + "".join("  %.2f" % x for x in out[which][label]["mean"]))
