"""Deletion test: does blanking SHAP's top sensors hurt the model more than random ones?

For each fault class and method, take the method's per-class sensor ranking,
replace the top-k sensors with their training mean in every test window of that
class, and measure the drop in the model's probability for the true class.
Compare with 200 random k-sensor sets. Uses the central LSTM.
"""
import json
from pathlib import Path
import numpy as np
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.lstm_classifier import LSTMClassifier

RES = Path(__file__).resolve().parents[1] / "results" / "robo_fleet"
METHODS = [("Flat KernelSHAP", "kernelshap"), ("Windowed SHAP", "partitionshap"),
           ("TimeSHAP", "timeshap"), ("Perturbation", "winit")]
KS = (1, 3, 5)
N_RANDOM = 200
rng = np.random.default_rng(0)

Xte = np.load(RES / "X_test.npy").astype(np.float32)
yte = np.load(RES / "y_test.npy").astype(np.int64)
mu = np.load(RES / "X_train.npy").astype(np.float32).mean(axis=(0, 1))
cols = [str(c) for c in np.load(RES / "feature_cols.npy", allow_pickle=True)]
F = Xte.shape[2]

model = LSTMClassifier(F, 128, 2, 5, 0.3)
model.load_state_dict(torch.load(RES / "lstm_weights.pth"))
model.eval()


def prob(X, c):
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), 1)[:, c].numpy()


def drop(X, c, chans, p0):
    Xb = X.copy()
    Xb[:, :, list(chans)] = mu[list(chans)]
    return float((p0 - prob(Xb, c)).mean())


out = {}
for c in range(1, 5):
    X = Xte[yte == c]
    p0 = prob(X, c)
    rand = {k: float(np.mean([drop(X, c, rng.choice(F, k, replace=False), p0)
                              for _ in range(N_RANDOM)])) for k in KS}
    out[c] = {"n": int(len(X)), "p_before": float(p0.mean()), "random": rand}
    for label, pre in METHODS:
        v = np.load(RES / f"{pre}_feat_cls{c}.npy")
        order = np.argsort(-v)
        out[c][label] = {k: drop(X, c, order[:k], p0) for k in KS}
        out[c][label]["top"] = [cols[i] for i in order[:5]]
    print(c, json.dumps({k: v for k, v in out[c].items() if k != "random"}, default=str)[:300])

(RES / "deletion_test.json").write_text(json.dumps(out, indent=2))
print("\nMean drop in true-class probability over the 4 faults")
print("%-16s" % "method" + "".join("  top-%d" % k for k in KS))
for label in ["random"] + [m for m, _ in METHODS]:
    row = [np.mean([out[c][label][k] for c in range(1, 5)]) for k in KS]
    print("%-16s" % label + "".join("  %.3f" % r for r in row))
