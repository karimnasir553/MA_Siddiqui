"""Train the robo_fleet LSTM by FedAvg and compare it with the centralised model.

The test set is identical to the one notebook 11 used, so detection numbers are
directly comparable. Only the training portion is partitioned across the four
robot clients.
"""

import json
import pathlib
import sys
import time
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

from src.models.fedavg import fedavg_train, predict_proba  # noqa: E402

DATA = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet"
OUT = ROOT / "results" / "robo_fleet"
OUT.mkdir(parents=True, exist_ok=True)

import os
ROUNDS = int(os.environ.get('FED_ROUNDS', 20))
LOCAL_EPOCHS = int(os.environ.get('FED_LOCAL_EPOCHS', 2))
SEED = 42


def main() -> None:
    meta = json.loads((DATA / "metadata.json").read_text())
    X_all = np.load(DATA / "data.npy").astype(np.float32)
    y_all = np.load(DATA / "targets.npy").astype(np.int64)
    client_ids = np.load(OUT / "client_ids.npy")

    n_classes = meta["num_classes"]
    n_feat = X_all.shape[2]
    class_names = [meta["class_names"][str(i)] for i in range(n_classes)]
    n_clients = int(client_ids.max()) + 1

    # Exactly the split notebook 11 used, reproduced by index so the client
    # labels stay aligned with the windows.
    from sklearn.model_selection import train_test_split
    idx_train, idx_test = train_test_split(
        np.arange(len(y_all)), test_size=0.2, random_state=42, stratify=y_all
    )
    X_train, y_train = X_all[idx_train], y_all[idx_train]
    X_test, y_test = X_all[idx_test], y_all[idx_test]

    # Sanity: must match the arrays notebook 11 saved.
    ref_test = np.load(OUT / "X_test.npy")
    assert np.allclose(X_test, ref_test), "test split does not match notebook 11"
    print(f"test split matches notebook 11  ({X_test.shape})")

    ct = Counter(y_train.tolist())
    total = sum(ct.values())
    cw = torch.tensor([total / (n_classes * ct[c]) for c in range(n_classes)],
                      dtype=torch.float32)

    tr_clients = client_ids[idx_train]
    client_X = [X_train[tr_clients == k] for k in range(n_clients)]
    client_y = [y_train[tr_clients == k] for k in range(n_clients)]

    print(f"\nfederated setup: {n_clients} clients, "
          f"{ROUNDS} rounds x {LOCAL_EPOCHS} local epochs "
          f"= {ROUNDS * LOCAL_EPOCHS} local epochs each")
    for k in range(n_clients):
        dist = np.bincount(client_y[k], minlength=n_classes)
        print(f"  rob_0{k}: {len(client_X[k]):>5} windows   {dist.tolist()}")

    t0 = time.time()
    model, comm, history = fedavg_train(
        client_X, client_y,
        input_size=n_feat, num_classes=n_classes,
        hidden_size=128, num_layers=2, dropout=0.3, lr=1e-3,
        rounds=ROUNDS, local_epochs=LOCAL_EPOCHS, batch_size=128,
        class_weights=cw, seed=SEED,
    )
    train_secs = time.time() - t0

    proba = predict_proba(model, X_test)
    y_pred = proba.argmax(axis=1)
    acc = accuracy_score(y_test, y_pred)
    auroc = roc_auc_score(y_test, proba, multi_class="ovr", average="macro")

    print("\n" + "=" * 60)
    print("FEDERATED MODEL ON THE NOTEBOOK-11 TEST SET")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=class_names,
                                zero_division=0, digits=3))
    print(f"accuracy    {acc:.4f}")
    print(f"macro AUROC {auroc:.4f}")
    print(f"centralised  0.9740 acc / 0.999 AUROC  (notebook 11)")

    comm.baseline_floats = n_feat   # per-channel mean used as the SHAP background
    print("\n" + "=" * 60)
    print("COMMUNICATION")
    print("=" * 60)
    print(comm.summary())
    print(f"\nwall-clock training: {train_secs:.1f}s")

    torch.save(model.state_dict(), OUT / f"lstm_weights_fedavg_r{ROUNDS}.pth")
    json.dump(
        {
            "rounds": ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "n_clients": n_clients,
            "accuracy": float(acc),
            "macro_auroc": float(auroc),
            "train_seconds": train_secs,
            "loss_history": history,
            "n_params": comm.n_params,
            "weights_bytes": comm.weights_bytes,
            "stats_bytes": comm.stats_bytes,
            "total_bytes": comm.total_bytes,
            "client_sizes": [int(len(x)) for x in client_X],
        },
        open(OUT / f"fedavg_summary_r{ROUNDS}.json", "w"),
        indent=2,
    )
    print(f"\nsaved {OUT / 'lstm_weights_fedavg.pth'}")
    print(f"saved {OUT / 'fedavg_summary.json'}")


if __name__ == "__main__":
    main()
