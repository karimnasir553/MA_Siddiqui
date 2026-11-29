"""FedAvg training for the robo_fleet LSTM classifier.

Implements McMahan et al. (2017) federated averaging over the four robot
clients of the MoboFleet dataset. The model architecture, loss and optimiser
match ``LSTMTrainer`` so that a federated run is directly comparable with the
centralised baseline used in notebook 11.

Accounting of what crosses the wire is recorded in ``CommLog`` because the
question "what information actually has to be shared" is part of the study.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .lstm_classifier import LSTMClassifier


@dataclass
class CommLog:
    """Bytes exchanged between server and clients, by category."""

    n_params: int = 0
    n_clients: int = 0
    n_rounds: int = 0
    class_count_floats: int = 0          # label histogram, shared once
    baseline_floats: int = 0             # SHAP background statistic, shared once
    per_round_notes: list = field(default_factory=list)

    BYTES = 4  # float32

    @property
    def weights_bytes(self) -> int:
        """Model weights up and down, every round, for every client."""
        return self.n_params * self.BYTES * 2 * self.n_clients * self.n_rounds

    @property
    def stats_bytes(self) -> int:
        return (self.class_count_floats + self.baseline_floats) * self.BYTES

    @property
    def total_bytes(self) -> int:
        return self.weights_bytes + self.stats_bytes

    def summary(self) -> str:
        mb = self.total_bytes / 1024 ** 2
        per_round = self.n_params * self.BYTES * 2 * self.n_clients / 1024 ** 2
        return (
            f"parameters per model : {self.n_params:,}\n"
            f"clients x rounds     : {self.n_clients} x {self.n_rounds}\n"
            f"weights per round    : {per_round:.2f} MB (all clients, up+down)\n"
            f"weights total        : {self.weights_bytes / 1024**2:.2f} MB\n"
            f"aggregate statistics : {self.stats_bytes} B "
            f"({self.class_count_floats} class counts "
            f"+ {self.baseline_floats} baseline means)\n"
            f"TOTAL                : {mb:.2f} MB\n"
            f"raw sensor windows shared: 0"
        )


def _state_to_vector_count(state: dict) -> int:
    return sum(v.numel() for v in state.values())


def fedavg_train(
    client_X: list[np.ndarray],
    client_y: list[np.ndarray],
    *,
    input_size: int,
    num_classes: int,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    lr: float = 1e-3,
    rounds: int = 20,
    local_epochs: int = 2,
    batch_size: int = 128,
    class_weights: torch.Tensor | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[LSTMClassifier, CommLog, list[float]]:
    """Train one global model by federated averaging.

    Each round every client starts from the current global weights, runs
    ``local_epochs`` passes over its own data, and returns its weights. The
    server averages them weighted by client sample count. Raw data never
    leaves a client.

    Total local work is ``rounds * local_epochs`` epochs per client, which is
    set to match the centralised baseline's epoch budget.

    Returns the global model, the communication log, and the mean local loss
    per round.
    """
    n_clients = len(client_X)
    sizes = np.array([len(x) for x in client_X], dtype=np.float64)
    weights_by_size = sizes / sizes.sum()

    torch.manual_seed(seed)
    global_model = LSTMClassifier(input_size, hidden_size, num_layers,
                                  num_classes, dropout)

    comm = CommLog(
        n_params=_state_to_vector_count(global_model.state_dict()),
        n_clients=n_clients,
        n_rounds=rounds,
        class_count_floats=n_clients * num_classes,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    loaders = []
    for x, y in zip(client_X, client_y):
        ds = TensorDataset(torch.tensor(x, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.long))
        loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=True))

    history: list[float] = []
    t0 = time.time()

    for rnd in range(rounds):
        global_state = global_model.state_dict()
        client_states, round_losses = [], []

        for k in range(n_clients):
            local = LSTMClassifier(input_size, hidden_size, num_layers,
                                   num_classes, dropout)
            local.load_state_dict(copy.deepcopy(global_state))
            # Fresh optimiser each round: standard FedAvg, since Adam moments
            # are local state the server never sees.
            opt = torch.optim.Adam(local.parameters(), lr=lr)
            local.train()

            running = 0.0
            n_batches = 0
            for _ in range(local_epochs):
                for xb, yb in loaders[k]:
                    opt.zero_grad()
                    loss = criterion(local(xb), yb)
                    loss.backward()
                    opt.step()
                    running += loss.item()
                    n_batches += 1
            round_losses.append(running / max(n_batches, 1))
            client_states.append(local.state_dict())

        # Weighted average, the FedAvg step.
        new_state = {}
        for key in global_state:
            if global_state[key].dtype.is_floating_point:
                stacked = torch.stack(
                    [cs[key].float() * w for cs, w in zip(client_states, weights_by_size)]
                )
                new_state[key] = stacked.sum(dim=0).to(global_state[key].dtype)
            else:
                new_state[key] = client_states[0][key]
        global_model.load_state_dict(new_state)

        mean_loss = float(np.mean(round_losses))
        history.append(mean_loss)
        if verbose and (rnd + 1) % 2 == 0:
            print(f"  round {rnd+1:>3}/{rounds}  mean local loss={mean_loss:.4f}")

    if verbose:
        print(f"  federated training took {time.time() - t0:.1f}s")

    global_model.eval()
    return global_model, comm, history


def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(np.asarray(X[i:i + batch_size], dtype=np.float32))
            outs.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(outs) if outs else np.empty((0, 0))
