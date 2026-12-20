from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .recurrent import SDNetGRU


def train_model(q: np.ndarray, labels: np.ndarray, seed: int, hidden_size: int = 16,
                epochs: int = 8, batch_size: int = 512, lr: float = 2e-3) -> tuple[SDNetGRU, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SDNetGRU(hidden_size=hidden_size)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    q_tensor = torch.as_tensor(q, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    order = np.arange(len(labels))
    losses = []
    model.train()
    for epoch in range(epochs):
        rng.shuffle(order)
        total = 0.0
        count = 0
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start:start + batch_size], dtype=torch.long)
            batch_q = q_tensor[idx]
            batch_y = y[idx]
            h = torch.zeros((len(idx), model.hidden_size))
            opt.zero_grad()
            step_losses = []
            for _ in range(16):
                samples = torch.multinomial(batch_q, 1).squeeze(1)
                onehot = torch.zeros((len(idx), 4))
                onehot.scatter_(1, samples[:, None], 1.0)
                h, logits = model.step(onehot, h)
                step_losses.append(loss_fn(logits, batch_y))
            loss = sum(step_losses[i] for i in (3, 7, 15)) / 3.0
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
            count += len(idx)
        losses.append(total / max(count, 1))
    model.eval()
    with torch.no_grad():
        # Task accuracy is evaluated on the model's own stochastic evidence,
        # not on an unrelated fixed one-hot sequence.
        h = torch.zeros((len(labels), model.hidden_size))
        for _ in range(16):
            samples = torch.multinomial(q_tensor, 1).squeeze(1)
            onehot = torch.zeros((len(labels), 4)); onehot.scatter_(1, samples[:, None], 1.0)
            h, logits = model.step(onehot, h)
        accuracy = float((logits.argmax(1) == y).float().mean())
    return model, {"seed": seed, "hidden_size": hidden_size, "epochs": epochs, "loss": losses, "task_accuracy": accuracy}


def save_model(model: SDNetGRU, meta: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden_size": model.hidden_size}, path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_model(path: str | Path) -> SDNetGRU:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = SDNetGRU(hidden_size=int(payload["hidden_size"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
