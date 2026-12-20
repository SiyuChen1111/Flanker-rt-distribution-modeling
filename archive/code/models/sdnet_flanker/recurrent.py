from __future__ import annotations

import torch
from torch import nn


class SDNetGRU(nn.Module):
    """A compact GRU accumulator with an explicit four-choice readout."""

    def __init__(self, hidden_size: int = 16, n_choices: int = 4) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.cell = nn.GRUCell(n_choices, hidden_size)
        self.readout = nn.Linear(hidden_size, n_choices)

    def step(self, sample: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.cell(sample, hidden)
        return hidden, self.readout(hidden)

    def forward(self, samples: torch.Tensor, hidden: torch.Tensor | None = None) -> torch.Tensor:
        if samples.ndim != 3:
            raise ValueError("samples must have shape (batch, steps, choices)")
        if hidden is None:
            hidden = samples.new_zeros((samples.shape[0], self.hidden_size))
        outputs = []
        for step in range(samples.shape[1]):
            hidden, logits = self.step(samples[:, step], hidden)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)
