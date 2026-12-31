from __future__ import annotations
import torch
from torch import nn


class DistinctionResidual(nn.Module):
    """Reconstruction proxy, NOT a theorem about lost information."""
    def __init__(self):
        super().__init__()
        self.decode = nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,64))
        self.normalize = nn.LayerNorm(64)

    def forward(self, committed, proposed, event):
        estimate = self.decode(torch.cat((committed, proposed),-1))
        error = event-estimate
        return self.normalize(error), error.abs().mean(), error.square().mean(-1,keepdim=True)
