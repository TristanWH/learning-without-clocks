from __future__ import annotations
from torch import nn


class TransportOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(64,64)

    def forward(self, committed, interpretation):
        return self.cell(interpretation, committed)
