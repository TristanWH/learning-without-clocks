from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class MicroEventEncoder(nn.Module):
    """5 microbins per main step; temporal cache is 2x32 floats, no full history."""
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(6,12,3,2,1), nn.GroupNorm(3,12), nn.SiLU(),
            nn.Conv2d(12,16,3,2,1), nn.GroupNorm(4,16), nn.SiLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(256,32), nn.LayerNorm(32), nn.SiLU())
        self.temporal = nn.Conv1d(32,32,3,groups=32)
        self.project = nn.Sequential(nn.Linear(32,64),nn.LayerNorm(64),nn.SiLU())

    def forward(self, packets):
        b,t = packets.shape[:2]
        x = self.spatial(packets.reshape(b*t*5,6,32,32)).reshape(b,t*5,32).transpose(1,2)
        x = F.silu(self.temporal(F.pad(x,(2,0)))).transpose(1,2).reshape(b,t,5,32).mean(2)
        return self.project(x)

    def step(self, packet, cache):
        b = len(packet)
        x = self.spatial(packet.reshape(b*5,6,32,32)).reshape(b,5,32).transpose(1,2)
        joined = torch.cat((cache,x),-1)
        out = F.silu(self.temporal(joined)).mean(-1)
        return self.project(out), joined[:,:,-2:].clone()
