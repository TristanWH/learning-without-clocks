from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width,width,7,padding=3,groups=width),
            nn.GroupNorm(1,width), nn.Conv2d(width,4*width,1), nn.GELU(), nn.Conv2d(4*width,width,1))
        self.scale = nn.Parameter(torch.full((1,width,1,1),1e-2))

    def forward(self, x):
        return x + self.scale*self.layers(x)


class SpectroSemigroup(nn.Module):
    def __init__(self, classes, directed):
        super().__init__()
        self.directed = directed
        self.stem = nn.Sequential(nn.Conv2d(8,64,4,stride=2,padding=1), nn.GroupNorm(1,64))
        self.stages = nn.Sequential(ConvBlock(64), ConvBlock(64),
            nn.Conv2d(64,128,2,stride=2), ConvBlock(128), ConvBlock(128),
            nn.Conv2d(128,256,2,stride=2), *(ConvBlock(256) for _ in range(4)))
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512,classes))

    def forward(self, x):
        if not self.directed:
            x = torch.cat((x[:,:7],torch.zeros_like(x[:,7:8])),dim=1)
        z = self.stages(self.stem(x))
        return self.head(torch.cat((z.mean((2,3)),z.amax((2,3))),dim=1))


class GatedStem(nn.Module):
    def __init__(self,stem,directed):
        super().__init__()
        self.common,self.norm=stem
        self.directed=directed
        self.residual=nn.Sequential(nn.Conv2d(1,16,4,stride=2,padding=1),
                                    nn.GELU(),nn.Conv2d(16,64,1,bias=False))
        self.gamma=nn.Parameter(torch.zeros(()))

    def forward(self,x):
        common=self.common(torch.cat((x[:,:7],torch.zeros_like(x[:,7:8])),dim=1))
        if self.directed:common=common+self.gamma*self.residual(x[:,7:8])
        return self.norm(common)


class Readout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.directed = cfg['arm']=='CFE'
        spectro = SpectroSemigroup(20, self.directed)
        self.trunk = nn.Sequential(spectro.stem, spectro.stages)
        self.head = nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,20))

    def forward(self, x):
        batch = len(x)
        x = x.flatten(0,1)
        if not self.directed:
            x = torch.cat((x[:,:7], torch.zeros_like(x[:,7:8])),dim=1)
        z = self.trunk(x)
        return self.head(torch.cat((z.mean((2,3)),z.amax((2,3))),dim=1).reshape(batch,1024))


def dscnn():
    layers=[nn.Conv2d(1,48,3,stride=2,padding=1),nn.BatchNorm2d(48),nn.ReLU()]
    for _ in range(4):layers.extend((nn.Conv2d(48,48,3,padding=1,groups=48),nn.Conv2d(48,48,1),nn.BatchNorm2d(48),nn.ReLU()))
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(48,35))
