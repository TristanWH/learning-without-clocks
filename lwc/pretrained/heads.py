from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(32,16,1),nn.Conv2d(16,32,3,padding=1),nn.GroupNorm(4,32),nn.GELU(),nn.AvgPool2d(2),
            nn.Conv2d(32,48,3,padding=1),nn.GroupNorm(4,48),nn.GELU(),nn.AvgPool2d(2),nn.Conv2d(48,64,3,padding=1),nn.GELU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(1024,2))
    def forward(self,x):return self.net(x)


class PatientGRU(nn.Module):
    def __init__(self, arms, variables):
        super().__init__()
        self.arm=arms;self.embed=nn.Embedding(variables+1,24,padding_idx=0)
        self.interact=nn.GRU(27,64,batch_first=True) if arms=='GRU' else nn.GRUCell(27,64)
        if arms!='GRU':self.rates=nn.Parameter(torch.full((64,),-3.0))
        self.end=nn.Linear(64,1)

    def forward(self,batch):
        channels,ctx,lengths=batch
        em=self.embed(channels);x=torch.cat((em,ctx),-1)
        if self.arm=='GRU':
            _,state=self.interact(pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False))
            return self.end(state[0]).ravel()
        lens=lengths.to(x.device);h=x.new_zeros((len(x),64));rate=F.softplus(self.rates)
        for i in range(x.shape[1]):
            gap=ctx[:,i,1:2].expm1()
            state=self.interact(x[:,i],h*torch.exp(-rate*gap))
            h=torch.where((lens>i)[:,None],state,h)
        return self.end(h).ravel()
