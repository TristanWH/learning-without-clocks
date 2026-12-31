from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .heads import PatientGRU
from torch.nn.utils.rnn import pack_padded_sequence


class Gesture(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(14,32,3,padding=1),nn.BatchNorm2d(32),nn.GELU(),
                               nn.Conv2d(32,48,3,padding=1),nn.BatchNorm2d(48),nn.GELU(),nn.AdaptiveAvgPool2d((4,4)))
        self.head=nn.Sequential(nn.Linear(3*48*4*4,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,11))

    def forward(self,*views):
        return self.head(torch.cat([self.enc(z).flatten(1) for z in views],dim=1))


class Spec(nn.Module):
    def __init__(self,directed):
        super().__init__()
        self.directed=directed
        self.static=nn.Sequential(nn.Conv2d(4,16,5,padding=2,stride=2),nn.GELU(),
                                  nn.Conv2d(16,32,3,padding=1,stride=2),nn.GELU(),
                                  nn.AdaptiveAvgPool2d(2),nn.Flatten())
        self.moments=nn.Sequential(nn.Linear(10,32),nn.GELU())
        self.flow=nn.Sequential(nn.Conv2d(12,16,5,padding=2,stride=2),nn.GELU(),
                                nn.AdaptiveAvgPool2d(2),nn.Flatten())
        self.read=nn.Sequential(nn.Linear(160,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15))
        self.residual=nn.Linear(67,128,bias=False)
        nn.init.zeros_(self.residual.weight)
        self.prototypes=nn.Linear(128,13)

    def forward(self,image,moment,directed,angle):
        h=self.read(torch.cat((self.static(image),self.moments(moment)),dim=1))
        if self.directed:
            h=h+self.residual(torch.cat((self.flow(directed),angle),dim=1))
        z=self.prototypes(h)
        return torch.cat((z[:,:10],z[:,10:].amax(1,keepdim=True)),dim=1)

    def separation(self):
        p=F.normalize(self.prototypes.weight[[0,9,10,11,12]],dim=1)
        pair=torch.triu_indices(5,5,offset=1,device=p.device)
        return (p@p.T)[pair[0],pair[1]].clamp_min(0).mean()


def batch(data,stats,rows,points,device):
    return [torch.from_numpy(((v[rows][:,points]-m)/s).astype(np.float32)).flatten(0,1).to(device)
            for v,(m,s) in zip(data,stats)]


class HybridSpec(Spec):
    def __init__(self,directed):
        super().__init__(directed)
        self.static[0]=nn.Conv2d(10,16,5,padding=2,stride=2)


class GraphBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.mix=nn.Sequential(nn.LayerNorm(width*2),nn.Linear(width*2,2*width),nn.GELU(),
                               nn.Linear(2*width,width))
        self.scale=nn.Parameter(torch.tensor(.1))

    def forward(self,x,neighbors):
        local=x[:,neighbors].mean(2)
        return x+self.scale*self.mix(torch.cat((x,local),dim=2))


class Teacher(nn.Module):
    def __init__(self,pos,classes):
        super().__init__()
        xy=torch.from_numpy(pos.astype('f4'))/31
        edges=torch.cdist(xy,xy).argsort(1)[:,1:9]
        self.register_buffer('edges',edges)
        self.register_buffer('xy',xy)
        self.embed=nn.Linear(3,96)
        self.blocks=nn.ModuleList(GraphBlock(96) for _ in range(5))
        self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,192),nn.GELU(),nn.Dropout(.1),
                                nn.Linear(192,classes))

    def forward(self,x):
        h=self.embed(torch.cat((x[:,:,None],self.xy[None].expand(len(x),-1,-1)),dim=2))
        for module in self.blocks:h=module(h,self.edges)
        return self.head(torch.cat((h.mean(1),h.amax(1)),dim=1))


class Fingers(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(31,48),nn.LayerNorm(48),nn.GELU(),
                                  nn.Linear(48,24),nn.GELU())
        self.classify=nn.Linear(151,2)

    def forward(self,x,load,interaction,partner=None):
        state=self.encode(x)
        a,b,c=state.unbind(dim=1)
        if interaction:
            u,v,w=state[partner].unbind(1) if partner is not None else (a,b,c)
            edges=torch.cat([a*v,a*w,b*w],dim=1)
        else:
            edges=state.square().flatten(1)
        return self.classify(torch.cat([state.flatten(1),edges,load],dim=1))


class NinaTCN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv1d(12,48,9,padding=4),nn.GroupNorm(6,48),nn.GELU(),nn.AvgPool1d(2),
            nn.Conv1d(48,64,7,padding=3),nn.GroupNorm(8,64),nn.GELU(),nn.AvgPool1d(2),
            nn.Conv1d(64,96,7,padding=6,dilation=2),nn.GroupNorm(8,96),nn.GELU(),
            nn.AdaptiveAvgPool1d(4),nn.Flatten(),nn.Linear(384,128),nn.GELU(),nn.Linear(128,49))


class WisdmTCN(nn.Sequential):
    def __init__(self, channels):
        super().__init__(
            nn.Conv1d(channels, 48, 5, padding=2), nn.GroupNorm(6, 48), nn.GELU(),
            nn.Conv1d(48, 48, 5, dilation=2, padding=4), nn.GroupNorm(6, 48), nn.GELU(),
            nn.Conv1d(48, 64, 5, dilation=4, padding=8), nn.GroupNorm(8, 64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 18),
        )


class GRUD(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input_weight = nn.Parameter(torch.zeros(width))
        self.input_bias = nn.Parameter(torch.zeros(width))
        self.hidden_decay = nn.Linear(width,128)
        self.gru = nn.GRUCell(2*width,128)
        self.head = nn.Linear(128,1)

    def forward(self, data, lengths):
        state = data.new_zeros(len(data),self.gru.hidden_size)
        last = data.new_zeros(len(data),data.shape[-1])
        for i, minute in enumerate(data.unbind(1)):
            x,m,delta=minute.unbind(1)
            active = (lengths>i)[:,None]
            input_decay = torch.exp(-F.relu(delta*self.input_weight+self.input_bias))
            signal = m*x+(1-m)*input_decay*last
            hidden = state*torch.exp(-F.relu(self.hidden_decay(delta)))
            update = self.gru(torch.cat((signal,m),dim=-1),hidden)
            state = torch.where(active,update,state)
            last = torch.where(active & m.bool(),x,last)
        return self.head(state).ravel()


class MergedGRU(PatientGRU):
    def __init__(self,names):
        super().__init__('GRU',names)

    def with_state(self, sample):
        x,meta,lengths = sample
        features = torch.cat((x @ self.embed.weight,meta),dim=-1)
        _, h = self.interact(pack_padded_sequence(features,lengths,batch_first=True,enforce_sorted=False))
        return self.end(h[0]).ravel(), h[0]

    def forward(self,sample):
        return self.with_state(sample)[0]
