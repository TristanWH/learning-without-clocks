from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BiErlangCFEBlock(nn.Module):
    def __init__(self, directed, causal=False):
        super().__init__()
        self.directed=directed
        self.causal=causal
        self.norm=nn.LayerNorm(768)
        self.log_tau=nn.Parameter(torch.tensor([15.,45.,135.,360.]).log())
        self.local=nn.Conv1d(768,768,3,groups=768)
        self.fuse=nn.Linear(768 if causal else 1536,768,bias=False)
        self.gate=nn.Linear(768,1536)
        self.mix=nn.Linear(768,768)
        self.p1,self.p2,self.q1,self.q2=[nn.Linear(768,256,bias=False) for _ in range(4)]
        self.out=nn.Linear(256,768,bias=False)
        nn.init.zeros_(self.out.weight)

    def envelope(self,h,t,mask):
        gap=t[:,None,:,None]-t[:,None,None,:]
        gap=gap/self.log_tau.exp().float().clamp(1.,10000.)[None,:,None,None]
        values=h.reshape(*h.shape[:2],4,192).transpose(1,2)
        valid=mask[:,None,None,:]&mask[:,None,:,None]
        def direction(distance):
            age=distance.clamp_min(0)
            w=torch.exp(-age)*((distance>=0)&valid)
            z=(w.to(h.dtype)@values).transpose(1,2).reshape_as(h)
            transfer=((w*age).to(h.dtype)@values).transpose(1,2).reshape_as(h) if self.directed else None
            return z,transfer
        forward,s_forward=direction(gap)
        if self.causal:return forward,s_forward,None,None
        backward,s_backward=direction(-gap)
        return forward,s_forward,backward,s_backward

    def forward(self,x,t,mask):
        h=self.norm(x).masked_fill(~mask[...,None],0.)
        u,s,v,r=self.envelope(h,t,mask)
        positions=F.pad(h.transpose(1,2),(2,0) if self.causal else (1,1))
        f=self.local(positions).transpose(1,2)
        z=h+f+self.fuse(u if self.causal else torch.cat((u,v),-1))
        a,b=self.gate(z).chunk(2,-1)
        output=self.mix(F.silu(a)*b)
        if self.directed:
            comm=self.p1(h)*self.p2(s)-self.p2(h)*self.p1(s)
            if not self.causal:
                comm=comm+self.q1(h)*self.q2(r)-self.q2(h)*self.q1(r)
            output=output+self.out(comm)
        return (x+output).masked_fill(~mask[...,None],0.)


class BiErlangLip(nn.Module):
    def __init__(self,n_stem,n_suffix,directed,causal=False):
        super().__init__()
        self.layers=nn.ModuleList(BiErlangCFEBlock(directed,causal) for _ in range(3))
        self.output_norm=nn.LayerNorm(768)
        self.attention=nn.Linear(768,4,bias=False)
        self.summary=nn.Sequential(nn.Linear(768*8+1,768),nn.GELU(),nn.Dropout(.2))
        self.stem=nn.Linear(768,n_stem)
        self.suffix=nn.Linear(768,n_suffix)
        self.word=nn.Linear(768,100)

    def encode(self,x,t,mask):
        for block in self.layers:x=block(x,t,mask)
        return self.output_norm(x).masked_fill(~mask[...,None],0.)

    def forward(self,x,t,mask,auxiliary=False):
        h=self.encode(x,t,mask)
        pieces=[]
        for a,b in ((0,7),(7,15),(15,23),(23,30)):
            pieces.append(h[:,a:b].sum(1)/mask[:,a:b].sum(1).clamp_min(1)[:,None])
        w=self.attention(h).masked_fill(~mask[...,None],-torch.inf).softmax(1)
        tips=(w.transpose(1,2)@h).flatten(1)
        duration=t.masked_fill(~mask,0.).amax(1,keepdim=True).log1p()
        v=self.summary(torch.cat((*pieces,tips,duration.to(h.dtype)),1))
        y=self.word(v)
        return (y,self.stem(v),self.suffix(v)) if auxiliary else y


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.local = nn.Conv1d(width, width, 5, dilation=dilation, padding=2*dilation, groups=width)
        self.expand = nn.Linear(width, width*2)
        self.project = nn.Linear(width, width)

    def forward(self, x):
        d = self.local(self.norm(x).transpose(1, 2)).transpose(1, 2)
        a, b = self.expand(d).chunk(2, dim=-1)
        return x + self.project(F.silu(a)*b)


class PhaseReadout(nn.Module):
    """Overlapping ordered landmarks with learnable salience and local transitions."""
    def __init__(self, channels, classes, width=192):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels,width))
        self.stack = nn.Sequential(*(TemporalBlock(width,d) for d in (1,2,4)))
        self.salience = nn.Linear(width,6)
        self.log_width = nn.Parameter(torch.full((6,), -2.35))
        self.register_buffer("anchors", torch.linspace(0,1,6))
        self.out = nn.Sequential(nn.LayerNorm(width*8),nn.Linear(width*8,width*2),nn.GELU(),
                                 nn.Dropout(.15),nn.Linear(width*2,classes))

    def forward(self, x):
        x = self.stack(self.embed(x))
        t = torch.linspace(0,1,x.size(1),device=x.device)
        distance = (t[:,None]-self.anchors)/self.log_width.exp().clamp(.04,.5)
        weight = (self.salience(x).float()-.5*distance.square()).softmax(dim=1)
        landmarks = torch.einsum("btk,btd->bkd",weight,x.float())
        return self.out(torch.cat((landmarks.flatten(1),x.mean(1),x.amax(1)),dim=1))
