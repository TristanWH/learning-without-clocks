from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def norm(v):return torch.linalg.vector_norm(v,dim=2)


def invariants(x,directed):
    a,omega=x[:,:,:3],x[:,:,3:6]
    am,gm=x[:,:,8:9],x[:,:,7:8]
    a=a*am;omega=omega*gm
    dyn=(a-a.sum(dim=1,keepdim=True)/am.sum(dim=1,keepdim=True).clamp_min(1))*am
    old=F.pad(dyn.transpose(1,2),(1,0))[:,:,:-1].transpose(1,2)
    old_w=F.pad(omega.transpose(1,2),(1,0))[:,:,:-1].transpose(1,2)
    direction=(torch.linalg.cross(dyn,old)*omega).sum(2)
    control=norm(dyn)*norm(old)*norm(omega)
    cross=(dyn*old_w).sum(2);opposite=(old*omega).sum(2)
    aod=(dyn*omega).sum(2)
    return torch.stack((norm(a),norm(dyn),norm(omega),torch.asinh(aod),am[:,:,0],gm[:,:,0],
              torch.asinh(direction if directed else control),
              torch.asinh(cross-opposite if directed else cross+opposite)),axis=1)


def bank(seed,device):
    rng=np.random.default_rng(seed)
    dilations=(1,2,4,8,12)
    choice=rng.choice(dilations,4096)
    tau=np.exp(rng.uniform(np.log(.04),np.log(1.8),len(choice)))
    a=(.05*choice[:,None]*np.arange(9)[None,:])/tau[:,None]
    degree=rng.integers(0,4,len(choice))
    phase=np.exp(-a)*np.power(a,degree[:,None])
    phase=np.where(rng.random((len(choice),1))<.5,phase,phase[:,::-1])
    phase-=phase.mean(1,keepdims=True)
    phase/=np.maximum(np.linalg.norm(phase,axis=1,keepdims=True),1e-8)
    v=rng.normal(size=(len(choice),8))
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    weights=(v[:,:,None]*phase[:,None,::-1]).astype('f4')
    bias=rng.uniform(-.6,.6,len(choice)).astype('f4')
    return [(int(d),torch.from_numpy(weights[choice==d]).to(device),
             torch.from_numpy(bias[choice==d]).to(device)) for d in dilations]


def summaries(y):
    mask=y>0
    clock=torch.arange(y.shape[-1],device=y.device)[None,None]
    last_zero=torch.where(mask,-1,clock).cummax(dim=2).values
    run=((clock-last_zero).amax(dim=2)).float()/y.shape[-1]
    return torch.stack((mask.float().mean(2),run,y.kthvalue(10,dim=2).values,
                        y.kthvalue(90,dim=2).values),dim=2).flatten(1)

class Rocket(nn.Module):
    """Frozen phone grid or wearable precomputed-site features to 18 scores."""

    def __init__(self, state, phone=False):
        super().__init__()
        self.phone = phone
        self.seed = state['seed']
        self.arm = state['arm']
        names = ('mean','scale','weights','intercept')
        arrays = [state[k] for k in names] if phone else state['weights']
        for k,v in zip(names,arrays):
            self.register_buffer(k,v)

    def forward(self, x):
        if self.phone:
            v = invariants(x, self.arm == "CFE")
            pieces = []
            for d,w,b in bank(self.seed,x.device):
                pieces.append(summaries(F.conv1d(F.pad(v,(8*d,0)),w,b,dilation=d)))
            z = torch.cat(pieces,1)
        else:
            dim = self.weights.shape[0]
            count,width = {4096:(342,18),8192:(683,38)}[dim]
            rng = np.random.default_rng(self.seed)
            w = rng.normal(size=(12,count,width)).astype("f4")
            w /= np.linalg.norm(w,axis=-1,keepdims=True)
            b = rng.uniform(-.7,.7,size=(12,count)).astype("f4")
            data = x.permute(2,0,1,3)
            q = data @ torch.from_numpy(w).to(x.device).transpose(1,2)[:,None] + torch.from_numpy(b).to(x.device)[:,None,None]
            pooled = (q>0).float().mean(2)+.1*q.amax(2).tanh()
            z = pooled.transpose(0,1).reshape(len(x),-1)[:,:dim]
        return ((z-self.mean)/self.scale).double()@self.weights+self.intercept
