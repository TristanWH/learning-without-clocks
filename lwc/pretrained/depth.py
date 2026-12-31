from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from benchmarks.audio_spiking.shd_config_a import model as control
from benchmarks.audio_spiking.shd_config_a.model import SCALES


@dataclass(frozen=True)
class Arm:
    key: str
    layers: int
    banks: int
    second: bool
    u: int = 8
    v: int = 16
    marks: int = 2
    hidden: int = 256


ARMS = {f'L{l}B{b}_{k}': Arm(f'L{l}B{b}_{k}',l,b,k=='2ND')
        for l,b in ((1,1),(1,3),(2,1),(2,3)) for k in ('1ST','2ND')}
ARMS.update({
    'ISO_STATE_1ST': Arm('ISO_STATE_1ST',1,1,False,u=6,v=20,marks=5),
    'ISO_PARAM_1ST': Arm('ISO_PARAM_1ST',1,3,False,u=3,v=7,marks=5,hidden=215),
})


def prepare(shd, queries=None):
    q = np.minimum(control.QUERIES if queries is None else queries, shd.end_us)
    end = np.searchsorted(shd.times,q[-1],side='right')
    stream = control.Stream(shd.channels[:end],shd.times[:end],shd.group_ids[:end],shd.end_us)
    site,tick,letter,source = control.records(stream,control.CELL,False)
    x = stream.channels[source]%8/7
    raw = control.raw_features(stream,q,SCALES)
    marks = np.column_stack((x,np.zeros_like(x),x*x,x**3,x**4,x**5))
    return make_scan(site,tick,letter,marks,raw,q,source)


def make_scan(site,tick,letter,marks,raw,q,source):
    members = np.r_[True,(site[1:]!=site[:-1])|(tick[1:]!=tick[:-1])][:len(tick)]
    group = np.cumsum(members)-1
    t = tick[members]
    s = site[members]
    start = np.r_[True,s[1:]!=s[:-1]][:len(s)]
    previous = np.r_[0,t[:-1]][:len(t)]
    previous[start] = 0
    bounds = np.searchsorted(s,np.arange(raw.shape[1]+1))
    ix = np.full(raw.shape[:2],-1,dtype='i8')
    for j,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        if hi>lo:
            i = np.searchsorted(t[lo:hi],q,side='right')-1
            ix[:,j] = np.where(i>=0,lo+i,-1)
    row,col = np.nonzero(ix>=0)
    age = np.zeros_like(ix)
    age[row,col] = q[row]-t[ix[row,col]]
    return letter,marks,source,group,(t-previous)/1000,start,ix,age/1000,raw


class Batch:
    def __init__(self, items, device, dtype, cuts=None):
        letter,marks,source,group,dt,start,ix,age,raw = zip(*items)
        spans = np.cumsum([0]+[len(x) for x in dt])
        idx = np.stack([np.where(i<0,-1,i+offset) for i,offset in zip(ix,spans)])
        as_t = lambda x:torch.as_tensor(x,device=device)
        as_f = lambda x:torch.as_tensor(x,device=device,dtype=dtype)
        self.letter = as_t(np.concatenate(letter))
        self.marks = as_f(np.concatenate(marks))
        self.group = as_t(np.concatenate([g+s for g,s in zip(group,spans)]))
        self.dt = as_f(np.concatenate(dt)[:,None])
        self.start = as_t(np.concatenate(start))
        self.ix,self.active = as_t(np.maximum(0,idx)),as_t(idx>=0)
        self.age,self.raw = as_f(np.stack(age)[...,None]),as_f(np.stack(raw))
        self.parts = ()
        if cuts is not None:
            assert len(items)==1
            packet = np.searchsorted(cuts,source[0],side='right')
            self.parts = tuple(as_t(np.flatnonzero(packet==p)) for p in np.unique(packet))

    def aggregate(self, rows):
        base = rows.new_zeros((len(self.dt),rows.shape[-1]),dtype=torch.float64)
        if not self.parts:
            return base.index_add(0,self.group,rows.double()).to(rows.dtype)
        for j in self.parts:
            base = base.index_add(0,self.group[j],rows[j].double())
        return base.to(rows.dtype)


def transfer(r0,r1,dt,gain):
    d0,d1 = torch.exp(-r0*dt),torch.exp(-r1*dt)
    z = torch.zeros_like(d0)
    m = r1*gain*control.stable_phi(r1,r0,dt)
    return torch.stack((torch.stack((d0,z),-1),torch.stack((m,d1),-1)),-2)


def affine(matrix,bias,start,kind,parts=0):
    scan = control.segmented_cfe_scan
    if not parts or len(bias)<4:
        return scan(matrix,bias,start,kind)
    blocks = []
    edges = np.linspace(0,len(bias),parts+1,dtype=int)
    for lo,hi in zip(edges[:-1],edges[1:]):
        if lo==hi:
            continue
        local = bias[lo:hi].clone()
        if blocks and not bool(start[lo]):
            local[0] = local[0]+(matrix[lo] @ blocks[-1][-1][...,None])[...,0]
        starts = start[lo:hi].clone()
        starts[0] = True
        blocks.append(scan(matrix[lo:hi],local,starts,kind))
    return torch.cat(blocks,0)


class Bank(nn.Module):
    def __init__(self, spec, seed, band, letters, marks):
        super().__init__()
        if spec.u==8 and spec.v==16 and letters==6 and marks==2:
            original = control.Parameters('TM' if spec.second else 'NS',seed=seed)
            for key,param in original.named_parameters():
                setattr(self,key,param)
        else:
            g = torch.Generator().manual_seed(seed)
            def weight(shape):
                return nn.Parameter(.05*torch.randn(shape,generator=g))
            for name,width in (('theta_u',spec.u),('theta_s',spec.u),('theta_v',spec.v)):
                setattr(self,name,nn.Parameter(math.log(2)+math.log(1000)*torch.rand(width,generator=g)))
            self.rho = nn.Parameter(torch.ones(spec.u))
            self.alpha,self.A = weight((letters,spec.u)),weight((letters,spec.u,marks))
            if spec.second:
                self.R,self.w = weight((letters,spec.v,spec.u)),weight((letters,marks))
            else:
                self.beta,self.B = weight((letters,spec.v)),weight((letters,spec.v,marks))
        self.second = spec.second
        if spec.banks==3:
            for theta in (self.theta_u,self.theta_s,self.theta_v):
                with torch.no_grad():
                    theta.copy_(math.log(2)+band*math.log(10)+(theta-math.log(2))/3)

    def forward(self, batch, marks, interface, chunks):
        r0,r1,rv = (torch.exp(-x.clamp(math.log(2),math.log(2000)))
                    for x in (self.theta_u,self.theta_s,self.theta_v))
        li = batch.letter
        select = lambda weight,x:(weight[li]*x[:,None,:]).sum(-1)
        u_jump = batch.aggregate(self.alpha[li]+select(self.A,marks))
        zeros = torch.zeros_like(u_jump)
        us = affine(transfer(r0,r1,batch.dt,self.rho),torch.stack((u_jump,zeros),-1),batch.start,'lower',chunks)
        s = us[...,1]
        if self.second:
            gate = 1+torch.tanh((self.w[li]*marks).sum(-1,keepdim=True))
            added = batch.aggregate(gate*select(self.R,s[batch.group]))
        else:
            added = batch.aggregate(self.beta[li]+select(self.B,marks))
        if interface:
            vs = affine(transfer(rv,rv,batch.dt,1),torch.stack((added,torch.zeros_like(added)),-1),
                        batch.start,'lower',chunks)
            v,w = vs.unbind(-1)
            continuous = torch.cat((s,w),-1)
        else:
            v = affine(torch.exp(-rv*batch.dt)[...,None,None],added[...,None],batch.start,'diagonal',chunks)[...,0]
            continuous = None
        age = batch.age
        u_qs = (transfer(r0,r1,age,self.rho) @ us[batch.ix][...,None])[...,0]
        v_q = v[batch.ix]*torch.exp(-rv*age)
        state = tuple(x.masked_fill(~batch.active[...,None],0) for x in (*u_qs.unbind(-1),v_q))
        return state,continuous


class Network(nn.Module):
    def __init__(self,spec,seed,sites=88,letters=6,classes=20,raw_width=4,intrinsic=None):
        super().__init__()
        self.spec = spec
        self.raw_width = raw_width
        self.sites = sites
        self.marks = spec.marks if intrinsic is None else intrinsic
        banks = lambda layer:nn.ModuleList(Bank(spec,seed+1009*i+11003*layer,i,letters,
                                               self.marks if not layer else self.marks+4)
                                          for i in range(spec.banks))
        self.core = banks(0)
        self.second = banks(1) if spec.layers==2 else None
        if self.second is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+29003)
                self.bridge = nn.Linear(spec.banks*(spec.u+spec.v),4,bias=False)
        self.register_buffer('rms',torch.ones(3*spec.banks+1))
        self.gains = nn.Parameter(torch.ones_like(self.rms))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+49000)
            self.head = nn.Sequential(nn.Linear(sites*(spec.banks*(2*spec.u+spec.v)+raw_width),spec.hidden),
                                      nn.GELU(),nn.Dropout(.1),nn.Linear(spec.hidden,classes))

    def blocks(self, items, cuts=None, chunks=0):
        batch = Batch(items,self.rms.device,self.rms.dtype,cuts)
        marks = batch.marks[:,(0,2,3,4,5)] if self.marks==5 else batch.marks[:,:self.marks]
        if not len(batch.dt):
            one = tuple(batch.raw.new_zeros((*batch.active.shape,c)) for _ in self.core
                        for c in (self.spec.u,self.spec.u,self.spec.v))
            return (*one,batch.raw),batch.active,one*self.spec.layers
        first = tuple(bank(batch,marks,self.second is not None,chunks) for bank in self.core)
        state1 = tuple(v for states,_ in first for v in states)
        if self.second is None:
            chosen = state1
            intermediates = state1
        else:
            continuous = torch.cat([u for _,u in first],-1)
            compact = control.slog(continuous)
            projected = torch.stack([(compact*w).sum(-1) for w in self.bridge.weight],-1)
            keys = torch.tanh(projected)[batch.group]
            layer_marks = torch.cat((marks,keys),-1)
            chosen = tuple(v for bank in self.second for v in bank(batch,layer_marks,False,chunks)[0])
            intermediates = state1+chosen
        return (*map(control.slog,chosen),batch.raw),batch.active,intermediates

    def forward(self, items, cuts=None, chunks=0, inspect=False):
        values,_,states = self.blocks(items,cuts,chunks)
        scaled = [x*self.gains[i]/self.rms[i] for i,x in enumerate(values)]
        logits = self.head(torch.cat(scaled,-1).flatten(2))
        return (logits,states) if inspect else logits


def copy_baseline(model,original):
    model.core[0].load_state_dict(original.core.state_dict())
    model.head.load_state_dict(original.head.state_dict())
    with torch.no_grad():
        model.rms.copy_(original.rms)
        model.gains.copy_(original.gains)
    return model


def cost(spec):
    one = lambda d: (d+3)*spec.u+((spec.u+2)*spec.v+d if spec.second else (d+1)*spec.v)
    basis = max(0,spec.marks-1) if spec.marks>2 else 0
    first = spec.banks*one(spec.marks)+basis
    extra = 0 if spec.layers==1 else spec.banks*(one(spec.marks+4)+2*spec.v)+4*spec.banks*(spec.u+spec.v)
    return dict(live_scalars_per_site=spec.banks*((2*spec.u+spec.v)*spec.layers+
                 (spec.v if spec.layers>1 else 0)),mac_equivalents_per_site_event=first+extra,
                cost_scope='Decoded site-event, projection and state multiplications including mark basis, excluding coefficient exponentials and query readout')
