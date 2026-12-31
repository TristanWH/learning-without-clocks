from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .depth import ARMS, Batch, affine, make_scan, transfer, control
from .vision.tern_cfe_v1.readout import CFEReadout
from benchmarks.audio_spiking.shd_config_a.model import slog

QUERIES = np.arange(50000,800001,50000,dtype='i8')


def records(prepared, grid, pixel_letters=False):
    if grid not in (16, 32): raise ValueError('Unregistered grid')
    if pixel_letters and grid != 32: raise ValueError('Pixel letters require stride4 grid32')
    events = prepared.events; cell = 128//grid
    dx, dy = np.tile(np.arange(-1, 2), 3), np.repeat(np.arange(-1, 2), 3)
    x = events[:, 0].astype(np.int64)[:, None]//cell + dx
    y = events[:, 1].astype(np.int64)[:, None]//cell + dy
    valid = (x >= 0)&(y >= 0)&(x < grid)&(y < grid)
    source, offset = np.nonzero(valid)
    sites = (y*grid+x)[valid]; times = prepared.times_us[source]
    if pixel_letters:
        local_x = events[source, 0].astype(np.int64) - (4*x[valid]-4)
        local_y = events[source, 1].astype(np.int64) - (4*y[valid]-4)
        if np.any((local_x<0)|(local_x>11)|(local_y<0)|(local_y>11)):
            raise ValueError('Pixel outside target receptive window')
        letters = events[source, 3].astype(np.int64)*144 + local_x*12 + local_y
    else:
        letters = events[source, 3].astype(np.int64)*9+offset
    order = np.lexsort((source, times, sites))
    return sites[order], times[order], letters[order], source[order]


def raw_queries(prepared, queries, grid, dtype, device):
    cell = 128//grid; events = prepared.events; times = prepared.times_us
    x, y, p = (events[:, k].astype(np.int64) for k in (0, 1, 3))
    site = (y//cell)*grid+x//cell; pixel=(y*128+x)*2+p
    result=np.zeros((len(queries),grid*grid,8),dtype=np.float64)
    for qi, query in enumerate(queries):
        end=np.searchsorted(times,query,side='right')
        last=np.full(128*128*2,-1,dtype=np.int64)
        np.maximum.at(last,pixel[:end],times[:end]); last=last.reshape(128,128,2)
        for polarity in (0,1):
            latest=last[:,:,polarity]; present=latest>=0
            for ti,tau in enumerate((5.,20.,100.)):
                surface=np.zeros((128,128),dtype=np.float64)
                surface[present]=np.exp(-((query-latest[present])/1000)/tau)
                result[qi,:,3*polarity+ti]=surface.reshape(grid,cell,grid,cell).mean(axis=(1,3)).reshape(-1)
        counts=np.bincount(site[:end]*2+p[:end],weights=np.exp(-((query-times[:end])/1000)/20),minlength=grid*grid*2)
        result[qi,:,6:]=np.log1p(counts.reshape(-1,2))
    return torch.as_tensor(result,dtype=dtype,device=device)


class SiteInput(nn.Module):
    def __init__(self,grid,width,rms,arm,seed):
        super().__init__();self.grid=grid;self.width=width;self.arm=arm
        self.channels=4*width+8
        values=torch.as_tensor(rms,dtype=torch.float32)
        if values.shape!=(4,) or not torch.isfinite(values).all() or (values<=0).any():
            raise ValueError('Four positive fold-fit RMS buffers required')
        self.register_buffer('block_rms',values.clone())
        self.block_gain=nn.Parameter(torch.ones(4))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+17023)
            self.convolution=nn.Sequential(nn.Conv2d(self.channels,64,3,padding=1),nn.GELU(),nn.Dropout(.1),
                nn.Conv2d(64,64,3,padding=1),nn.GELU(),nn.Dropout(.1),nn.Conv2d(64,32,3,padding=1))
            self.residual=nn.Linear(self.channels,32)
        self.normalization=nn.LayerNorm(32)

    def transform(self,x):
        w=self.width;pieces=[]
        for i,(a,b) in enumerate([(0,w),(w,2*w),(2*w,4*w),(4*w,4*w+8)]):
            value=slog(x[...,a:b]) if i<3 else x[...,a:b]
            if self.arm=='ZERO' and i<3:value=torch.zeros_like(value)
            pieces.append(value*self.block_gain[i]/self.block_rms[i])
        return torch.cat(pieces,-1)

    def forward(self,x):
        x=self.transform(x);batch=x.shape[0]
        if x.shape[1:]!=(self.grid*self.grid,self.channels):raise ValueError('Invalid grid/features')
        conv=self.convolution(x.transpose(1,2).reshape(batch,self.channels,self.grid,self.grid))
        conv=conv.flatten(2).transpose(1,2)
        y=self.normalization(conv+self.residual(x))
        if self.grid==32:
            y=F.avg_pool2d(y.transpose(1,2).reshape(batch,32,32,32),2).flatten(2).transpose(1,2)
        return y


class Readout(CFEReadout):
    def __init__(self,rms,arm,grid=32,width=8,seed=23):
        super().__init__(seed=seed);self.grid=grid;self.width=width
        self.site_input=SiteInput(grid,width,rms,arm,seed)

    # Inference uses the stored site projection, with no reinitialization.
    def _validate(self,state,raw,active):
        if state.ndim!=4 or state.shape[-2:]!=(self.grid*self.grid,4*self.width):raise ValueError('state shape')
        if raw.shape!=(*state.shape[:3],8) or active.shape!=state.shape[:3]:raise ValueError('raw/activity shape')
        if active.dtype!=torch.bool:raise TypeError('activity must be bool')
        if raw.dtype!=state.dtype or raw.device!=state.device:raise TypeError('feature type mismatch')

    def spatial_summary(self,state,raw,active):
        if self.grid==32:
            active=F.max_pool2d(active.float().reshape(-1,1,32,32),2).reshape(-1,256).bool()
        return super().spatial_summary(state,raw,active)


class SiteProjection(nn.Module):
    def __init__(self,base,banks):
        super().__init__()
        width=32*banks+8
        self.norm=base.normalization
        self.register_buffer('rms',torch.ones(3*banks+1))
        self.gains=nn.Parameter(torch.ones(3*banks+1))
        self.convolution=base.convolution
        self.residual=base.residual
        if banks>1:
            self.convolution[0]=nn.Conv2d(width,64,3,padding=1)
            self.residual=nn.Linear(width,32)
        self.widths=(8,8,16)*banks+(8,)

    def blocks(self,state):
        items=state.split(self.widths,-1)
        return (*map(control.slog,items[:-1]),items[-1])

    def forward(self,state):
        x=torch.cat([v*self.gains[j]/self.rms[j] for j,v in enumerate(self.blocks(state))],-1)
        out=self.convolution(x.transpose(1,2).reshape(len(x),x.shape[-1],16,16))
        return self.norm(out.flatten(2).transpose(1,2)+self.residual(x))


class GestureReadout(Readout):
    def __init__(self,spec,seed):
        super().__init__([1.]*4,'TM' if spec.second else 'NS',grid=16,width=8,seed=seed)
        self.banks=spec.banks
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+17023)
            self.site_input=SiteProjection(self.site_input,spec.banks)

    def _validate(self,state,raw,active):
        assert state.shape[-2:]==(256,32*self.banks)
        assert raw.shape==(*state.shape[:3],8) and active.shape==state.shape[:3]
        assert active.dtype==torch.bool and state.dtype==raw.dtype




KEYS = ('ADD','TM_Sym','EWS_2','TM_Dir')
NAMES = dict(zip(KEYS,('ADD','TM-Sym','EWS-2','TM-Dir')))
HEAD_QUERIES = (50,100,200,400,800)
LABELS = ('hand_clapping','right_hand_wave','left_hand_wave','right_arm_clockwise',
          'right_arm_counterclockwise','left_arm_clockwise','left_arm_counterclockwise',
          'arm_roll','air_drums','air_guitar','other')


def canonical_indices(t,x):
    return np.lexsort((x[:,2],x[:,1],x[:,0],t))


def prefix_queries(end):
    return np.unique(np.r_[QUERIES[QUERIES<=end],np.int64(end)])


def prepare(t,x,queries,canonical=False):
    n = np.searchsorted(t,queries[-1],side='right')
    t,x = t[:n],x[:n]
    if canonical:
        order = canonical_indices(t,x)
        t,x = t[order],x[order]
    a = SimpleNamespace(events=np.column_stack((x[:,0],x[:,1],t,x[:,2])),times_us=t)
    site,tick,letter,source = records(a,16,False)
    intrinsic = ((x[source,:2]%8)+.5)/8-.5
    raw = raw_queries(a,queries,16,torch.float32,'cpu').numpy()
    return make_scan(site,tick,letter,intrinsic,raw,queries,source)


class Core(nn.Module):
    def __init__(self,key,seed):
        super().__init__()
        self.key = key
        rng = torch.Generator().manual_seed(seed+1009)
        for name,width in (('theta_u',8),('theta_s',8),('theta_v',16)):
            setattr(self,name,nn.Parameter(math.log(2)+math.log(1000)*torch.rand(width,generator=rng)))
        self.rho = nn.Parameter(torch.ones(8))
        self.bias = nn.Parameter(.05*torch.randn(18,16,generator=rng))
        self.mark = nn.Parameter(.05*torch.randn(18,16,2,generator=rng))
        self.output = nn.Linear(8,16,bias=False)
        with torch.no_grad():
            self.output.weight.copy_(.1*torch.randn(16,8,generator=rng))

    def forward(self,batch,chunks):
        rates = [torch.exp(-x.clamp(math.log(2),math.log(2000))) for x in
                 (self.theta_u,self.theta_s,self.theta_v)]
        r0,r1,rv = rates
        phi,psi = (self.bias[batch.letter]+(self.mark[batch.letter]*batch.marks[:,None,:]).sum(-1)).chunk(2,-1)
        jump = batch.aggregate(torch.cat((phi,psi),-1))
        trans = transfer(r0.repeat(2),r1.repeat(2),batch.dt,self.rho.repeat(2))
        us = affine(trans,torch.stack((jump,torch.zeros_like(jump)),-1),batch.start,'lower',chunks)
        u,s = us.unbind(-1)
        if self.key=='ADD':
            pair = phi+psi
        elif self.key=='EWS_2':
            ordered_sum = phi.double().cumsum(0)
            starts = torch.cat((batch.group.new_zeros(1),torch.nonzero(batch.group[1:]!=batch.group[:-1]).flatten()+1))
            padded = torch.cat((ordered_sum.new_zeros((1,8)),ordered_sum),0)
            within = (padded[:-1]-padded[starts][batch.group]).to(phi.dtype)
            pair = ((u[:,:8]-jump[:,:8])[batch.group]+within)*psi
        else:
            prior_phi,prior_psi = s[batch.group].chunk(2,-1)
            pair = prior_phi*psi
            if self.key=='TM_Sym':
                pair = (pair+prior_psi*phi)*.5
        added = self.output(batch.aggregate(pair))
        v = affine(torch.exp(-rv*batch.dt)[...,None,None],added[...,None],batch.start,'diagonal',chunks)[...,0]
        age = batch.age
        u_qs = (transfer(r0,r1,age,self.rho) @ us[batch.ix][...,:8,:,None])[...,0]
        v_q = v[batch.ix]*torch.exp(-rv*age)
        state = torch.cat((*u_qs.unbind(-1),v_q),-1)
        return state.masked_fill(~batch.active[...,None],0)


class GestureFourArm(nn.Module):
    def __init__(self,key,seed):
        super().__init__()
        if key not in KEYS:
            raise ValueError(key)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.core = Core(key,seed)
            self.read = GestureReadout(ARMS['L1B1_1ST'],seed)

    def states(self,items,cuts=None,chunks=0):
        ref = self.read.site_input.rms
        batch = Batch(items,ref.device,ref.dtype,cuts)
        state = self.core(batch,chunks) if len(batch.dt) else batch.raw.new_zeros((*batch.active.shape,32))
        return state,batch.raw,batch.active

    def forward(self,items,cuts=None,chunks=0):
        return self.read(*self.states(items,cuts,chunks))


def costs(key):
    update = {'ADD':0,'TM_Sym':24,'EWS_2':8,'TM_Dir':8}[key]
    return dict(macs_per_site_event=32+update,macs_per_sensor_event_interior=9*(32+update),
                first_order_drift_multiply_equivalents_per_site_tick=48,
                pair_drift_multiply_equivalents_per_site_tick=16,
                output_projection_macs_per_site_tick=128,
                convention='Mark projections and pair products only per site-event. Shared state drift and projection once per site/timestamp; explicit exponentials, reductions and readout excluded.')
