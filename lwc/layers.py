"""Learnable reference event layers with physical-time drift and commuting jumps."""
from itertools import groupby

import torch
from torch import nn

from .drift import flow


class TMSite(nn.Module):
    """One marked site, with separate written and drift-mediated coordinates."""

    def __init__(self,n_channels,width=8,order=2,directed=True):
        super().__init__()
        if min(n_channels,width)<1 or order<2:raise ValueError('invalid site dimensions')
        self.n_channels=n_channels
        self.width=width
        self.directed=directed
        self.order=order
        self.alpha=nn.Parameter(torch.empty(n_channels,width))
        self.readout=nn.Parameter(torch.empty(order-1,n_channels,width))
        self.gate=nn.Parameter(torch.zeros(order-1,n_channels,width))
        self.log_rates=nn.Parameter(torch.linspace(2.,5.,3).view(1,3,1).repeat(order-1,1,width))
        nn.init.normal_(self.alpha,std=.3)
        nn.init.normal_(self.readout,std=.3)

    def initial(self):
        """Return a device- and dtype-matched empty state."""
        return self.alpha.new_zeros((self.order-1,3,self.width))

    def advance(self,state,delta_us):
        """Advance each triangular stage over a nonnegative interval."""
        dt=self.alpha.new_tensor(delta_us)*1e-6
        rates=self.log_rates.exp()
        flow_rates=[rates[0],*(torch.stack((rates[j-1,2],*rates[j,1:])) for j in range(1,self.order-1))]
        return torch.stack([torch.stack(flow(*s,r,dt)) for s,r in zip(state,flow_rates)])

    def jump(self,state,channels,marks):
        """Apply a complete tie group using the common pre-jump delayed traces."""
        alpha=self.alpha[channels]*marks[:,None]
        result=[]
        for j,(u,s,v) in enumerate(state):
            gain=(1+self.gate[j,channels].tanh())*self.readout[j,channels]*marks[:,None]
            if self.directed:
                delta=(gain*s).sum(dim=0)
            else:
                delta=(gain*self.alpha[channels]).sum(dim=0)
            result.append(torch.stack((u+alpha.sum(dim=0) if j==0 else u,s,v+delta)))
            if j:
                previous=result[j-1]
                result[j]=torch.stack((previous[2],s,v+delta))
        return torch.stack(result)

    def forward(self,timestamps_us,channels,marks=None,*,end_us=None):
        """Scan one ordered event stream and return its terminal state."""
        return self.scan_packets(((timestamps_us,channels,marks),),end_us=end_us)

    def scan_packets(self,packets,*,end_us=None):
        """Process chronologically ordered packets, buffering only the active tie."""
        state=self.initial()
        last=0.
        current=None
        pending=[]
        for time,site,mark in packets:
            time=torch.as_tensor(time)
            site=torch.as_tensor(site,dtype=torch.long)
            mark=self.alpha.new_ones(len(time)) if mark is None else torch.as_tensor(mark,device=self.alpha.device,dtype=self.alpha.dtype)
            if time.ndim!=1 or site.shape!=time.shape or mark.shape!=time.shape:
                raise ValueError('timestamps, channels and marks must be aligned vectors')
            for i,t in enumerate(time.detach().cpu().tolist()):
                if not (0<=t<float('inf')) or (current is not None and t<current):
                    raise ValueError('events must be in ascending physical time')
                k=int(site[i])
                if not 0<=k<self.n_channels:raise ValueError('invalid channel')
                if current is not None and t!=current:
                    state=self._group(state,current-last,pending)
                    pending=[]
                    last=current
                current=t
                pending.append((k,mark[i]))
        if pending:
            state=self._group(state,current-last,pending)
            last=current
        end=last if end_us is None else float(end_us)
        if end<last:raise ValueError('query precedes the last event')
        return self.advance(state,end-last)

    def _group(self,state,dt,events):
        canonical=sorted(events,key=lambda pair:(pair[0],float(pair[1].detach())))
        channel=torch.tensor([c for c,_ in canonical],dtype=torch.long,device=self.alpha.device)
        mark=torch.stack([m for _,m in canonical])
        return self.jump(self.advance(state,dt),channel,mark)


class CFELayer(TMSite):
    """A type-site CFE layer with optional independent spatial sites."""

    def __init__(self,n_channels,width=8,n_sites=1):
        super().__init__(n_channels,width)
        if n_sites<1:raise ValueError('n_sites must be positive')
        self.n_sites=n_sites

    def forward(self,timestamps_us,channels,marks=None,*,end_us=None,site_ids=None):
        if site_ids is None:
            if self.n_sites!=1:raise ValueError('site IDs are required for multiple sites')
            return super().forward(timestamps_us,channels,marks,end_us=end_us)
        sites=torch.as_tensor(site_ids)
        t,c=torch.as_tensor(timestamps_us),torch.as_tensor(channels)
        m=None if marks is None else torch.as_tensor(marks)
        if sites.shape!=t.shape or ((sites<0)|(sites>=self.n_sites)).any():
            raise ValueError('invalid spatial site IDs')
        return torch.stack([super(CFELayer,self).forward(t[sites==i],c[sites==i],None if m is None else m[sites==i],end_us=end_us)
                            for i in range(self.n_sites)])


class TMk(TMSite):
    """Order-k time-mediated site following the alternating drift/jump chain."""

    def __init__(self,n_channels,width=8,order=3):
        super().__init__(n_channels,width,order)


class AdditiveNS(TMSite):
    """A width-matched site whose jumps depend only on the current event."""

    def __init__(self,n_channels,width=8):
        super().__init__(n_channels,width,directed=False)


class RobustStacking(nn.Module):
    """Stack sites with messages computed only from pre-jump delayed coordinates."""

    def __init__(self,*sites):
        super().__init__()
        if not sites:raise ValueError('at least one site is required')
        self.sites=nn.ModuleList(sites)

    def forward(self,timestamps_us,channels,marks=None,*,end_us=None):
        spec=self.sites[0].alpha
        marks=spec.new_ones(len(channels)) if marks is None else torch.as_tensor(marks,device=spec.device,dtype=spec.dtype)
        states=[m.initial() for m in self.sites]
        last=0.
        t_values=torch.as_tensor(timestamps_us).tolist()
        for t,entries in groupby(enumerate(t_values),lambda x:x[1]):
            if t<last:raise ValueError('events must be chronologically ordered')
            ix=[i for i,_ in entries]
            for i,layer in enumerate(self.sites):states[i]=layer.advance(states[i],t-last)
            for i,layer in enumerate(self.sites):
                send=marks[ix] if i==0 else marks[ix]*(1+states[i-1][:,1,:].mean().tanh())
                events=list(zip(torch.as_tensor(channels)[ix].tolist(),send))
                states[i]=layer._group(states[i],0,events)
            last=t
        end=last if end_us is None else float(end_us)
        if end<last:raise ValueError('query precedes the last event')
        return self.sites[-1].advance(states[-1],end-last)
