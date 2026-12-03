"""Topology-free nonnegative point-process intensity with exact compensation."""
import torch
from torch import nn


class ExactCompensatorTPP(nn.Module):
    """Squared projected exponential modes plus learned positive base intensity."""

    def __init__(self,classes,width,rates,rank=4):
        super().__init__()
        rates=torch.as_tensor(rates,dtype=torch.get_default_dtype())
        if rates.ndim!=1 or not torch.isfinite(rates).all() or (rates<=0).any():
            raise ValueError('modes require strictly positive rates')
        self.register_buffer('rates',rates)
        self.base=nn.Parameter(torch.full((classes,),-2.))
        self.projection=nn.Parameter(torch.randn(len(rates),width,classes,rank)*.007)

    def forward(self,state,delta):
        """Return endpoint intensities and the integrated total over each interval."""
        gap=torch.as_tensor(delta,dtype=state.dtype,device=state.device).reshape(-1)
        if (gap<0).any() or len(gap)!=len(state):raise ValueError('invalid interval length')
        base=torch.nn.functional.softplus(self.base)+1e-7
        v=torch.einsum('bih,ihkr->bikr',state,self.projection)
        point=torch.einsum('bikr,bi->bkr',v,torch.exp(-gap[:,None]*self.rates))
        rates=self.rates[:,None]+self.rates[None,:]
        kernel=-torch.expm1(-gap[:,None,None]*rates)/rates
        total=base.sum()*gap+torch.einsum('bikr,bjkr,bij->b',v,v,kernel)
        return base+point.square().sum(-1),total

    def nll(self,state,delta,events,observed=None):
        """Sum survival compensation and log intensities at observed event endpoints."""
        intensity,total=self(state,delta)
        event=torch.as_tensor(events,device=state.device,dtype=torch.long)
        keep=torch.ones_like(event,dtype=torch.bool) if observed is None else torch.as_tensor(observed,device=state.device,dtype=torch.bool)
        return total.sum()-intensity[keep,event[keep]].log().sum()
