"""Stable exact drift and associative scans for triangular event states."""
import torch


def phi(a, b, delta):
    """Evaluate the divided exponential, including the coincident-rate limit."""
    x=(a-b).abs()*delta
    small=x<1e-4
    z=torch.where(small,torch.ones_like(x),x)
    series=1+x*(-.5+x*(1/6+x*(-1/24+x/120)))
    return delta*torch.exp(-torch.minimum(a,b)*delta)*torch.where(small,series,-torch.expm1(-z)/z)


def flow(u,s,v,rates,delta):
    """Advance a fast trace, its drift-mediated copy, and an accumulator."""
    a,b,c=rates
    return (torch.exp(-a*delta)*u,torch.exp(-b*delta)*s+b*phi(a,b,delta)*u,
            torch.exp(-c*delta)*v)


def affine_compose(first,second):
    """Compose affine maps in chronological order as matrix/offset pairs."""
    a,b=first
    c,d=second
    return c@a,(c@b.unsqueeze(-1)).squeeze(-1)+d


def associative_scan(matrices, offsets):
    """Return all prefix maps in logarithmic depth and chronological order."""
    a,b=matrices, offsets
    span=1
    while span<len(a):
        tail_a,tail_b=affine_compose((a[:-span],b[:-span]),(a[span:],b[span:]))
        a,b=torch.cat((a[:span],tail_a)),torch.cat((b[:span],tail_b))
        span*=2
    return a,b
