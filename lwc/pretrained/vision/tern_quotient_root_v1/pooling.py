from __future__ import annotations
"""Exact forward, deterministic backward for the fixed 8x8 -> 4x4 pool.

Adaptive pooling has disjoint 2x2 bins for this registered shape. Its CUDA
backward rejects strict determinism, although no atomic accumulation is needed
for these bins. Keep its forward unchanged and explicitly broadcast each bin's
gradient to its four distinct input pixels. No frozen encoder source is edited.
"""
import torch
from torch import nn
import torch.nn.functional as F


class _DisjointPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        if x.ndim!=4 or tuple(x.shape[-2:])!=(8,8):
            raise ValueError('registered pool requires NCHW 8x8 input')
        return F.adaptive_avg_pool2d(x,(4,4))

    @staticmethod
    def backward(ctx,grad):
        return grad.repeat_interleave(2,dim=-2).repeat_interleave(2,dim=-1)*.25


class DeterministicSpatialPool(nn.Module):
    def forward(self,x):return _DisjointPool.apply(x)
