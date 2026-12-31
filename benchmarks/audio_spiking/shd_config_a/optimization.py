"""The equal-weight prefix loss and Config A optimizer update."""

import math

import torch
from torch.nn import functional as F

from .model import QUERIES, SCALES, augment, scan_input


def training_batch(model, optimizer, data, ids, tokens):
    """Use D097's per-recording dropout, query loss and gradient accumulation."""
    optimizer.zero_grad(set_to_none=True)
    total,correct=0.,0
    weights=model.rms.new_ones(len(QUERIES))
    weights=weights/weights.sum()
    for sid,token in zip(ids,tokens):
        stream=augment(data.recording(sid),int(token))
        logits=model([scan_input(stream,SCALES)])[0]
        truth=torch.full((len(QUERIES),),int(data.labels[sid]),device=logits.device,dtype=torch.long)
        loss=(F.cross_entropy(logits,truth,reduction='none',label_smoothing=.05)*weights).sum()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite Config A training loss')
        (loss/len(ids)).backward()
        total+=float(loss.detach())
        correct+=int(logits[-1].argmax()==truth[-1])
    gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
    if not math.isfinite(gradient):
        raise ValueError('Nonfinite Config A gradient')
    optimizer.step()
    return total,correct,gradient
