from __future__ import annotations
"""Convolution-free neural front end with explicit geometry and physical time.

Input remains the frozen raw-derived six-channel packet features, NOT an
unaggregated event-point graph. Only active local sites are recurrently updated.
Twenty spatial queries read the fixed256-site state at requested50ms outputs;
this readout is dense over sites and is not advertised as wholly event-sparse.
All four arms have the same tensors, initial weights, state cap and labels.
"""
from dataclasses import dataclass, replace
import math
import torch
from torch import nn
import torch.nn.functional as F
from lwc.pretrained.vision.tern_stream_runtime_v1.model import CachedMotion, CachedState
from lwc.pretrained.vision.tern_addressed_state_v1.model import EvidenceCell

ARMS = ('fixed_readonly', 'native_readonly', 'native_revisable', 'native_consensus')


@dataclass
class RoutedCell(EvidenceCell):
    previous_edit: torch.Tensor
    observations: torch.Tensor

    def clone(self): return RoutedCell(*(t.clone() for t in self.tensors()))


def consensus_gate(previous, current, observations, noop):
    """Parameter-free, causal edit agreement; NOT a risk certificate.

    First proposed edit stays on the new token. Subsequent aligned directions
    may also modify pending history. Disagreement is routed to the new token,
    not dropped. A high gate does not guarantee semantic correctness.
    """
    agreement = F.cosine_similarity(previous, current, dim=-1, eps=1e-6).clamp_min(0)
    return agreement[:, :, None] * (observations > 0).to(current.dtype) * (1 - noop[:, None]).clamp(0, 1)


class RoutedMemory(CachedMotion):
    def __init__(self, mode):
        if mode not in ('readonly', 'revisable', 'consensus'): raise ValueError('unregistered memory mode')
        super().__init__('spatial_readonly' if mode == 'readonly' else 'spatial_revisable')
        self.route_mode = mode

    def encoded_step(self, event, state, freeze_revision=False, locked_before=None, force_route=None):
        if not isinstance(state, CachedState): raise TypeError('cached state required')
        if force_route not in (None, 0, 1): raise ValueError('only endpoint validation overrides supported')
        state.step += 1; state.transitions = 0; before = state.context_cache
        prediction = self.predict_event(before); innovation = event - prediction
        forecast = F.smooth_l1_loss(prediction, event.detach())
        mass = event.new_zeros((len(event), 1)); noop = event.new_ones((len(event), 1)); norm = mass.clone()
        to_current = torch.zeros_like(event); changed = False; routed = mass.clone()
        if not freeze_revision:
            ids, changes, weights, noop = self.evidence_update(state, before, innovation, locked_before)
            if ids:
                effective = weights * changes
                if force_route is not None: gate = torch.full_like(weights, float(force_route))
                elif self.route_mode == 'readonly': gate = torch.zeros_like(weights)
                elif self.route_mode == 'revisable': gate = torch.ones_like(weights)
                else:
                    gate = consensus_gate(torch.stack([state.pending[i].previous_edit for i in ids], 1), effective,
                        torch.stack([state.pending[i].observations for i in ids], 1), noop)
                old_edit = gate * effective; to_current = ((1 - gate) * effective).sum(1)
                mass = weights.sum(1); norm = effective.norm(dim=-1).sum(1, keepdim=True); routed = (gate * weights).sum(1)
                cells = list(state.pending)
                for j, i in enumerate(ids):
                    c = cells[i]
                    cells[i] = replace(c, code=c.code + old_edit[:, j], write_mass=c.write_mass + weights[:, j],
                        previous_edit=effective[:, j].detach(), observations=c.observations + 1)
                state.pending = cells
                changed = bool((gate > 0).any())
        after = self.context(state) if changed else before
        raw = self.make_token(torch.cat((after, event), -1)); code = torch.tanh(raw + to_current)
        cell = RoutedCell(code.clone(), code, torch.full((len(event), 1), state.step, dtype=torch.int64, device=event.device),
            event.new_zeros((len(event), 1)), torch.zeros_like(code), torch.zeros((len(event), 1), dtype=torch.int64, device=event.device))
        while state.pending and (len(state.pending) >= self.capacity or state.bytes_per_sample() + cell.bytes_per_sample() > self.budget):
            self.quotient(state, 1, forced=True)
        if state.bytes_per_sample() + cell.bytes_per_sample() > self.budget: raise RuntimeError('bounded memory exceeded')
        state.pending.append(cell); state.context_cache = self.transport(after, self.value(cell)); state.transitions += 1
        return self.classifier(state.context_cache), state, dict(prediction_loss=forecast, write_mass=mass,
            write_norm=norm, noop_probability=noop, history_write_mass=routed, edited_history=changed)
