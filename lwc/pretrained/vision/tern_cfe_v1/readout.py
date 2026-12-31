"""Geometry query adapter for already-drifted CFE state, spec section 4.6."""
from __future__ import annotations

import math

import torch
from torch import nn

from lwc.pretrained.vision.tern_sparse_geometry_v1.models import RoutedMemory
from lwc.pretrained.vision.tern_stream_runtime_v1.model import CachedState


class CFEReadout(nn.Module):
    """Cold-start query sequence with the existing bounded readonly memory.

    The caller supplies causal state, raw features, and actual activity masks.
    Query cadence is not an invariance of the memory path. No labels or times
    enter this adapter, and no local state decay is applied a second time.
    """

    def __init__(self, seed=23):
        super().__init__()
        # Arm-specific front ends must not change shared readout initialization.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.memory = RoutedMemory('readonly')
            del self.memory.encoder
            self.site_input = nn.Sequential(nn.Linear(40, 32), nn.LayerNorm(32))
            self.pool_key = nn.Linear(32, 32, bias=False)
            self.pool_value = nn.Linear(32, 32, bias=False)
            self.pool_queries = nn.Parameter(torch.randn(20, 32) * 0.02)
            self.pool_log_precision = nn.Parameter(torch.cat((
                torch.full((4,), math.log(2.0)),
                torch.full((16,), math.log(8.0)),
            )))
            self.pool_readout = nn.Sequential(
                nn.Flatten(), nn.Linear(640, 64), nn.LayerNorm(64), nn.SiLU()
            )
        yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing='ij')
        coords = torch.stack((
            (xx.flatten().float() + 0.5) / 8 - 1,
            (yy.flatten().float() + 0.5) / 8 - 1,
        ), 1)
        anchors = []
        for n in (2, 4):
            y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij')
            anchors.append(torch.stack((
                (x.flatten().float() + 0.5) * 2 / n - 1,
                (y.flatten().float() + 0.5) * 2 / n - 1,
            ), 1))
        distances = (torch.cat(anchors)[:, None] - coords[None]).square().sum(-1)
        self.register_buffer('pool_distance', distances, persistent=False)

    @torch.no_grad()
    def constrain(self):
        self.pool_log_precision.clamp_(math.log(0.1), math.log(64.0))

    def initial_memory(self, reference):
        context = reference.new_zeros((reference.shape[0], 64))
        return CachedState(
            context, reference.new_zeros((reference.shape[0], 0)), [],
            sensor_bytes=0, context_cache=context.clone(),
        )

    def spatial_summary(self, state, raw, active):
        h = self.site_input(torch.cat((state, raw), -1))
        scores = torch.einsum('qc,bsc->bqs', self.pool_queries, self.pool_key(h))
        scores = scores / math.sqrt(32)
        scores = scores - self.pool_log_precision.exp()[None, :, None] * self.pool_distance[None]
        scores = scores.masked_fill(~active[:, None], -torch.inf)
        # Preserve the old zero-valued null slot for fully silent histories.
        scores_with_null = torch.cat((scores, scores.new_zeros((*scores.shape[:2], 1))), -1)
        weights = scores_with_null.softmax(-1)[:, :, :-1]
        slots = torch.einsum('bqs,bsc->bqc', weights, self.pool_value(h))
        return self.pool_readout(slots)

    @staticmethod
    def memory_accounting(memory):
        """Logical tensor payloads plus the reused packed ledger, per sample.

        Python objects, autograd saved activations, allocator reservations, and
        model weights are not persistent inference state and are not included.
        Core CFE state and raw sensor tables are accounted for by the caller.
        """
        batch = len(memory.committed)
        tensors = [
            ('committed', memory.committed),
            ('encoder_cache', memory.encoder_cache),
            ('context_cache', memory.context_cache),
        ]
        for index, cell in enumerate(memory.pending):
            for name in ('birth', 'code', 'birth_step', 'write_mass',
                         'previous_edit', 'observations'):
                tensors.append(('pending.%d.%s' % (index, name), getattr(cell, name)))
        items = []
        for name, tensor in tensors:
            size = tensor.numel() * tensor.element_size()
            if size % batch:
                raise RuntimeError('Memory tensor payload is not batch-divisible')
            items.append(dict(name=name, shape=list(tensor.shape), dtype=str(tensor.dtype),
                              batch_bytes=size, bytes_per_sample=size // batch))
        tensor_bytes = sum(item['bytes_per_sample'] for item in items)
        ledger_bytes = 64
        accounted = tensor_bytes + ledger_bytes
        if memory.sensor_bytes != 0 or accounted != memory.bytes_per_sample():
            raise RuntimeError('Reused memory accounting changed; inspect before continuing')
        return dict(
            tensors=items, tensor_bytes_per_sample=tensor_bytes,
            packed_ledger_bytes_per_sample=ledger_bytes,
            bytes_per_sample=accounted, pending_cells=len(memory.pending),
            includes_core_cfe_or_raw_tables=False,
        )

    def parameter_counts(self):
        counts = dict(readout=0, memory=0, classifier=0, forecast=0)
        for name, parameter in self.named_parameters():
            if name.startswith('memory.classifier.'):
                group = 'classifier'
            elif name.startswith('memory.predict_event.'):
                group = 'forecast'
            elif name.startswith('memory.'):
                group = 'memory'
            else:
                group = 'readout'
            counts[group] += parameter.numel()
        counts['total'] = sum(counts.values())
        return counts

    def _validate(self, state, raw, active):
        if state.ndim != 4 or state.shape[0] < 1 or tuple(state.shape[-2:]) != (256, 32):
            raise ValueError('state must have shape [B,Q,256,32] with B > 0')
        if tuple(raw.shape) != (*state.shape[:3], 8):
            raise ValueError('raw must have shape [B,Q,256,8]')
        if tuple(active.shape) != tuple(state.shape[:3]) or active.dtype != torch.bool:
            raise ValueError('active must have shape [B,Q,256] and boolean dtype')
        if not state.is_floating_point() or raw.dtype != state.dtype:
            raise ValueError('state and raw must use the same floating dtype')
        if raw.device != state.device or active.device != state.device:
            raise ValueError('state, raw and active must be on the same device')
        parameter = next(self.parameters())
        if parameter.device != state.device or parameter.dtype != state.dtype:
            raise ValueError('model and feature dtype/device must match')

    def forward(self, state, raw, active):
        self._validate(state, raw, active)
        memory = self.initial_memory(state)
        peak = self.memory_accounting(memory)
        outputs, forecasts = [], []
        for index in range(state.shape[1]):
            event = self.spatial_summary(state[:, index], raw[:, index], active[:, index])
            logits, memory, extra = self.memory.encoded_step(event, memory)
            outputs.append(logits)
            forecasts.append(extra['prediction_loss'])
            accounting = self.memory_accounting(memory)
            if accounting['bytes_per_sample'] > peak['bytes_per_sample']:
                peak = accounting
        final = self.memory_accounting(memory)
        return dict(
            logits=torch.stack(outputs, 1) if outputs else state.new_empty((state.shape[0], 0, 11)),
            forecast=torch.stack(forecasts).mean() if forecasts else state.new_zeros(()),
            memory_bytes=peak['bytes_per_sample'],
            memory_tensor_bytes=peak['tensor_bytes_per_sample'],
            memory_peak_accounting=peak,
            memory_final_accounting=final,
            memory_state=memory,
            static_model_buffer_bytes=sum(t.numel() * t.element_size() for t in self.buffers()),
        )
