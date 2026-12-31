from __future__ import annotations
from dataclasses import dataclass, fields, replace
import torch
from torch import nn
import torch.nn.functional as F
from lwc.pretrained.vision.tern_quotient_v2.model.tern_q import TernQ, State
from lwc.pretrained.vision.tern_quotient_root_v1.pooling import DeterministicSpatialPool

ARMS = ('current_only', 'addressed', 'addressed_twin')
CUTS = (6, 10)  # Number of already observed50ms packets.
HORIZON = 2


@dataclass
class EvidenceCell:
    birth: torch.Tensor
    code: torch.Tensor
    birth_step: torch.Tensor
    write_mass: torch.Tensor

    def tensors(self): return [getattr(self, f.name) for f in fields(self)]
    def clone(self): return EvidenceCell(*(t.clone() for t in self.tensors()))
    def bytes_per_sample(self):
        return sum(t.numel()*t.element_size() for t in self.tensors())//len(self.code)


def detach_state(state):
    out = state.clone()
    out.committed = out.committed.detach()
    out.encoder_cache = out.encoder_cache.detach()
    out.pending = [EvidenceCell(*(t.detach() for t in c.tensors())) for c in out.pending]
    return out


class AddressedTern(nn.Module):
    """Full-vector causal edits with immutable content addresses and a no-op.

    Same module tensors/forward operator counts across3arms. current_only uses
    the same editor and retrieval to enrich the NEW token, never edits old
    tokens. Thus it is an active read-only-memory control, not dead parameters.
    Oldest-prefix forced eviction remains a budget mechanism, NOT certified.
    """
    def __init__(self, arm='addressed_twin'):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('unregistered architecture arm')
        self.arm = arm
        self.capacity = 4
        self.budget = 10240
        # Preserve identical old encoder/transport/classifier initialization.
        core = TernQ('immediate')
        self.encoder, self.transport, self.classifier = core.encoder, core.transport, core.classifier
        self.encoder.spatial[6] = DeterministicSpatialPool()
        self.predict_event = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64))
        self.query = nn.Linear(128, 32)
        self.key = nn.Linear(64, 32, bias=False)
        self.noop = nn.Linear(32, 1)
        self.editor = nn.GRUCell(64, 64)
        self.make_token = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 64))
        self.decode = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64))

    def initial(self, batch=1, device=None):
        device = device or next(self.parameters()).device
        return State(torch.zeros(batch, 64, device=device), torch.zeros(batch, 32, 2, device=device), [])

    def value(self, cell): return self.decode(cell.code)

    def context(self, state):
        out = state.committed
        for cell in state.pending:
            out = self.transport(out, self.value(cell))
            state.transitions += 1
        return out

    def replay(self, state): return self.classifier(self.context(state))

    def quotient(self, state, k, forced=False):
        if not isinstance(k, int) or not 0 <= k <= len(state.pending):
            raise ValueError('commit requires oldest contiguous prefix')
        for cell in state.pending[:k]:
            state.committed = self.transport(state.committed, self.value(cell))
            state.transitions += 1
        state.pending = state.pending[k:]
        state.commits += k
        state.forced += k if forced else 0
        return state

    def evidence_update(self, state, before, innovation, locked_before=None):
        ids = [i for i, c in enumerate(state.pending)
               if locked_before is None or not bool((c.birth_step <= locked_before).all())]
        b = len(innovation)
        if not ids:
            return ids, innovation.new_zeros((b, 0, 64)), innovation.new_zeros((b, 0, 1)), innovation.new_ones((b, 1))
        q = F.normalize(self.query(torch.cat((before, innovation), -1)), dim=-1, eps=1e-6)
        keys = F.normalize(torch.stack([self.key(state.pending[i].birth) for i in ids], 1), dim=-1, eps=1e-6)
        scores = 4*(q[:, None]*keys).sum(-1)
        weights = torch.softmax(torch.cat((scores, self.noop(q)), -1), -1)
        codes = torch.stack([state.pending[i].code for i in ids], 1)
        repeated = innovation[:, None].expand_as(codes)
        proposed = self.editor(repeated.reshape(-1, 64), codes.reshape(-1, 64)).reshape_as(codes)
        return ids, proposed-codes, weights[:, :-1, None], weights[:, -1:]

    def encoded_step(self, event, state, freeze_revision=False, locked_before=None):
        state.step += 1
        state.transitions = 0
        before = self.context(state)
        prediction = self.predict_event(before)
        innovation = event-prediction
        # Event forecast is a causal auxiliary target, not GT/future input.
        prediction_loss = F.smooth_l1_loss(prediction, event.detach())
        mass = event.new_zeros((len(event), 1))
        noop = event.new_ones((len(event), 1))
        delta_norm = mass.clone()
        aggregate = torch.zeros_like(event)
        if not freeze_revision:
            ids, changes, weights, noop = self.evidence_update(state, before, innovation, locked_before)
            if ids:
                effective = weights*changes
                aggregate = effective.sum(1)
                mass = weights.sum(1)
                delta_norm = effective.norm(dim=-1).sum(1, keepdim=True)
                pending = list(state.pending)
                for j, i in enumerate(ids):
                    c = pending[i]
                    code = c.code+effective[:, j] if self.arm != 'current_only' else c.code
                    # Both controls carry the same finite accounting ledger.
                    pending[i] = replace(c, code=code, write_mass=c.write_mass+weights[:, j])
                state.pending = pending
        after = self.context(state)
        raw = self.make_token(torch.cat((after, event), -1))
        # current_only routes computed edits to the new token, not history.
        code = torch.tanh(raw+(aggregate if self.arm == 'current_only' else 0))
        cell = EvidenceCell(code.clone(), code, torch.full((len(event), 1), state.step,
            dtype=torch.int64, device=event.device), event.new_zeros((len(event), 1)))
        while state.pending and (len(state.pending) >= self.capacity or
                state.bytes_per_sample()+cell.bytes_per_sample() > self.budget):
            self.quotient(state, 1, forced=True)
        if state.bytes_per_sample()+cell.bytes_per_sample() > self.budget:
            raise RuntimeError('hard state budget exceeded')
        state.pending.append(cell)
        out = self.classifier(self.transport(after, self.value(cell)))
        state.transitions += 1
        return out, state, dict(prediction_loss=prediction_loss, write_mass=mass,
            write_norm=delta_norm, noop_probability=noop, edited_history=self.arm != 'current_only')

    def step(self, packet, state, freeze_revision=False, locked_before=None):
        event, state.encoder_cache = self.encoder.step(packet, state.encoder_cache)
        return self.encoded_step(event, state, freeze_revision, locked_before)

    def forward(self, packets, collect=False, freeze_revision=False):
        encoded = self.encoder(packets)
        state = self.initial(len(packets), packets.device)
        logits, losses, masses, noops = [], [], [], []
        snapshots = {}
        for t in range(encoded.shape[1]):
            out, state, extra = self.encoded_step(encoded[:, t], state, freeze_revision)
            logits.append(out)
            losses.append(extra['prediction_loss'])
            masses.append(extra['write_mass'])
            noops.append(extra['noop_probability'])
            if collect and t+1 in CUTS and t+1+HORIZON <= encoded.shape[1]:
                snapshots[t+1] = detach_state(state)
        result = dict(logits=torch.stack(logits, 1), forecast=torch.stack(losses).mean(),
            mean_write_mass=torch.stack(masses).mean(), mean_noop=torch.stack(noops).mean())
        if collect:
            result.update(encoded=encoded, snapshots=snapshots)
        return result
