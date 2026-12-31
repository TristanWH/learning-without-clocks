from __future__ import annotations

from dataclasses import dataclass, fields
import torch
from torch import nn
import torch.nn.functional as F

from ..micro_event_encoder import MicroEventEncoder
from .transport import TransportOperator
from .distinction_residual import DistinctionResidual


@dataclass
class SubspaceCell:
    mu: torch.Tensor
    basis: torch.Tensor
    a: torch.Tensor
    birth_a: torch.Tensor
    last_delta: torch.Tensor
    sum_norm: torch.Tensor
    sum_sq_norm: torch.Tensor
    max_norm: torch.Tensor
    revisions: torch.Tensor
    stable_steps: torch.Tensor
    birth_step: torch.Tensor
    residual_energy: torch.Tensor
    direction_change: torch.Tensor

    def value(self):
        return self.mu + torch.bmm(self.basis,self.a.unsqueeze(-1)).squeeze(-1)

    def tensors(self):
        return [getattr(self,f.name) for f in fields(self)]

    def clone(self):
        return SubspaceCell(*(t.clone() for t in self.tensors()))

    def bytes_per_sample(self):
        return sum(t.numel()*t.element_size() for t in self.tensors())//len(self.mu)


@dataclass
class State:
    committed: torch.Tensor
    encoder_cache: torch.Tensor
    pending: list[SubspaceCell]
    # Packed global ledger: step, commits, forced, oldest age, mean/max revision,
    # sensor end and random token. 8 x 8 bytes, conservative fixed charge.
    step: int = 0
    commits: int = 0
    forced: int = 0
    transitions: int = 0
    sensor_bytes: int = 4096

    def tensors(self):
        return [self.committed,self.encoder_cache] + [t for c in self.pending for t in c.tensors()]

    def clone(self):
        return State(self.committed.clone(),self.encoder_cache.clone(),[c.clone() for c in self.pending],
                     self.step,self.commits,self.forced,self.transitions,self.sensor_bytes)

    def pending_bytes(self):
        return sum(c.bytes_per_sample() for c in self.pending)

    def bytes_per_sample(self):
        core = sum(t.numel()*t.element_size() for t in (self.committed,self.encoder_cache))//len(self.committed)
        return core + self.pending_bytes() + self.sensor_bytes + 64


class TernQ(nn.Module):
    def __init__(self, mode='tern_q', budget=10240, rank=4):
        super().__init__()
        if mode not in ('immediate','tern_q'):
            raise ValueError(mode)
        self.mode,self.budget,self.rank = mode,budget,rank
        # Shared modules initialized in identical order in both variants.
        self.encoder = MicroEventEncoder()
        self.transport = TransportOperator()
        self.residual = DistinctionResidual()
        self.classifier = nn.Linear(64,11)
        if mode == 'tern_q':
            self.mu = nn.Linear(64,64)
            self.basis = nn.Linear(64,64*rank)
            self.coefficient = nn.Linear(64,rank)
            self.revision = nn.Sequential(nn.LayerNorm(64*3+rank+5),nn.Linear(64*3+rank+5,64),
                                          nn.SiLU(),nn.Linear(64,rank))

    def initial(self,batch=1,device=None):
        device = device or next(self.parameters()).device
        return State(torch.zeros(batch,64,device=device),torch.zeros(batch,32,2,device=device),[])

    def make_cell(self,r,energy,step):
        b = len(r)
        basis = F.normalize(self.basis(r).reshape(b,64,self.rank),dim=1,eps=1e-6)
        a = torch.tanh(self.coefficient(r))
        z = r.new_zeros((b,1)); ints = torch.zeros((b,1),dtype=torch.int64,device=r.device)
        cell = SubspaceCell(self.mu(r),basis,a,a.clone(),torch.zeros_like(a),z.clone(),z.clone(),z.clone(),
                            ints.clone(),ints.clone(),ints+step,energy,z.clone())
        gram = torch.bmm(basis.transpose(1,2),basis)
        orth = (gram-torch.eye(self.rank,device=r.device)).square().mean()
        return cell,orth

    def revise(self,cell,state,event):
        n = cell.revisions.clamp_min(1)
        mean = cell.sum_norm/n
        std = ((cell.sum_sq_norm/n-mean.square()).clamp_min(0)+1e-8).sqrt()
        age = (state.step-cell.birth_step).to(event.dtype)/16
        stats = torch.cat((age,mean,cell.max_norm,std,cell.residual_energy),-1)
        delta = torch.tanh(self.revision(torch.cat((state.committed,event,cell.mu,cell.a,stats),-1)))
        norm = delta.norm(dim=-1,keepdim=True)
        direction = 1-F.cosine_similarity(cell.last_delta,delta,dim=-1,eps=1e-8).unsqueeze(-1)
        direction = torch.where(cell.revisions>0,direction,torch.zeros_like(direction))
        return SubspaceCell(cell.mu,cell.basis,cell.a+delta,cell.birth_a,delta,
            cell.sum_norm+norm,cell.sum_sq_norm+norm.square(),torch.maximum(cell.max_norm,norm),
            cell.revisions+1,torch.where(norm<1e-3,cell.stable_steps+1,torch.zeros_like(cell.stable_steps)),
            cell.birth_step,cell.residual_energy,direction),norm

    def quotient(self,state,k,forced=False):
        if not isinstance(k,int) or not 0<=k<=len(state.pending):
            raise ValueError('quotient requires count of oldest continuous prefix')
        for cell in state.pending[:k]:
            state.committed = self.transport(state.committed,cell.value())
            state.transitions += 1
        state.pending = state.pending[k:]
        state.commits += k
        state.forced += k if forced else 0
        return state

    def replay(self,state):
        out = state.committed
        for cell in state.pending:
            out = self.transport(out,cell.value())
            state.transitions += 1
        return self.classifier(out)

    def encoded_step(self,event,state,freeze_revision=False):
        state.step += 1
        state.transitions = 0
        proposed = self.transport(state.committed,event)
        state.transitions += 1
        residual,rec,energy = self.residual(state.committed,proposed,event)
        revisions = []
        orth = event.new_zeros(())
        if self.mode == 'immediate':
            state.committed = proposed; state.commits += 1
        else:
            if not freeze_revision:
                updated=[]
                for cell in state.pending:
                    cell,norm = self.revise(cell,state,event)
                    updated.append(cell); revisions.append(norm)
                state.pending = updated
            cell,orth = self.make_cell(residual,energy,state.step)
            cell_bytes = cell.bytes_per_sample()
            # Free an oldest prefix BEFORE inserting persistent state.
            while state.pending and state.bytes_per_sample()+cell_bytes>self.budget:
                self.quotient(state,1,forced=True)
            if state.bytes_per_sample()+cell_bytes>self.budget:
                raise RuntimeError('memory byte budget failure: cannot fit one cell')
            state.pending.append(cell)
        logits = self.replay(state)
        if state.bytes_per_sample()>self.budget:
            raise RuntimeError('memory byte budget failure')
        norms = torch.cat(revisions,1) if revisions else event.new_zeros((len(event),0))
        return logits,state,dict(rec=rec,orth=orth,revision_norms=norms)

    def step(self,packet,state,freeze_revision=False):
        event,state.encoder_cache = self.encoder.step(packet,state.encoder_cache)
        return self.encoded_step(event,state,freeze_revision)

    def forward(self,packets,freeze_revision=False):
        encoded = self.encoder(packets)
        state = self.initial(len(packets),packets.device)
        logits=[]; rec=[]; orth=[]; norms=[]
        for t in range(encoded.shape[1]):
            out,state,extra = self.encoded_step(encoded[:,t],state,freeze_revision)
            logits.append(out);rec.append(extra['rec']);orth.append(extra['orth'])
            if extra['revision_norms'].numel(): norms.append(extra['revision_norms'].reshape(-1))
        return dict(logits=torch.stack(logits,1),rec=torch.stack(rec).mean(),orth=torch.stack(orth).mean(),
                    revision_norms=torch.cat(norms) if norms else encoded.new_zeros(0))
