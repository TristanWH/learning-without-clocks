from __future__ import annotations
from dataclasses import dataclass, replace
import torch
import torch.nn.functional as F
from lwc.pretrained.vision.tern_motion_probe_v1.model import MotionProbe
from lwc.pretrained.vision.tern_addressed_state_v1.model import EvidenceCell
from lwc.pretrained.vision.tern_quotient_v2.model.tern_q import State


@dataclass
class CachedState(State):
    context_cache: torch.Tensor | None = None

    def tensors(self): return super().tensors()+[self.context_cache]
    def bytes_per_sample(self): return super().bytes_per_sample()+self.context_cache.numel()*self.context_cache.element_size()//len(self.committed)
    def clone(self):
        return CachedState(self.committed.clone(),self.encoder_cache.clone(),[c.clone() for c in self.pending],
            self.step,self.commits,self.forced,self.transitions,self.sensor_bytes,self.context_cache.clone())


class CachedMotion(MotionProbe):
    """Exact reuse of already-computed context; no thresholds or new weights.

    Read-only history needs no replay at all. Revised history is recomputed
    after edits, exactly once. Quotient/eviction still follows the old rule.
    This saves redundant transport calls, not event observations or CNN calls.
    """
    def initial(self,batch=1,device=None):
        s=super().initial(batch,device)
        return CachedState(s.committed,s.encoder_cache,[],context_cache=s.committed.clone())

    def encoded_step(self,event,state,freeze_revision=False,locked_before=None):
        if not isinstance(state,CachedState): raise TypeError('cached runtime requires its own state')
        state.step+=1; state.transitions=0; before=state.context_cache
        prediction=self.predict_event(before); innovation=event-prediction
        forecast=F.smooth_l1_loss(prediction,event.detach())
        mass=event.new_zeros((len(event),1)); noop=event.new_ones((len(event),1)); norm=mass.clone(); aggregate=torch.zeros_like(event)
        changed=False
        if not freeze_revision:
            ids,changes,weights,noop=self.evidence_update(state,before,innovation,locked_before)
            if ids:
                effective=weights*changes; aggregate=effective.sum(1); mass=weights.sum(1); norm=effective.norm(dim=-1).sum(1,keepdim=True)
                cells=list(state.pending)
                for j,i in enumerate(ids):
                    c=cells[i]; code=c.code+effective[:,j] if self.arm!='current_only' else c.code
                    cells[i]=replace(c,code=code,write_mass=c.write_mass+weights[:,j])
                state.pending=cells; changed=self.arm!='current_only'
        after=self.context(state) if changed else before
        raw=self.make_token(torch.cat((after,event),-1)); code=torch.tanh(raw+(aggregate if self.arm=='current_only' else 0))
        cell=EvidenceCell(code.clone(),code,torch.full((len(event),1),state.step,dtype=torch.int64,device=event.device),event.new_zeros((len(event),1)))
        while state.pending and (len(state.pending)>=self.capacity or state.bytes_per_sample()+cell.bytes_per_sample()>self.budget):
            self.quotient(state,1,forced=True)
        if state.bytes_per_sample()+cell.bytes_per_sample()>self.budget: raise RuntimeError('state budget exceeded')
        state.pending.append(cell); state.context_cache=self.transport(after,self.value(cell)); state.transitions+=1
        return self.classifier(state.context_cache),state,dict(prediction_loss=forecast,write_mass=mass,write_norm=norm,noop_probability=noop,edited_history=self.arm!='current_only')

    def forward(self,packets,collect=False,freeze_revision=False):
        if collect: raise ValueError('training/twin snapshots outside this inference-only optimization')
        return super().forward(packets,collect=False,freeze_revision=freeze_revision)
