from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from lwc.pretrained.vision.tern_addressed_state_v1.model import AddressedTern
from lwc.pretrained.vision.tern_quotient_root_v1.pooling import DeterministicSpatialPool

ARMS = ('vector_readonly', 'vector_revisable', 'spatial_readonly', 'spatial_revisable')


class SpatialMotionEncoder(nn.Module):
    """Causal local motion before flattening; 2 x 16 x 4 x 4 float cache.

    GroupNorm sees ONE microframe at a time, never the time axis. No full-window
    attention, global time normalization, event-count-dependent endpoint or
    future packet. Weights/workspace are not part of the persistent-state cap.
    """
    cache_shape = (16, 2, 4, 4)

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(6, 16, 3, 2, 1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.GroupNorm(4, 32), nn.SiLU())
        self.residual = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32))
        self.reduce = nn.Sequential(nn.Conv2d(32, 16, 1), nn.GroupNorm(4, 16), nn.SiLU(),
            DeterministicSpatialPool())
        self.motion = nn.Conv3d(16, 16, (3, 3, 3), padding=(0, 1, 1), groups=16)
        self.readout = nn.Sequential(nn.Flatten(), nn.Linear(256, 64), nn.LayerNorm(64), nn.SiLU())

    def spatial(self, x):
        z = self.stem(x)
        return self.reduce(F.silu(z+self.residual(z)))

    def forward(self, packets):
        b, t = packets.shape[:2]
        z = self.spatial(packets.reshape(b*t*5, 6, 32, 32))
        z = z.reshape(b, t*5, 16, 4, 4).transpose(1, 2)
        m = F.silu(z+self.motion(F.pad(z, (0, 0, 0, 0, 2, 0))))
        v = self.readout(m.transpose(1, 2).reshape(b*t*5, 16, 4, 4))
        return v.reshape(b, t, 5, 64).mean(2)

    def step(self, packet, cache):
        b = len(packet)
        if tuple(cache.shape) != (b, *self.cache_shape):
            raise ValueError('wrong spatial encoder state')
        z = self.spatial(packet.reshape(b*5, 6, 32, 32)).reshape(b, 5, 16, 4, 4).transpose(1, 2)
        joined = torch.cat((cache, z), 2)
        m = F.silu(z+self.motion(joined))
        v = self.readout(m.transpose(1, 2).reshape(b*5, 16, 4, 4)).reshape(b, 5, 64).mean(1)
        return v, joined[:, :, -2:].clone()


class MotionProbe(AddressedTern):
    """Frozen memory implementation, new front-end only; no teacher changes."""
    def __init__(self, arm):
        if arm not in ARMS: raise ValueError('unregistered arm')
        super().__init__('current_only' if arm.endswith('readonly') else 'addressed')
        self.probe_arm = arm
        if arm.startswith('spatial'):
            self.encoder = SpatialMotionEncoder()

    def initial(self, batch=1, device=None):
        state = super().initial(batch, device)
        if self.probe_arm.startswith('spatial'):
            state.encoder_cache = state.committed.new_zeros((batch, *self.encoder.cache_shape))
        return state
