"""Config A state updates and the shared SHD classifier."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .scan import segmented_cfe_scan


ARMS = ('ZERO', 'NS', 'TM', 'SEL', 'SEL-AUG', 'SEL-MERGE')
FOUR_ARMS = ('ADD', 'TM-Sym', 'EWS-2', 'TM-Dir')
LOG_TAU_MIN = math.log(2.0)
LOG_TAU_MAX = math.log(2000.0)
QUERIES = np.arange(100_000, 1_000_001, 100_000)
SCALES = (50_000,)
CELL, SITES, WIDE = 8, 88, 42


class CFEParameters(nn.Module):
    """Fixed-seed initialization shared by parameter name across all arms."""

    def __init__(self, arm, dtype=torch.float64, seed=23):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown CFE arm: ' + str(arm))
        if dtype not in (torch.float32, torch.float64):
            raise ValueError('CFE supports only float32 and float64')
        self.arm = arm
        self.register_buffer('_anchor', torch.empty(0, dtype=dtype), persistent=False)
        if arm == 'ZERO':
            return
        generator = torch.Generator(device='cpu').manual_seed(seed)

        def normal(shape):
            return nn.Parameter(0.05 * torch.randn(shape, generator=generator, dtype=dtype))

        def theta(size):
            return nn.Parameter(LOG_TAU_MIN + (LOG_TAU_MAX - LOG_TAU_MIN)
                                * torch.rand(size, generator=generator, dtype=dtype))

        self.theta_u = theta(8)
        self.theta_s = theta(8)
        self.theta_v = theta(16)
        self.rho = nn.Parameter(torch.ones(8, dtype=dtype))
        self.alpha = normal((18, 8))
        self.A = normal((18, 8, 2))
        if arm == 'NS':
            self.beta = normal((18, 16))
            self.B = normal((18, 16, 2))
        else:
            self.R = normal((18, 16, 8))
            self.w = normal((18, 2))

    @property
    def dtype(self):
        return self._anchor.dtype

    @property
    def device(self):
        return self._anchor.device

    def rates(self):
        if self.arm == 'ZERO':
            raise ValueError('ZERO has no CFE drift parameters')
        return tuple(torch.exp(-theta.clamp(LOG_TAU_MIN, LOG_TAU_MAX))
                     for theta in (self.theta_u, self.theta_s, self.theta_v))


def stable_phi(a, b, dt):
    """Stable divided exponential with the Decision 003 small-z evaluation."""
    dt = torch.as_tensor(dt, dtype=a.dtype, device=a.device)
    x = (b - a) * dt
    nonnegative = x >= 0
    positive_z = torch.where(nonnegative, x, torch.zeros_like(x))
    negative_z = torch.where(nonnegative, torch.zeros_like(x), -x)

    def divided_exponential(z):
        small = z <= 1e-3
        polynomial_z = torch.where(small, z, torch.zeros_like(z))
        quotient_z = torch.where(small, torch.ones_like(z), z)
        polynomial = 1 + polynomial_z * (-0.5 + polynomial_z * (
            1.0 / 6.0 + polynomial_z * (-1.0 / 24.0 + polynomial_z / 120.0)))
        quotient = -torch.expm1(-quotient_z) / quotient_z
        return torch.where(small, polynomial, quotient)

    # Retain E'(0)=-1/2 through the signed equality branch, without relying
    # on abs/min tie-gradient conventions for the individual rates.
    positive = dt * torch.exp(-a * dt) * divided_exponential(positive_z)
    negative = dt * torch.exp(-b * dt) * divided_exponential(negative_z)
    return torch.where(nonnegative, positive, negative)


def drift(u, s, v, dt, params):
    """Return drifted tensors without mutating the supplied state."""
    dt = torch.as_tensor(dt, dtype=u.dtype, device=u.device)
    if bool(torch.any(dt < 0)):
        raise ValueError('Drift duration must be nonnegative')
    lambda_u, lambda_s, lambda_v = params.rates()
    next_u = torch.exp(-lambda_u * dt) * u
    next_s = (torch.exp(-lambda_s * dt) * s
              + lambda_s * params.rho * stable_phi(lambda_s, lambda_u, dt) * u)
    next_v = torch.exp(-lambda_v * dt) * v
    return next_u, next_s, next_v


def slog(value: torch.Tensor) -> torch.Tensor:
    return torch.sign(value) * torch.log1p(torch.abs(value))


def original_letter_linear(features, weight, letters, bias=None):
    """Fixed reduction over 2 mark or 8 state coordinates, independent of batch size."""
    indices, pieces = [], []
    for letter in range(18):
        selected = np.flatnonzero(letters == letter)
        if not len(selected):
            continue
        index = torch.as_tensor(selected, dtype=torch.long, device=features.device)
        inputs = features[index]
        piece = inputs[:, :1] * weight[letter, :, 0]
        for column in range(1, inputs.shape[1]):
            piece = piece + inputs[:, column:column + 1] * weight[letter, :, column]
        if bias is not None:
            piece = piece + bias[letter]
        indices.append(selected)
        pieces.append(piece)
    restore = np.argsort(np.concatenate(indices))
    index = torch.as_tensor(restore, dtype=torch.long, device=features.device)
    return torch.cat(pieces, dim=0)[index]


def _letter_linear(features, weight, letters, bias=None):
    if weight.shape[0] == 18:
        return original_letter_linear(features, weight, letters, bias)
    if np.any(letters < 0) or np.any(letters >= weight.shape[0]):
        raise ValueError('Letter outside parameter alphabet')
    indices, pieces = [], []
    for letter in range(weight.shape[0]):
        selected = np.flatnonzero(letters == letter)
        if not len(selected):
            continue
        index = torch.as_tensor(selected, dtype=torch.long, device=features.device)
        inputs = features[index]
        piece = inputs[:, :1] * weight[letter, :, 0]
        for column in range(1, inputs.shape[1]):
            piece = piece + inputs[:, column:column+1] * weight[letter, :, column]
        if bias is not None:
            piece = piece + bias[letter]
        indices.append(selected);pieces.append(piece)
    restore = np.argsort(np.concatenate(indices))
    return torch.cat(pieces, dim=0)[torch.as_tensor(restore, device=features.device)]


@dataclass(frozen=True)
class Stream:
    channels: np.ndarray
    times: np.ndarray
    group_ids: np.ndarray
    end_us: int


def prepare(channels,times,end_us=None):
    channels=np.asarray(channels,dtype=np.int64);times=np.asarray(times)
    if times.dtype!=np.int64 or channels.shape!=times.shape or times.ndim!=1:
        raise ValueError('Aligned integer channels/int64 microseconds required')
    if np.any(channels<0) or np.any(channels>=700) or np.any(times<0):raise ValueError('Invalid SHD events')
    order=np.lexsort((channels,times));channels=channels[order];times=times[order]
    groups=np.zeros(len(times),dtype=np.int64)
    if len(times)>1:groups[1:]=np.cumsum(times[1:]!=times[:-1])
    end=int(times[-1]) if end_us is None and len(times) else int(end_us or 0)
    if len(times) and end<times[-1]:raise ValueError('Endpoint precedes events')
    return Stream(channels,times,groups,end)


def augment(stream,token):
    rng=np.random.default_rng(int(token));scale=float(rng.uniform(.8,1.2))
    times=stream.times.astype(np.float64)*scale
    channels=stream.channels+int(rng.integers(-10,11))
    inside=(channels>=0)&(channels<700);channels=channels[inside];times=times[inside]
    probability=float(rng.uniform(0,.2));keep=rng.random(len(times))>=probability
    return prepare(channels[keep],np.rint(times[keep]).astype(np.int64),int(np.rint(stream.end_us*scale)))


class Parameters(CFEParameters):
    def __init__(self,arm,letters=6,dtype=torch.float32,seed=23):
        super().__init__(arm,dtype=dtype,seed=seed)
        if letters not in (6,12) or arm not in ('TM','NS','ZERO'):raise ValueError('Unregistered SHD model')
        self.letters=letters
        if arm=='ZERO':return
        g=torch.Generator().manual_seed(seed)
        def theta(n):return nn.Parameter(math.log(2)+math.log(1000)*torch.rand(n,generator=g,dtype=dtype))
        def normal(shape):return nn.Parameter(.05*torch.randn(shape,generator=g,dtype=dtype))
        self.theta_u,self.theta_s,self.theta_v=theta(8),theta(8),theta(16)
        self.rho=nn.Parameter(torch.ones(8,dtype=dtype))
        self.alpha,self.A=normal((letters,8)),normal((letters,8,2))
        if arm=='NS':self.beta,self.B=normal((letters,16)),normal((letters,16,2))
        else:self.R,self.w=normal((letters,16,8)),normal((letters,2))


def records(stream,cell,exact):
    sites=(700+cell-1)//cell;center=stream.channels//cell
    target=center[:,None]+np.arange(-1,2)
    valid=(target>=0)&(target<sites);source,offset=np.nonzero(valid)
    target=target[valid]
    if exact:
        letters=stream.channels[source]-(4*target-4)
        if cell!=4 or np.any(letters<0) or np.any(letters>=12):raise ValueError('Channel letter bounds')
    else:letters=(stream.channels[source]%cell%2)*3+(center[source]-target+1)
    times=stream.times[source];order=np.lexsort((source,times,target))
    return target[order],times[order],letters[order],source[order]


def symmetric_jumps(matrix,alpha,gated_r,slow,starts,scan,readout_block=4):
    """Read the companion trace and the direct trace before writing at each tick."""
    n,du=alpha.shape
    if (matrix.shape!=(n,du,2,2) or slow.shape!=(n,du)
            or gated_r.shape[0]!=n or gated_r.shape[-1]!=du):
        raise ValueError('Inconsistent TM state or channel projections')
    parts=[]
    for g in gated_r.split(readout_block,dim=1):
        width=g.shape[1]
        # One copy of the log-time dynamics for each output row of the companion.
        m=matrix[:,None].expand(-1,width,-1,-1,-1).reshape(n,width*du,2,2)
        leaves=g.reshape(n,width*du)
        bias=torch.stack((leaves,torch.zeros_like(leaves)),dim=-1)
        v=scan(m,bias,starts,'lower')[...,1].reshape(n,width,du)
        reverse=(v*alpha[:,None]).sum(-1)
        direct=(g*slow[:,None]).sum(-1)
        parts.append((direct+reverse)*.5)
    return torch.cat(parts,dim=1)


def raw_features(stream, queries, scales):
    """Archived per-parity count and recency, repeated at the second fixed scale."""
    keys = (stream.channels // CELL) * 2 + stream.channels % 2
    raw = np.zeros((len(queries), SITES, 4 * len(scales)), dtype='f4')
    for row, q in enumerate(queries):
        end = np.searchsorted(stream.times, q, side='right')
        last = np.full(2 * SITES, -1, dtype='i8')
        np.maximum.at(last, keys[:end], stream.times[:end])
        present = last >= 0
        for band, scale in enumerate(scales):
            start = np.searchsorted(stream.times, q - scale, side='right')
            counts = np.bincount(keys[start:end], minlength=2 * SITES)
            recency = np.zeros(2 * SITES)
            recency[present] = np.exp(-(q - last[present]) / scale)
            raw[row, :, 4 * band:4 * band + 2] = np.log1p(counts.reshape(SITES, 2))
            raw[row, :, 4 * band + 2:4 * band + 4] = recency.reshape(SITES, 2)
    return raw


def scan_input(stream, scales):
    queries = np.minimum(QUERIES, stream.end_us)
    cut = np.searchsorted(stream.times, queries[-1], side='right')
    visible = Stream(stream.channels[:cut], stream.times[:cut], stream.group_ids[:cut], stream.end_us)
    sites, ticks, letters, source = records(visible, CELL, False)
    edges = np.searchsorted(sites, np.arange(SITES + 1))
    indices = np.full((len(QUERIES), SITES), -1, dtype='i8')
    for site, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if b != a:
            local = np.searchsorted(ticks[a:b], queries, side='right') - 1
            indices[:, site] = np.where(local >= 0, a + local, -1)
    starts = np.r_[True, sites[1:] != sites[:-1]][:len(ticks)]
    previous = np.r_[0, ticks[:-1]][:len(ticks)]
    previous[starts] = 0
    marks = np.column_stack(((visible.channels[source] % CELL) / (CELL - 1), np.zeros(len(source))))
    age = np.zeros_like(indices)
    row, site = np.nonzero(indices >= 0)
    age[row, site] = queries[row] - ticks[indices[row, site]]
    return letters, marks, (ticks - previous) / 1000, starts, indices, age / 1000, raw_features(visible, queries, scales)


class Control(nn.Module):
    def __init__(self, arm, seed, scales):
        super().__init__()
        self.arm, self.scales = arm, scales
        pair = arm in ('Full-TM', 'SYM-2')
        self.core = Parameters('TM' if pair else 'NS', seed=seed)
        if arm == 'ADD-wide':
            generator = torch.Generator().manual_seed(seed + 27_000)
            self.core.theta_v = nn.Parameter(math.log(2) + math.log(1000) * torch.rand(WIDE, generator=generator))
            self.core.beta = nn.Parameter(.05 * torch.randn(6, WIDE, generator=generator))
            self.core.B = nn.Parameter(.05 * torch.randn(6, WIDE, 2, generator=generator))
            channels = torch.arange(WIDE) % 16
            pooling = F.one_hot(channels, 16).float()
            self.register_buffer('pooling', pooling / pooling.sum(0))
        self.register_buffer('rms', torch.ones(4))
        self.gains = nn.Parameter(torch.ones(4))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 49_000)
            self.head = nn.Sequential(nn.Linear(SITES * (32 + 4 * len(scales)), 256), nn.GELU(),
                                      nn.Dropout(.1), nn.Linear(256, 20))

    def blocks(self, items):
        p = self.core
        device = self.rms.device
        letters, marks, dt, starts, index, age, raw = zip(*items)
        offsets = np.cumsum([0] + [len(row) for row in letters[:-1]])
        raw = torch.as_tensor(np.stack(raw), device=device)
        indices = np.stack([np.where(i < 0, -1, i + offset) for i, offset in zip(index, offsets)])
        active = torch.as_tensor(indices >= 0, device=device)
        if not active.any():
            return [self.rms.new_zeros((*active.shape, width)) for width in (8, 8, 16)] + [raw], active
        letters = np.concatenate(letters)
        marks = torch.as_tensor(np.concatenate(marks), dtype=self.rms.dtype, device=device)
        delta = torch.as_tensor(np.concatenate(dt), dtype=self.rms.dtype, device=device)[:, None]
        segment = torch.as_tensor(np.concatenate(starts), device=device)
        lu, ls, lv = p.rates()
        decay_u, decay_s = torch.exp(-lu * delta), torch.exp(-ls * delta)
        zero = torch.zeros_like(decay_u)
        transfer = ls * p.rho * stable_phi(ls, lu, delta)
        matrix = torch.stack((torch.stack((decay_u, zero), -1), torch.stack((transfer, decay_s), -1)), -2)
        alpha = _letter_linear(marks, p.A, letters, p.alpha)
        trace = segmented_cfe_scan(matrix, torch.stack((alpha, zero), -1), segment, 'lower')
        slow = trace[..., 1]
        if self.arm in ('NS-base', 'ADD-wide'):
            jump = _letter_linear(marks, p.B, letters, p.beta)
        else:
            selectors = torch.as_tensor(letters, device=device)
            gate = 1 + torch.tanh((p.w[selectors] * marks).sum(-1))
            if self.arm == 'SYM-2':
                jump = symmetric_jumps(matrix, alpha, gate[:, None, None] * p.R[selectors],
                                       slow, segment, segmented_cfe_scan)
            else:
                jump = gate[:, None] * _letter_linear(slow, p.R, letters)
        v = segmented_cfe_scan(torch.exp(-lv * delta)[:, :, None, None], jump[:, :, None], segment, 'diagonal')[..., 0]
        ix = torch.as_tensor(np.maximum(indices, 0), device=device)
        u, s, v = [a[ix].masked_fill(~active[..., None], 0) for a in (trace[..., 0], slow, v)]
        elapsed = torch.as_tensor(np.stack(age), dtype=self.rms.dtype, device=device)[..., None]
        u, s, v = drift(u, s, v, elapsed, p)
        if self.arm == 'ADD-wide':
            v = v @ self.pooling
        return [slog(u), slog(s), slog(v), raw], active

    def forward(self, items):
        blocks, _ = self.blocks(items)
        x = torch.cat([b * self.gains[i] / self.rms[i] for i, b in enumerate(blocks)], dim=-1)
        return self.head(x.flatten(2))


def counts(model):
    count = lambda module: sum(p.numel() for p in module.parameters() if p.requires_grad)
    return dict(layer=count(model.core), total=count(model))


@torch.no_grad()
def initialize_rms(model, data):
    ids = data.fit[np.rint(np.linspace(0, len(data.fit) - 1, 32)).astype(int)]
    totals, used = np.zeros(4), np.zeros(4, dtype='i8')
    for sid in ids:
        blocks, active = model.blocks([scan_input(data.recording(sid), model.scales)])
        for i, block in enumerate(blocks):
            values = block[active]
            totals[i] += values.double().square().sum().item()
            used[i] += values.numel()
    rms = np.sqrt(totals / np.maximum(used, 1))
    rms = np.where(rms > 0, rms, 1.)
    model.rms.copy_(torch.as_tensor(rms, device=model.rms.device))
    return dict(fit_ids=ids.tolist(), rms=model.rms.tolist(), active_counts=used.tolist())


class EWS(Control):
    def __init__(self, seed):
        super().__init__('Full-TM',seed,SCALES)

    def blocks(self, items):
        p = self.core
        device = self.rms.device
        letters,marks,dt,starts,index,age,raw = zip(*items)
        offsets = np.cumsum([0]+[len(r) for r in letters[:-1]])
        ind = np.stack([np.where(i<0,-1,i+off) for i,off in zip(index,offsets)])
        active = torch.as_tensor(ind>=0,device=device)
        raw = torch.as_tensor(np.stack(raw),device=device)
        if not active.any():
            return [self.rms.new_zeros((*active.shape,w)) for w in (8,8,16)]+[raw],active
        letters = np.concatenate(letters)
        marks = torch.as_tensor(np.concatenate(marks),dtype=self.rms.dtype,device=device)
        delta = torch.as_tensor(np.concatenate(dt),dtype=self.rms.dtype,device=device)[:,None]
        segment = torch.as_tensor(np.concatenate(starts),device=device)
        lu,ls,lv=p.rates()
        du,ds=torch.exp(-lu*delta),torch.exp(-ls*delta)
        zero=torch.zeros_like(du)
        transfer=ls*p.rho*stable_phi(ls,lu,delta)
        matrix=torch.stack((torch.stack((du,zero),-1),torch.stack((transfer,ds),-1)),-2)
        alpha=_letter_linear(marks,p.A,letters,p.alpha)
        trace=segmented_cfe_scan(matrix,torch.stack((alpha,zero),-1),segment,'lower')
        fast,slow=trace.unbind(-1)
        pre=fast-alpha
        gate=1+torch.tanh((p.w[torch.as_tensor(letters,device=device)]*marks).sum(-1))
        jump=gate[:,None]*_letter_linear(pre,p.R,letters)
        v=segmented_cfe_scan(torch.exp(-lv*delta)[:,:,None,None],jump[:,:,None],segment,'diagonal')[...,0]
        idx=torch.as_tensor(np.maximum(ind,0),device=device)
        state=[a[idx].masked_fill(~active[...,None],0) for a in (fast,slow,v)]
        elapsed=torch.as_tensor(np.stack(age),dtype=self.rms.dtype,device=device)[...,None]
        blocks=drift(*state,elapsed,p)
        return [*(slog(b) for b in blocks),raw],active


def model_for(arm,seed):
    return EWS(seed) if arm=='EWS-2' else Control(
        {'ADD':'NS-base','TM-Sym':'SYM-2','TM-Dir':'Full-TM'}[arm],seed,SCALES)
