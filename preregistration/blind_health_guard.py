"""Label-free validation of physical event streams and model outputs."""
import numpy as np


def validate_streams(times,channels,expected_count,n_channels,count_interval=None):
    """Check numeric units, chronological order, channel ranges and recorded counts."""
    if len(times)!=expected_count or len(channels)!=expected_count:
        raise ValueError('input denominator mismatch')
    counts=[]
    for t,x in zip(times,channels):
        t,x=np.asarray(t),np.asarray(x)
        if t.ndim!=1 or x.shape!=t.shape or not np.isfinite(t).all():
            raise ValueError('invalid physical stream')
        if np.any(t<0) or np.any(np.diff(t)<0) or np.any((x<0)|(x>=n_channels)):
            raise ValueError('time or channel range mismatch')
        counts.append(len(t))
    if count_interval and not count_interval[0]<=np.median(counts)<=count_interval[1]:
        raise ValueError('median event count outside frozen envelope')
    return dict(n=len(counts),median_count=float(np.median(counts)))


def validate_logits(logits,features=None,max_fully_zero_fraction=.02):
    """Require finite outputs and reject a class-collapsed evaluation panel."""
    z=np.asarray(logits)
    if z.ndim!=2 or not len(z) or not np.isfinite(z).all():raise ValueError('nonfinite or malformed logits')
    if len(z)>1 and np.unique(z.argmax(1)).size<2:raise ValueError('single-class outputs')
    if features is not None:
        x=np.asarray(features).reshape(len(z),-1)
        if not np.isfinite(x).all() or np.mean(np.all(x==0,axis=1))>max_fully_zero_fraction:
            raise ValueError('input feature probe failed')
    return dict(n=len(z),predicted_classes=int(np.unique(z.argmax(1)).size))
