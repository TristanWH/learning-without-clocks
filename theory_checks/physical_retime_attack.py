"""Model-agnostic physical-time retiming sweeps for an event-stream score."""
import numpy as np


def retime(timestamps_us,delta_us,epsilon_us,*,sparse=None,end_us=None):
    """Return sorted perturbed times and the permutation into the original stream."""
    t=np.asarray(timestamps_us,dtype=np.int64)
    d=np.asarray(delta_us,dtype=np.int64)
    if t.ndim!=1 or t.shape!=d.shape or not len(t) or epsilon_us<0:
        raise ValueError('misaligned event offsets')
    if np.any(np.abs(d)>epsilon_us) or (sparse is not None and np.count_nonzero(d)>sparse):
        raise ValueError('perturbation exceeds its physical budget')
    q=np.maximum(0,t+d)
    if end_us is not None:q=np.minimum(q,end_us)
    order=np.argsort(q,kind='stable')
    return q[order],order


def empirical_envelope(timestamps_us,channels,loss,budgets,trials=64,seed=23,end_us=None):
    """Estimate worst observed loss under each dense or sparse budget."""
    t=np.asarray(timestamps_us,dtype=np.int64)
    x=np.asarray(channels)
    if len(t)!=len(x) or trials<1:raise ValueError('invalid attack panel')
    rng=np.random.default_rng(seed)
    clean=float(loss(t,x))
    reports=[]
    for epsilon,k in budgets:
        best=clean
        for _ in range(trials):
            d=np.zeros_like(t)
            ids=np.arange(len(t)) if k is None else rng.choice(len(t),size=k,replace=False)
            d[ids]=rng.integers(-epsilon,epsilon+1,size=len(ids))
            q,ix=retime(t,d,epsilon,sparse=k,end_us=end_us)
            best=max(best,float(loss(q,x[ix])))
        reports.append(dict(epsilon_us=epsilon,sparse=k,clean_loss=clean,worst_observed_loss=best))
    return reports
