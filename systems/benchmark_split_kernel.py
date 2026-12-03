"""Batch-one CPU timing for certified two-stage classification."""
import argparse
import json
import os
from time import perf_counter_ns

import numpy as np


def can_skip(first,bound):
    """Certify top-1 for every admissible residual in a coordinatewise box."""
    z=np.asarray(first,dtype=np.float64)
    r=np.broadcast_to(bound,z.shape)
    if z.ndim!=1 or len(z)<2 or not np.isfinite(z).all() or not np.isfinite(r).all() or (r<0).any():
        raise ValueError('invalid logits or residual bounds')
    winner=z.argmax()
    return bool(z[winner]-r[winner]>np.max((z+r)[np.arange(len(z))!=winner]))


def predict(first,bound,refine):
    """Return a label and whether its expensive residual was skipped."""
    if can_skip(first,bound):return int(np.argmax(first)),True
    return int(np.argmax(first+refine())),False


def benchmark(rows,first_stage,second_stage,bound):
    """Compare matched full and certified execution, including both stages."""
    full,gated=[],[]
    skips=flips=0
    for i,row in enumerate(rows):
        def run_full():
            start=perf_counter_ns()
            z=first_stage(row)
            tail=second_stage(row)
            assert (np.abs(tail)<=bound).all()
            result=(z+tail).argmax()
            full.append((perf_counter_ns()-start)*1e-6)
            return result
        def run_gate():
            start=perf_counter_ns()
            p,skip=predict(first_stage(row),bound,lambda:second_stage(row))
            gated.append((perf_counter_ns()-start)*1e-6)
            return p,skip
        if i%2:
            p,skip=run_gate()
            q=run_full()
        else:
            q=run_full()
            p,skip=run_gate()
        skips+=skip
        flips+=p!=q
    if not full:raise ValueError('no examples')
    def summary(values):
        return dict(mean=float(np.mean(values)),p50=float(np.percentile(values,50)),
                    p80=float(np.percentile(values,80)),p95=float(np.percentile(values,95)))
    return dict(n=len(full),skips=int(skips),flips=int(flips),always_ms=summary(full),
                gated_ms=summary(gated),total_speedup=float(np.sum(full)/np.sum(gated)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--examples',type=int,default=200)
    args=p.parse_args()
    os.environ['OMP_NUM_THREADS']='1'
    rng=np.random.default_rng(23)
    rows=rng.normal(size=(args.examples,2,5))
    ans=benchmark(rows,lambda x:x[0],lambda x:np.tanh(x[1])*.2,.2)
    assert ans['flips']==0
    print(json.dumps(dict(panel='synthetic certificate demo',**ans),indent=2))


if __name__=='__main__':main()
