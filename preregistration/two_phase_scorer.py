"""Bind label-free prediction files before independently joining evaluation labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    """Compute a streaming SHA-256 digest."""
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def freeze(predictions,release,lock):
    """Write a new prediction lock after checking IDs and finite logits."""
    with np.load(predictions,allow_pickle=False) as data:
        ids=data['ids']
        if ids.ndim!=1 or len(set(ids.tolist()))!=len(ids) or not len(ids):raise ValueError('duplicate or missing IDs')
        keys=[k for k in data.files if k!='ids']
        if not keys or any(k in {'y','target','labels','truth'} for k in keys):
            raise ValueError('prediction files may contain only IDs and model outputs')
        for k in keys:
            z=data[k]
            if z.ndim not in (2,3) or z.shape[0]!=len(ids) or not np.isfinite(z).all():
                raise ValueError('invalid prediction array')
    result=dict(n=len(ids),arms=keys,prediction_sha256=digest(predictions),release_sha256=digest(release))
    with open(lock,'x',encoding='utf8') as f:json.dump(result,f,indent=2)
    return result


def paired(ok,ref,groups=None):
    """Report a paired effect with its deterministic 10,000-draw interval."""
    ok,ref=np.asarray(ok,dtype=bool),np.asarray(ref,dtype=bool)
    if ok.shape!=ref.shape or ok.ndim!=1 or not len(ok):raise ValueError('invalid paired outcomes')
    delta=ok.astype(np.int8)-ref
    counts=np.bincount(delta+1,minlength=3)
    if groups is None:
        effect=delta.mean()*100
        interval=count_interval(counts)
        n=len(delta)
    else:
        u=np.array([delta[groups==g].mean() for g in np.unique(groups)])
        n=len(u)
        effect=u.mean()*100
        interval=cluster_interval(u)
    return dict(n=len(delta),units=n,rescued=int(counts[2]),spoiled=int(counts[0]),
                net=int(delta.sum()),effect_pp=float(effect),ci95_pp=interval)


def count_interval(counts,seed=42630):
    """Exact resampling distribution for an IID paired accuracy difference."""
    counts=np.asarray(counts)
    n=int(counts.sum())
    z=np.random.default_rng(seed).multinomial(n,counts/n,10000)
    return (np.quantile((z[:,2]-z[:,0])/n,[.025,.975])*100).tolist()


def cluster_interval(values,seed=42630):
    """Percentile interval resampling equal-weight clusters."""
    u=np.asarray(values,dtype=np.float64)
    if len(u)<2:raise ValueError('a cluster interval requires multiple clusters')
    rng=np.random.default_rng(seed)
    b=np.concatenate([rng.choice(u,(100,len(u))).mean(1) for _ in range(100)])
    return (np.quantile(b,[.025,.975])*100).tolist()


def score(predictions,release,lock,labels):
    """Score only after validating both lock hashes. Label rows may arrive in any order."""
    q=json.loads(Path(lock).read_text(encoding='utf8'))
    if digest(predictions)!=q['prediction_sha256'] or digest(release)!=q['release_sha256']:
        raise ValueError('prediction or release changed after lock')
    with np.load(predictions,allow_pickle=False) as d,np.load(labels,allow_pickle=False) as y:
        if len(set(y['ids']))!=len(y['ids']) or set(y['ids'])!=set(d['ids']) or q['n']!=len(d['ids']):
            raise ValueError('label and prediction IDs do not match')
        lookup={k:i for i,k in enumerate(y['ids'])}
        indices=[lookup[i] for i in d['ids']]
        label=y['labels'][indices]
        group=y['group'][indices] if 'group' in y else None
        values={}
        for k in q['arms']:
            z=d[k]
            values[k]=(z.mean(1) if z.ndim==3 else z).argmax(1)==label
    ref=q['arms'][0]
    return dict(n=len(label),correct={k:int(v.sum()) for k,v in values.items()},
                pairs={k:paired(v,values[ref],group) for k,v in values.items() if k!=ref})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('lock','score'))
    for key in ('predictions','release','lock'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--labels',type=Path)
    a=p.parse_args()
    if a.phase=='score' and a.labels is None:p.error('--labels is required for scoring')
    out=freeze(a.predictions,a.release,a.lock) if a.phase=='lock' else score(a.predictions,a.release,a.lock,a.labels)
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
