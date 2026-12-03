"""Dataset entry points for frozen evidence, locked scoring and a reference fit."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from preregistration.two_phase_scorer import score


def entry(dataset):
    """Dispatch a benchmark by its public dataset key."""
    p=argparse.ArgumentParser(description=f'{dataset} reproducibility entry point')
    p.add_argument('mode',choices=('evidence','score','train'),default='evidence',nargs='?')
    p.add_argument('--data-root',type=Path,default=Path(os.getenv('LWC_DATA_ROOT','data')))
    p.add_argument('--checkpoint-root',type=Path,default=Path('checkpoints'))
    p.add_argument('--seed',type=int,default=23)
    a=p.parse_args()
    if a.mode=='evidence':
        root=Path(__file__).resolve().parents[1]/'preregistration'/'manifests'
        q=json.loads((root/'results.json').read_text(encoding='utf8'))
        out={**q['datasets'][dataset],'evaluation':q['details'].get(dataset,{})}
    elif a.mode=='score':
        data=a.data_root/dataset
        model=a.checkpoint_root/dataset
        out=score(data/'predictions.npz',model/'RELEASE.json',model/'PREDICTION_LOCK.json',data/'labels.npz')
    else:
        data=a.data_root/dataset
        with np.load(data/'fit_features.npz',allow_pickle=False) as d:
            x,y=d['x'],d['labels']
        with np.load(data/'dev_features.npz',allow_pickle=False) as d:
            u,v=d['x'],d['labels']
        scaler=StandardScaler().fit(x)
        head=RidgeClassifier(alpha=1.,random_state=a.seed).fit(scaler.transform(x),y)
        model=a.checkpoint_root/dataset
        model.mkdir(parents=True,exist_ok=True)
        with (model/'reference_ridge.npz').open('xb') as f:
            np.savez(f,mean=scaler.mean_,scale=scaler.scale_,coef=head.coef_,bias=head.intercept_,classes=head.classes_)
        out=dict(n=len(v),correct=int(np.sum(head.predict(scaler.transform(u))==v)),
                 method='reference head on prepared features',seed=a.seed)
    print(json.dumps(out,indent=2,ensure_ascii=False))
