"""Rebuild the benchmark table and retained paired intervals without sensor data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from preregistration.two_phase_scorer import count_interval


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]/'preregistration'/'manifests'
    data=json.loads((root/'results.json').read_text(encoding='utf8'))
    panel=data['datasets']
    assert len(panel)==14
    for pair in data['iid_comparisons']:
        n,plus,minus=pair['n'],pair['rescued'],pair['spoiled']
        assert plus-minus==pair['net']
        ci=count_interval([minus,n-plus-minus,plus])
        np.testing.assert_allclose(ci,pair['ci95_pp'],atol=1e-10,rtol=0.)
    for pair in data['subject_macro_f1_comparisons']:
        d=np.asarray(pair['differences'])
        g=np.random.default_rng(42630).integers(len(d),size=(10000,len(d)))
        ci=np.quantile(d[g].mean(1),[.025,.975])*100
        np.testing.assert_allclose(ci,pair['ci95_pp'],atol=1e-10,rtol=0.)
    rows=[[r['name'],r['protocol'],r['result'],r['reference']] for r in panel.values()]
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('w',encoding='utf8',newline='') as f:
            out=csv.writer(f);out.writerow(['Dataset','Protocol','Result','Reference']);out.writerows(rows)
    for row in rows:print(' | '.join(row))
    print(f"Verified {len(data['iid_comparisons'])+len(data['subject_macro_f1_comparisons'])} released paired intervals.")


if __name__=='__main__':main()
