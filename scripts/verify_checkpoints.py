"""Validate embedded release assets by path, byte count and SHA-256."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preregistration.two_phase_scorer import digest


def matches(path, spec):
    return path.is_file() and path.stat().st_size==spec['bytes'] and digest(path)==spec['sha256']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    p.add_argument('--dataset')
    a=p.parse_args()
    m=Path(__file__).resolve().parents[1]/'checkpoints'/'CHECKPOINT_MANIFEST.json'
    manifest=json.loads(m.read_text(encoding='utf8'))
    assets=[r for r in manifest['files'] if a.dataset is None or a.dataset==r['dataset']]
    r=a.checkpoint_root.resolve()
    if not assets:p.error('this release contains no assets for the requested dataset')
    failed=[]
    for v in assets:
        q=(r/v['path']).resolve()
        if not (q.is_relative_to(r) and matches(q,v)):
            failed.append(v['path'])
    print(json.dumps(dict(checked=len(assets),failed=failed),indent=2))
    return 1 if failed else 0


if __name__=='__main__':sys.exit(main())
