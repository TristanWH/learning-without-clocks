"""Mount and validate release assets by path, byte count and SHA-256."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from preregistration.two_phase_scorer import digest


def matches(path, spec):
    return path.is_file() and path.stat().st_size==spec['bytes'] and digest(path)==spec['sha256']


def mount_archives(manifest, asset_dir, root, datasets):
    for dataset in sorted(datasets):
        bundle=manifest['bundles'][dataset]
        for spec in bundle.get('parts',[bundle]):
            archive=asset_dir/spec['file']
            if not matches(archive,spec):
                raise ValueError(f'Missing or invalid ZIP {archive.name}')
            known={a['path']:a for a in manifest['files'] if a['dataset']==dataset}
            with ZipFile(archive) as zipped:
                for entry in zipped.infolist():
                    if entry.filename=='MANIFEST.json':
                        continue
                    metadata=known.get(entry.filename)
                    if metadata is None or entry.file_size!=metadata['bytes']:
                        raise ValueError(f'Unexpected member in {archive.name}')
                    target=(root/entry.filename).resolve()
                    if not target.is_relative_to(root):
                        raise ValueError(f'Invalid checkpoint destination {entry.filename}')
                    if target.exists():
                        if not matches(target,metadata):
                            raise ValueError(f'Existing checkpoint differs: {entry.filename}')
                        continue
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with NamedTemporaryFile(dir=target.parent,delete=False) as stream:
                        staging=Path(stream.name)
                        try:
                            with zipped.open(entry) as source:
                                shutil.copyfileobj(source,stream)
                            stream.close()
                            if not matches(staging,metadata):
                                raise ValueError(f'Checkpoint SHA-256 differs: {entry.filename}')
                            # An exclusive hard link refuses to overwrite a concurrently mounted file.
                            os.link(staging,target)
                        finally:
                            stream.close()
                            staging.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    p.add_argument('--asset-dir',type=Path,help='Directory containing the downloaded release ZIPs')
    p.add_argument('--dataset')
    a=p.parse_args()
    m=Path(__file__).resolve().parents[1]/'checkpoints'/'CHECKPOINT_MANIFEST.json'
    manifest=json.loads(m.read_text(encoding='utf8'))
    assets=[r for r in manifest['files'] if a.dataset is None or a.dataset==r['dataset']]
    r=a.checkpoint_root.resolve()
    if not assets:p.error('this release contains no assets for the requested dataset')
    if a.asset_dir:
        mount_archives(manifest,a.asset_dir,r,{spec['dataset'] for spec in assets})
    failed=[]
    for v in assets:
        q=(r/v['path']).resolve()
        if not (q.is_relative_to(r) and matches(q,v)):
            failed.append(v['path'])
    print(json.dumps(dict(checked=len(assets),failed=failed),indent=2))
    return 1 if failed else 0


if __name__=='__main__':sys.exit(main())
