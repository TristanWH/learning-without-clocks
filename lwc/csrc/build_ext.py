"""Compile and load source-matched shared libraries without writing into the package."""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile


KERNELS={
    'speech_semigroup':(),
    'speech_split_gate':('-DBANDS=48',),
    'vision_split_gate':(),
    'gesture_winding_tm3':(),
    'inertial_3d_semigroup':(),
}


def load_kernel(name):
    """Build one named C kernel with strict arithmetic and return its ctypes handle."""
    if name not in KERNELS:raise ValueError(f'unknown kernel: {name}')
    root=Path(__file__).resolve().parent
    source=root/f'{name}.c'
    compiler=shlex.split(os.getenv('CC','gcc'))
    flags=['-O3','-fno-fast-math','-ffp-contract=off','-std=c11',*KERNELS[name]]
    version=subprocess.check_output([*compiler,'--version'])
    h=hashlib.sha256(version+platform.platform().encode()+repr(flags).encode())
    for path in sorted(root.iterdir()):
        if path.suffix in {'.c','.h'}:h.update(path.read_bytes())
    cache=Path(os.getenv('LWC_C_CACHE',Path(tempfile.gettempdir())/'lwc-c-kernels'))
    cache.mkdir(parents=True,exist_ok=True)
    ext='.dll' if sys.platform=='win32' else '.dylib' if sys.platform=='darwin' else '.so'
    out=cache/(name+'-'+h.hexdigest()[:20]+ext)
    if not out.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            target=Path(directory)/out.name
            link=['-dynamiclib'] if sys.platform=='darwin' else ['-shared']
            if sys.platform!='win32':link+=['-fPIC']
            subprocess.run([*compiler,*flags,*link,str(source),'-o',str(target),'-lm'],check=True)
            if not out.is_file():target.replace(out)
    return ctypes.CDLL(str(out))
