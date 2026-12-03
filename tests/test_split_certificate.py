import ctypes

import numpy as np
import pytest

from lwc.csrc.build_ext import KERNELS,load_kernel
from systems.benchmark_split_kernel import benchmark,can_skip


@pytest.mark.parametrize('name',list(KERNELS))
def test_strict_native_build(name):
    assert load_kernel(name)._handle


def test_native_vision_split_top1():
    lib=load_kernel('vision_split_gate')
    scan=lib.gesture_scan_stage1_fast
    t=np.array([0,100,1000,1200],dtype='i8')
    x=np.array([[10,10,0],[30,30,1],[13,14,0],[25,30,0]],dtype='u1')
    counts=np.zeros(2048,dtype='i4')
    state=np.zeros(6*8*1024,dtype='f8')
    args=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,
          ctypes.c_void_p,ctypes.c_void_p]
    scan.argtypes=args
    assert scan(t.ctypes.data,x.ctypes.data,len(t),0,1500,counts.ctypes.data,state.ctypes.data)==0
    assert counts.sum()==4 and np.isfinite(state).all()
    rows=np.random.default_rng(42).normal(size=(150,2,7))
    assert benchmark(rows,lambda x:x[0],lambda x:.3*np.tanh(x[1]),.3)['flips']==0
    assert not can_skip(np.array([0.,0.]),0.)
