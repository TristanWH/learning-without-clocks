"""Independent FP64 checks for the core algebra and interpolated encoding."""
import json
import math

import numpy as np
from scipy.integrate import quad
import torch

from lwc import AdditiveNS, CFELayer, ExactCompensatorTPP, RobustStacking, TMk
from lwc.drift import associative_scan, flow, phi
from lwc.encoders import send_on_delta


def inv_checks():
    torch.manual_seed(23)
    t=torch.tensor([1,1,500,1300,1300,1300,3000,5000,9000,9000])
    c=torch.tensor([0,2,1,3,0,2,0,1,2,1])
    marks=torch.linspace(.1,1,len(t),dtype=torch.float64)
    ix=torch.tensor([1,0,2,5,3,4,6,7,9,8])
    ans={}
    for model in (CFELayer(4),TMk(4,order=3),AdditiveNS(4)):
        model=model.double()
        want=model(t,c,marks,end_us=15000)
        packet=model.scan_packets([(t[:4],c[:4],marks[:4]),(t[4:8],c[4:8],marks[4:8]),
                                   (t[8:],c[8:],marks[8:])],end_us=15000)
        tie=model(t[ix],c[ix],marks[ix],end_us=15000)
        assert torch.equal(want,packet) and torch.equal(want,tie)
        state=model(t,c,marks,end_us=int(t[-1]))
        for n in (1,4,16,64):
            for stamp in np.linspace(0,6000,n):model.advance(state,float(stamp))
            assert torch.equal(want,model.advance(state,6000))
        ans[type(model).__name__]=dict(packet_max_abs=0.,tie_max_abs=0.,query_max_abs=0.)
    stack=RobustStacking(CFELayer(4),CFELayer(4)).double()
    assert torch.equal(stack(t,c,marks,end_us=15000),stack(t[ix],c[ix],marks[ix],end_us=15000))
    ans['RobustStacking']={'tie_max_abs':0.}
    return ans


def drift_checks():
    rates=torch.tensor([.8,.800000001,1.7],dtype=torch.float64)
    u,s,v=torch.tensor([.9,.4,.2],dtype=torch.float64)
    for a,b,d in ((.8,.8,.1),(.8,.8000001,.3),(.8,1.3,2.),(1.3,.8,2.)):
        oracle=quad(lambda q:math.exp(-a*q-b*(d-q)),0,d,epsabs=1e-13)[0]
        assert abs(float(phi(rates.new_tensor(a),rates.new_tensor(b),d))-oracle)<2e-15
    first=flow(u,s,v,rates,.21)
    both=torch.stack(flow(*first,rates,.37))
    merged=torch.stack(flow(u,s,v,rates,.58))
    err=float((both-merged).abs().max())
    assert err<2e-15
    rng=torch.Generator().manual_seed(24)
    matrices=torch.randn(17,3,3,dtype=torch.float64,generator=rng)*.2
    offsets=torch.randn(17,3,dtype=torch.float64,generator=rng)
    _,z=associative_scan(matrices,offsets)
    state=torch.zeros(3,dtype=torch.float64)
    for matrix,offset,ref in zip(matrices,offsets,z):
        state=matrix@state+offset
        assert torch.max((state-ref).abs())<2e-15
    return dict(closed_drift_max_abs=err)


def crossing_and_fiber():
    torch.manual_seed(25)
    c=CFELayer(2,width=1).double()
    n=AdditiveNS(2,width=1).double()
    n.load_state_dict(c.state_dict())
    def gap(d):
        forward=c([1000.,1000.+d],[0,1],end_us=20000)
        reverse=c([1000.,1000.+d],[1,0],end_us=20000)
        return float((forward-reverse).norm())
    scale=gap(10)/gap(5)
    assert 1.95<scale<2.05
    stamps=1000*torch.arange(1,11)
    site=torch.tensor([0,1]*5)
    e=torch.eye(len(site),dtype=torch.float64)
    basis=torch.stack([n(stamps,site,mark,end_us=20000).flatten() for mark in e],1)
    null=torch.linalg.svd(basis,full_matrices=True).Vh[-1]
    one=e.new_ones(len(site))
    same=(n(stamps,site,one,end_us=20000)-n(stamps,site,one+null,end_us=20000)).norm()
    different=(c(stamps,site,one,end_us=20000)-c(stamps,site,one+null,end_us=20000)).norm()
    assert same<1e-12 and different>1e-7
    return dict(crossing_ratio=scale,additive_fiber_error=float(same),cfe_separation=float(different))


def encoder_and_tpp():
    errors=[]
    for n in (33,65,129,257):
        t=np.linspace(0,1,n)
        crossings,_=send_on_delta(t,t*t,.3)
        errors.append(float(np.max(np.abs(crossings-np.sqrt([.3,.6,.9])))))
    slopes=np.log2(np.asarray(errors[:-1])/errors[1:])
    # Sub-grid crossing phase can change on refinement; use a fixed fractional phase.
    phase_errors=[]
    q=np.sqrt(.3)
    for n in (16,32,64,128):
        h=1/n
        t=np.r_[0.,q-.4*h,q+.6*h,1.]
        crossing,_=send_on_delta(t,t*t,.3)
        phase_errors.append(abs(crossing[0]-q))
    order=float(np.log2(phase_errors[-2]/phase_errors[-1]))
    assert 1.98<order<2.02
    torch.manual_seed(26)
    model=ExactCompensatorTPP(3,2,[.2,.8],rank=2).double()
    state=torch.randn(1,2,2,dtype=torch.float64)
    err=0.
    for end in (0.,1e-7,.1,2.,30.):
        _,area=model(state,[end])
        target=quad(lambda t:float(model(state,[t])[0].sum()),0,end,epsabs=1e-12)[0]
        err=max(err,abs(float(area)-target))
    assert err<1e-13
    return dict(interpolation_order=order,tpp_integral_max_abs=err)


def main():
    with torch.inference_mode():
        out={**inv_checks(),**drift_checks(),**crossing_and_fiber(),**encoder_and_tpp()}
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
