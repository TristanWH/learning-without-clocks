"""Sample-to-event encoders with interpolated physical crossing times."""
import numpy as np
from scipy.signal import butter,sosfilt


def send_on_delta(time,signal,threshold,initial=None):
    """Emit every crossed level with linear interpolation and signed polarity."""
    t=np.asarray(time,dtype=np.float64)
    y=np.asarray(signal,dtype=np.float64)
    if t.ndim!=1 or t.shape!=y.shape or threshold<=0 or not np.isfinite(threshold):
        raise ValueError('invalid encoder inputs')
    if not np.isfinite(t).all() or not np.isfinite(y).all() or np.any(np.diff(t)<=0):
        raise ValueError('sample times must be finite and strictly increasing')
    if not len(y):return np.empty(0),np.empty(0,dtype=np.int8)
    level=y[0] if initial is None else float(initial)
    if not np.isfinite(level) or abs(level-y[0])>=threshold:
        raise ValueError('initial level disagrees with first sample')
    step=0
    crossings=[]
    polarity=[]
    for j in range(1,len(y)):
        if y[j]==y[j-1]:continue
        sign=1 if y[j]>y[j-1] else -1
        while sign*(y[j]-(level+(step+sign)*threshold))>=0:
            step+=sign
            target=level+step*threshold
            frac=(target-y[j-1])/(y[j]-y[j-1])
            crossings.append(t[j-1]+np.clip(frac,0.,1.)*(t[j]-t[j-1]))
            polarity.append(sign)
    return np.asarray(crossings),np.asarray(polarity,dtype=np.int8)


def cochlear_filterbank(waveform,sample_rate,centers_hz,width_octaves=0.5):
    """Filter in bands specified by physical frequencies, independent of sample count."""
    if width_octaves<=0 or sample_rate<=0:raise ValueError('invalid filterbank limits')
    x=np.asarray(waveform,dtype=np.float64)
    filters=[]
    for fc in centers_hz:
        band=np.array([fc*2**(-width_octaves/2),fc*2**(width_octaves/2)])
        if not 0<band[0]<band[1]<sample_rate/2:raise ValueError('band is outside Nyquist limits')
        filters.append(sosfilt(butter(2,band,btype='bandpass',fs=sample_rate,output='sos'),x))
    return np.stack(filters)
