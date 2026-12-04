"""Unchanged measurement definitions from the four-way experiment."""
import numpy as np
import codec as c

def measure(x,y):
    error=x-y
    snr=10*np.log10(max(x@x,1e-30)/max(error@error,1e-30))
    n=(len(x)//c.N)*c.N
    frames=x[:n].reshape(-1,c.N); ef=error[:n].reshape(-1,c.N)
    energy=np.sum(frames**2,axis=1)
    active=energy>max(energy.max()*1e-6,1e-20)
    seg=10*np.log10(np.maximum(energy[active],1e-30)/np.maximum(np.sum(ef[active]**2,axis=1),1e-30))
    # Baseline allowances supply one identical diagnostic ruler for both models.
    cx,ce=c.analyze(x),c.analyze(error)
    ratios=[]
    for frame,err in zip(cx,ce):
        _,allow,_=c.masking(frame,'baseline')
        ratios.extend([float(err[a:b]@err[a:b]/allow[j]) for j,(a,b) in enumerate(c.BANDS)])
    ratio=np.array(ratios)
    return dict(snr_db=float(snr),segmental_snr_db=float(np.clip(seg,-10,40).mean()),
                nmr_db=float(10*np.log10(max(ratio.mean(),1e-30))),
                bands_above_mask_percent=float(100*np.mean(ratio>1)),
                rmse=float(np.sqrt(np.mean(error**2))),peak=float(np.max(np.abs(y))),
                samples_above_fullscale=int(np.count_nonzero(np.abs(y)>1)))

def onsets(x):
    """Fixed 5 ms energy-rise detector. Onset times have 5 ms block uncertainty."""
    hop=240; n=len(x)//hop
    energy=np.mean(x[:n*hop].reshape(n,hop)**2,axis=1)
    maximum=energy.max(initial=0)
    out=[]
    for i in range(4,n-4):
        if energy[i]>max(maximum*1e-3,1e-9) and energy[i]>8*max(energy[i-1],1e-10):
            if not out or i*hop-out[-1]>=2400: out.append(i*hop)
    return out

def attack_metrics(x,y,positions):
    err=(x-y)**2
    pre=[err[p-960:p] for p in positions if p>=960 and p+960<=len(x)]
    post=[err[p:p+960] for p in positions if p>=960 and p+960<=len(x)]
    db=lambda v:float(10*np.log10(max(float(np.mean(np.concatenate(v))),1e-30))) if v else None
    return dict(onset_count=len(pre),pre_attack_error_dbfs=db(pre),post_attack_error_dbfs=db(post))
