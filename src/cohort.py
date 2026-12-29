"""Uniform access to scored cohorts: returns pool trajectories, onset index, a fixed threshold grid and the step length."""
import os,numpy as np
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data')
CFG={'A':dict(step_h=1.,H=12,h=3,k=6),'B':dict(step_h=1.,H=12,h=3,k=6),'V':dict(step_h=1/60,H=15,h=2,k=10),'E':dict(step_h=1/12,H=12,h=1,k=6)}
_f={}
def feat(h):
    if h not in _f: z=np.load(os.path.join(D,f'feat_{h}.npz')); _f[h]=dict(off=z['off'],on=z['on'],V=z['V'] if 'V' in z.files else None)
    return _f[h]
def take(S,off,I):
    L=np.diff(off)[I]; return np.concatenate([S[off[i]:off[i+1]] for i in I]).astype(np.float64),np.r_[0,np.cumsum(L)]
def make_grid(S,off,e,H,h,m=400):
    """Thresholds from validation trajectories only: half spread over window maxima of event stays, half over all scores; first entry is -inf."""
    w=[S[off[i]:off[i+1]][max(0,e[i]-H):e[i]-h+1].max() for i in np.flatnonzero(e-h>=0)]
    g=np.unique(np.r_[np.quantile(w,np.linspace(0,1,m//2)),np.quantile(S,np.linspace(0,1,m//2))]); return np.r_[-np.inf,g]
def load(src,seed,model,dst=None,H=12,h=3,m=400):
    """Scores of the model trained on `src`, on the held-out pool of `dst` (default: same cohort)."""
    dst=dst or src; z=np.load(os.path.join(D,'scores',f'{src}_{seed}_{model}.npz')); f=feat(dst); S=z['s'+dst]; part=z['part'] if dst==src else np.full(len(f['on']),2)
    v=np.flatnonzero(z['part']==1); fs=feat(src); Sv,ov=take(z['s'+src],fs['off'],v); G=make_grid(Sv,ov,fs['on'][v],H,h,m)
    I=np.flatnonzero(part==2); Sp,op=take(S,f['off'],I); return Sp,op,f['on'][I].astype(np.int64),G,I
