"""Miss floor for k>=W under the conditions of Theorem 10 (onset uniform on M(k+1) steps), for scores that ignore the onset (drift 0)
and scores that rise before it (drift 2, 6). The threshold is picked on one half of the trajectories and its miss is read on the other half."""
import sys,os,csv,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results'); rng=np.random.default_rng(1); N=12000; M=4; h=3
with open(f'{R}/synth_floor.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow('drift W k miss se floor'.split())
    for k in range(0,25):
        L=16; T=L+M*(k+1); e=rng.integers(L,T,N); base=np.zeros((N,T)); base[:,0]=rng.normal(size=N); r=.9
        for t in range(1,T): base[:,t]=r*base[:,t-1]+np.sqrt(1-r*r)*rng.normal(size=N)
        off=np.arange(N+1)*T
        for d in (0,2,6):
            S=(base+d*np.clip(1-(e[:,None]-np.arange(T))/18,0,1)).ravel(); G=np.r_[-np.inf,np.quantile(S,np.linspace(0,.995,40))]
            for W in (4,7,10,13):
                m=eval_snooze(S,off,e,G,k,W-1+h,h)[0]; j=m[:N//2].mean(0).argmin(); v=m[N//2:,j]; w.writerow([d,W,k,v.mean(),v.std()/len(v)**.5,max(0,1-W/(k+1))])
