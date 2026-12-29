"""Independent re-implementation of the main numbers (no import from core.py): plain loops from the written definitions.
Compares losses, alarm counts and the certified thresholds with core.py on real sepsis stays."""
import os,sys,numpy as np
H0=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H0); import cohort as C, core
def alarms(s,lam,k):
    out=[]
    for t in range(len(s)):
        if s[t]>=lam and (not out or t-out[-1]>k): out.append(t)
    return out
bad=0; tot=0
for coh in 'AB':
    H,h,k=12,3,6; S,off,e,G,_=C.load(coh,0,'gbm',H=H,h=h); rng=np.random.default_rng(0); ev=np.flatnonzero(e-h>=0); fr=np.flatnonzero(e<0); I=np.r_[rng.choice(ev,120,False),rng.choice(fr,120,False)]; J=rng.choice(len(G),40,False); J=np.sort(np.r_[0,J])
    m,c,ti,_=core.eval_snooze(S,off,e,G,k,H,h)
    for i in I:
        s=S[off[i]:off[i+1]]
        for j in J:
            a=alarms(s,G[j],k); tot+=1; bad+=len(a)!=c[i,j]
            if e[i]>=0: miss=not any(max(0,e[i]-H)<=t<=e[i]-h for t in a); bad+=miss!=bool(m[i,j])
    # certificate from the definition: running maximum, corrected mean, largest feasible threshold
    p=rng.permutation(len(ev)); cal=ev[p[:len(p)//2]]; te=ev[p[len(p)//2:]]; best=-1
    env=[[max(m[i,:j+1]) for j in range(len(G))] for i in cal]
    for j in range(len(G)):
        if (sum(r[j] for r in env)+1)/(len(cal)+1)<=.1: best=j
    jc=core.crc(core.envelope(m[cal]),.1); print(coh,'threshold index',best,jc,'test miss',m[te,best].mean().round(4),'alarms/day',round(c[:,best].sum()/(len(S)/24),3)); bad+=best!=jc
    # onset definition: first positive label row + 6 h, straight from the raw files
    z=np.load(os.path.join(C.D,f'pn_{coh}.npz')); f=np.load(os.path.join(C.D,f'feat_{coh}.npz')); q=rng.choice(np.flatnonzero(f['on']>=0),25,False)
    for i in q:
        r=int(f['stay'][i]); name=str(z['ids'][r]); L=open(os.path.join(C.D,f'raw_{coh}',name+'.psv')).read().split('\n')[1:]; lab=[int(float(x.split('|')[-1])) for x in L if x]; hrs=[int(float(x.split('|')[39])) for x in L if x]
        first=lab.index(1); skipped=len(lab)-(f['off'][i+1]-f['off'][i]); tot+=1
        if f['on'][i]!=first+6: bad+=1; print('onset differs',name,f['on'][i],first+6,'rows',len(lab),'kept',f['off'][i+1]-f['off'][i])
print('comparisons',tot,'mismatches',bad)
