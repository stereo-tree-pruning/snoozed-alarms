"""Randomised and exhaustive checks of every structural claim. Any counterexample raises."""
import sys,os,itertools,numpy as np
sys.path.insert(0,os.path.dirname(__file__))
from core import *
rng=np.random.default_rng(0)
def min_cover(E,k):
    c=0; r=-1
    for t in sorted(E):
        if t>r: c+=1; r=t+k
    return c
def brute_cover(E,T,k):
    for c in range(T+1):
        for A in itertools.combinations(range(T),c):
            if all(any(0<=t-a<=k for a in A) for t in E): return c
nm=0; tight=0; tot=0; phase=0
for it in range(60000):
    T=int(rng.integers(3,22)); k=int(rng.integers(0,9)); H=int(rng.integers(1,12)); h=int(rng.integers(0,H+1)); e=int(rng.integers(h,T+h)); lv=int(rng.integers(2,7))
    s=rng.integers(0,lv,T).astype(float); G=np.arange(0,lv).astype(float); off=np.array([0,T]); E=np.array([e])
    m,c,q,l=eval_snooze(s,off,E,G,k,H,h); m=m[0].astype(int); c=c[0]; env=envelope(m)
    st=eval_window(s,off,E,G,H,h,0)[0].astype(int); W=H-h+1
    assert (np.diff(c)<=0).all()                                                   # alarm count is monotone
    if it<3000 and T<=10: assert all(c[j]==brute_cover(np.flatnonzero(s>=G[j]),T,k) for j in range(lv))  # count = optimal interval cover
    assert (st<=m).all()                                                            # stateless miss is a lower bound
    if k<W:
        sh=eval_window(s,off,E,G,H,h,k)[0].astype(int); assert (env<=sh).all(), (s,k,H,h,e)              # envelope <= shrunken window
        if e<=T-1+h: assert sh[0]==0                                                # lowest threshold is always feasible
        tight+=(env==sh).all(); tot+=1
    nm+=(np.diff(m)<0).any()
    a={j:set(np.flatnonzero(snooze_alarms(s,G[j],k))) for j in range(lv)}
    for j in range(lv):
        assert all(any(t-k<=u<=t for u in a[j]) for t in np.flatnonzero(s>=G[j]))   # k-coverage
        assert all(y-x>k for x,y in zip(sorted(a[j]),sorted(a[j])[1:]))              # spacing
    em,ec,_=eval_escalate(s,off,E,G,k,H,h); em=em[0].astype(int); ec=ec[0]
    assert (np.diff(em)>=0).all() and (np.diff(ec)<=0).all()                        # escalation policy is monotone
    assert (ec<=(lv-np.arange(lv))*c).all()                                          # its count is at most (#tiers >= lambda) x hard snooze
print('random checks passed; non-monotone trajectories: %.1f%%; envelope equals shrunken window in %.1f%% of k<W cases'%(100*nm/60000,100*tight/tot))
# universality: every 0/1 pattern over m thresholds is realised, for every k>=1
def realise(b,k,W):
    m=len(b); levels=[]; cur=b[m-1]
    t0=200; s=np.full(400,-1.); s[t0]=m      # spike at first step of the window, above all thresholds
    flips=[]; state=0
    for j in range(m-1,-1,-1):
        if b[j]!=state: flips.append(j); state=b[j]
    v=[t0]
    for i,j in enumerate(flips):
        nv=v[-1]-1 if i==0 else v[-2]-k-1      # suppress the previous spike, but not the one before it
        assert v[-1]-k<=nv<=v[-1]-1; s[nv]=j; v.append(nv)
    return s,t0
for k in (1,2,3,5,8):
    for m in (1,3,6,8):
        for b in itertools.product((0,1),repeat=m):
            W=k+3; s,t0=realise(b,k,W); H=W+1; h=2; e=t0+H; G=np.arange(m).astype(float)
            got=eval_snooze(s,np.array([0,len(s)]),np.array([e]),G,k,H,h)[0][0]; assert tuple(got)==b,(b,got,k)
print('universality checked for all patterns up to 8 thresholds')
# persistent-score floor 1-W/(k+1)
for k,W in [(3,2),(7,4),(11,10),(23,13),(5,6)]:
    H=W-1; T=600; ph=np.arange(k+1); hits=0; tot=0
    A=np.arange(0,T,k+1)
    for e in range(200,200+10*(k+1)): hits+=any(e-H<=a<=e for a in A); tot+=1
    assert abs(1-hits/tot-max(0,1-W/(k+1)))<1e-9
print('persistent-score floor checked')
# Fixed-sequence LTT with exact p-values never picks a lower threshold than the Clopper-Pearson rule on the envelope (L <= envelope).
_r=np.random.default_rng(5); _n=0
for _ in range(4000):
    _L=(_r.random((_r.integers(20,200),30))<np.linspace(0,.4,30)*_r.random()).astype(np.uint8); _L[:,0]=0
    for _a in (.05,.1,.2): assert ltt_seq(_L,_a,.1)>=rcps(envelope(_L),_a,.1); _n+=1
print('LTT-sequential dominates the envelope PAC rule in',_n,'cases')
