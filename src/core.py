"""Snoozed alarm policies and their certificates.

Notation: scores s_0..s_{T-1}; onset step e (-1 = event-free); useful window I=[max(0,e-H), e-h]; hard snooze k:
after an alarm the next k steps are silent, so consecutive alarms are at least k+1 steps apart.
All losses are evaluated on a threshold grid G sorted in increasing order that is fixed before calibration.
"""
import numpy as np
from numba import njit, prange
from scipy.stats import beta, binom

@njit(cache=True)
def snooze_alarms(s,lam,k):
    a=np.zeros(len(s),np.bool_); nxt=0
    for t in range(len(s)):
        if t>=nxt and s[t]>=lam: a[t]=True; nxt=t+k+1
    return a

@njit(parallel=True,cache=True)
def eval_snooze(S,off,e,G,k,H,h):
    """miss[i,j], total alarms[i,j], alarms inside the useful window, first timely lead time (steps, -1 if none)."""
    N=len(off)-1; M=len(G)
    miss=np.zeros((N,M),np.uint8); cnt=np.zeros((N,M),np.int32); tim=np.zeros((N,M),np.int32); lead=np.full((N,M),-1,np.int32)
    for i in prange(N):
        a=off[i]; T=off[i+1]-a; lo=max(0,e[i]-H); hi=e[i]-h
        for j in range(M):
            nxt=0; c=0; q=0; l=-1; g=G[j]
            for t in range(T):
                if t>=nxt and S[a+t]>=g:
                    c+=1; nxt=t+k+1
                    if e[i]>=0 and lo<=t<=hi:
                        q+=1
                        if l<0: l=e[i]-t
            cnt[i,j]=c; tim[i,j]=q; lead[i,j]=l; miss[i,j]=1 if e[i]>=0 and q==0 else 0
    return miss,cnt,tim,lead

@njit(parallel=True,cache=True)
def eval_window(S,off,e,G,H,h,shrink):
    """Stateless miss on the useful window whose first `shrink` steps are removed.
    When the record starts inside the window no earlier alarm can exist, so nothing is removed."""
    N=len(off)-1; M=len(G); miss=np.zeros((N,M),np.uint8)
    for i in prange(N):
        if e[i]<0: continue
        a=off[i]; T=off[i+1]-a; lo=e[i]-H+shrink if e[i]-H>0 else 0
        hi=min(e[i]-h,T-1); m=-np.inf
        for t in range(lo,hi+1): m=max(m,S[a+t])
        for j in range(M): miss[i,j]=0 if m>=G[j] else 1
    return miss

@njit(parallel=True,cache=True)
def eval_escalate(S,off,e,G,k,H,h):
    """Per-tier snooze: an alarm silences only scores of the same or a lower tier (tier = number of grid points <= score)."""
    N=len(off)-1; M=len(G); miss=np.zeros((N,M),np.uint8); cnt=np.zeros((N,M),np.int32); tim=np.zeros((N,M),np.int32)
    for i in prange(N):
        a=off[i]; T=off[i+1]-a; lo=max(0,e[i]-H); hi=e[i]-h
        at=np.empty(T,np.int64); ti=np.empty(T,np.int64); q=0
        for t in range(T):
            r=np.searchsorted(G,S[a+t],side='right')
            if r==0: continue
            ok=True; u=q-1
            while u>=0 and t-at[u]<=k:
                if ti[u]>=r: ok=False; break
                u-=1
            if ok: at[q]=t; ti[q]=r; q+=1
        for u in range(q):
            inw=e[i]>=0 and lo<=at[u]<=hi
            for j in range(ti[u]):
                cnt[i,j]+=1
                if inw: tim[i,j]+=1
        for j in range(M): miss[i,j]=1 if e[i]>=0 and tim[i,j]==0 else 0
    return miss,cnt,tim

def envelope(L):
    """Smallest loss that dominates L and is non-decreasing in the threshold: running maximum from the lowest threshold."""
    return np.maximum.accumulate(L,axis=-1)

# ---- threshold selection. Every rule returns a grid index, or -1 when nothing can be certified ----
def crc(L,al,B=1.):
    """Conformal risk control for a loss that is non-decreasing in the threshold: largest threshold with corrected risk <= al."""
    n=len(L); r=(L.sum(0)+B)/(n+1); ok=np.flatnonzero(r<=al); return ok[-1] if len(ok) else -1
def crc_first(L,al):
    """Same risk estimate, but stop at the first violation when scanning upward from the lowest threshold."""
    r=(L.sum(0)+1)/(len(L)+1); bad=np.flatnonzero(r>al); return (bad[0]-1) if len(bad) else L.shape[1]-1
def crc_down(L,al,B):
    """CRC for a loss that is non-increasing in the threshold (alarm burden): smallest threshold with corrected risk <= al."""
    n=len(L); r=(L.sum(0)+B)/(n+1); ok=np.flatnonzero(r<=al); return ok[0] if len(ok) else -1
def hb_p(rhat,n,al):
    """Hoeffding-Bentkus p-value for H: risk > al (Bates et al. 2021)."""
    rhat=np.asarray(rhat,float); r=np.minimum(rhat,al); 
    with np.errstate(divide='ignore',invalid='ignore'):
        kl=np.where(r>0,r*np.log(r/al),0)+np.where(r<1,(1-r)*np.log((1-r)/(1-al)),0)
    return np.minimum(1,np.minimum(np.exp(-n*kl),np.e*binom.cdf(np.ceil(n*rhat),n,al)))
def binom_p(L,al):
    """Exact p-value for H: risk > al when the loss is 0/1."""
    return binom.cdf(L.sum(0).astype(int),len(L),al)
def ltt_bonf(L,al,delta):
    ok=np.flatnonzero(binom_p(L,al)<=delta/L.shape[1]); return ok[-1] if len(ok) else -1
def ltt_seq(L,al,delta):
    """Fixed-sequence testing from the lowest threshold upward (valid without monotonicity)."""
    bad=np.flatnonzero(binom_p(L,al)>delta); return (bad[0]-1) if len(bad) else L.shape[1]-1
def ltt_mean(L,al,frac):
    """Fixed-sequence LTT turned into a guarantee on the mean: loss <= 1, so P(risk > a') <= d gives E[loss] <= a'(1-d)+d = al."""
    d=frac*al; return ltt_seq(L,(al-d)/(1-d),d)
def cp_upper(x,n,delta): return np.where(x>=n,1.,beta.ppf(1-delta,x+1,np.maximum(n-x,1e-12)))
def rcps(L,al,delta):
    """High-probability variant for a 0/1 loss that is monotone in the threshold: Clopper-Pearson bound."""
    bad=np.flatnonzero(cp_upper(L.sum(0),len(L),delta)>al); return (bad[0]-1) if len(bad) else L.shape[1]-1

@njit(cache=True)
def _stability(L,idx,al):
    """Bootstrap estimate of the leave-one-out stability of naive CRC (Angelopoulos 2026, Section 2.4). idx: B x (n+1) resampled rows."""
    B,N=idx.shape; m=L.shape[1]; tot=0.; S=np.zeros(m)
    for b in range(B):
        S[:]=0.
        for i in range(N):
            for j in range(m): S[j]+=L[idx[b,i],j]
        full=-1
        for j in range(m-1,-1,-1):
            if S[j]<=al*N+1e-9: full=j; break
        d=0.
        for i in range(N):
            r=idx[b,i]; loo=-1
            for j in range(m-1,-1,-1):
                if S[j]-L[r,j]+1<=al*N+1e-9: loo=j; break
            d+=(L[r,loo] if loo>=0 else 0.)-(L[r,full] if full>=0 else 0.)
        tot+=d/N
    return tot/B
def crc_c(L,al,B=50,seed=0):
    """Conservative CRC for non-monotone losses: naive CRC at level al - (estimated stability)^+. Its guarantee rests on the bootstrap estimate."""
    n=len(L); idx=np.random.default_rng(seed).integers(0,n,(B,n+1)); b=max(0.,_stability(L.astype(np.float64),idx,al)); return crc(L,al-b)
