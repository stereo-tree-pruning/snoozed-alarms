"""Pack PhysioNet/CinC 2019 .psv files into one compressed array per hospital.
Onset: SepsisLabel turns 1 six hours before the clinical onset time, so onset = first positive row + 6."""
import sys,os,numpy as np
from concurrent.futures import ProcessPoolExecutor
D=sys.argv[1]
def rd(f):
    with open(f) as h: head=h.readline().strip().split('|')
    a=np.genfromtxt(f,delimiter='|',skip_header=1,dtype=np.float32); a=np.atleast_2d(a)
    return os.path.basename(f)[:-4],head,a
if __name__=='__main__':
    for s in sys.argv[2:]:
        fs=sorted(os.path.join(D,'raw_'+s,x) for x in os.listdir(os.path.join(D,'raw_'+s)) if x.endswith('.psv'))
        with ProcessPoolExecutor(12) as ex: R=list(ex.map(rd,fs,chunksize=200))
        head=R[0][1]; assert all(r[1]==head for r in R)
        L=np.array([len(r[2]) for r in R]); off=np.r_[0,np.cumsum(L)]
        X=np.concatenate([r[2] for r in R]); lab=X[:,-1]
        first=np.full(len(R),-1)
        for i in range(len(R)):
            z=np.flatnonzero(lab[off[i]:off[i+1]]>0)
            if len(z): first[i]=z[0]
        np.savez_compressed(os.path.join(D,f'pn_{s}.npz'),X=X[:,:-1],off=off,first=first,ids=np.array([r[0] for r in R]),head=np.array(head[:-1]))
        print(s,len(R),'stays',len(X),'hours; septic',(first>=0).sum(),'label from hour 0:',(first==0).sum())
