"""Discrimination and calibration of each scorer on the pool, before and after Platt scaling fitted on the validation stays,
and the timely-miss certificate computed on the raw and on the rescaled scores (a strictly increasing map must not change it).
usage: calib.py OUT.csv COHORTS seeds models"""
import sys,os,csv,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *; import cohort as C
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
def ece(p,y,m=15):   # equal-mass bins
    o=np.argsort(p,kind='stable'); return sum(abs(p[b].mean()-y[b].mean())*len(b) for b in np.array_split(o,m))/len(p)
out,cohs,seeds,models=sys.argv[1:5]; w=csv.writer(open(out,'w',newline=''))
w.writerow('cohort seed model auroc auprc prevalence ece_raw brier_raw ece_platt brier_platt miss_raw miss_platt same_threshold_index'.split())
for coh in cohs.split(','):
    c=C.CFG[coh]; H,h,k=c['H'],c['h'],c['k']; f=C.feat(coh); off,on=f['off'],f['on']; pid=np.repeat(np.arange(len(on)),np.diff(off)); t=np.arange(len(pid))-off[pid]; y=((on[pid]>=0)&(t>=on[pid]-H)).astype(int)
    for s in map(int,seeds.split(',')):
        for m in models.split(','):
            fn=os.path.join(C.D,'scores',f'{coh}_{s}_{m}.npz')
            if not os.path.exists(fn): print('missing',fn); continue
            z=np.load(fn); S=np.clip(z['s'+coh].astype(float),0,1) if m not in('news','map') else z['s'+coh].astype(float); p=z['part'][pid]; v,q=p==1,p==2; lin=m in('news','map')
            lg=(lambda x:x) if lin else (lambda x: np.log(np.clip(x,1e-9,1-1e-9)/(1-np.clip(x,1e-9,1-1e-9))))
            pl=LogisticRegression(C=1e6,max_iter=1000).fit(lg(S[v])[:,None],y[v]); P2=pl.predict_proba(lg(S[q])[:,None])[:,1]; Y=y[q]
            Sp,op,e,G,_=C.load(coh,s,m,H=H,h=h); pos=np.flatnonzero(e-h>=0); a=float(pl.coef_[0,0]); b=float(pl.intercept_[0]); g=lambda x: a*lg(x)+b
            G2=np.r_[-np.inf,g(G[1:])]; L1=envelope(eval_snooze(Sp,op,e,G,k,H,h)[0][pos]); L2=envelope(eval_snooze(g(Sp),op,e,G2,k,H,h)[0][pos]); rng=np.random.default_rng(3); m1=[];m2=[];same=0
            for r in range(100):
                pr=rng.permutation(len(pos)); ca,te=pr[:len(pr)//2],pr[len(pr)//2:]; j1,j2=crc(L1[ca],.1),crc(L2[ca],.1); same+=j1==j2; m1.append(L1[te,j1].mean()); m2.append(L2[te,j2].mean())
            raw=['',''] if lin else [round(ece(S[q],Y),5),round(((S[q]-Y)**2).mean(),5)]
            w.writerow([coh,s,m,round(roc_auc_score(Y,S[q]),4),round(average_precision_score(Y,S[q]),4),round(Y.mean(),4),*raw,round(ece(P2,Y),5),round(((P2-Y)**2).mean(),5),round(np.mean(m1),4),round(np.mean(m2),4),same])
