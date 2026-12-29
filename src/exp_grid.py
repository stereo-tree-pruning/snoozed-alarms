"""Grid size: does the envelope stay cheap and naive CRC stay safe when thresholds get finer? Also wall-clock time of one certificate.
usage: exp_grid.py COHORT seeds model reps"""
import sys,os,csv,time,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *; import cohort as C
coh,seeds,model,REPS=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); R=os.path.join(C.D,'..','results'); cf=C.CFG[coh]; H,h,k=cf['H'],cf['h'],cf['k']; al=.1
with open(f'{R}/grid_{coh}_{model}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow('cohort seed model m_requested m rule miss alarms_per_day seconds_losses seconds_select'.split())
    for s in map(int,seeds.split(',')):
        for m in (50,200,400,1600):
            S,off,e,G,_=C.load(coh,s,model,H=H,h=h,m=m); pos=np.flatnonzero(e-h>=0); days=np.diff(off)*cf['step_h']/24; eval_snooze(S[:off[3]],off[:4],e[:3],G,k,H,h)
            t=time.time(); L,cnt,_,_=eval_snooze(S,off,e,G,k,H,h); t1=time.time()-t; L=L[pos]; env=envelope(L); t=time.time(); crc(envelope(L),al); t2=time.time()-t; rng=np.random.default_rng(7); o={}
            for _ in range(REPS):
                p=rng.permutation(len(pos)); c,q=p[:len(p)//2],p[len(p)//2:]
                for r,j in (('naive_crc',crc(L[c],al)),('envelope_crc',crc(env[c],al)),('stability',crc_c(L[c],al,20)) if m<=400 else ('envelope_crc',crc(env[c],al))): o.setdefault(r,[]).append((L[q,j].mean(),cnt[:,j].sum()/days.sum()))
            for r,v in o.items(): w.writerow([coh,s,model,m,len(G),r,*np.mean(v,0).round(5),round(t1,4),round(t2,5)])
