"""Certification rules compared on repeated calibration/test splits.
usage: exp_main.py OUT.csv COHORT seeds models alphas H,h,k[;H,h,k...] [reps]"""
import sys,os,csv,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *; import cohort as C
out,coh,seeds,models,alphas,sets=sys.argv[1:7]; REPS=int(sys.argv[7]) if len(sys.argv)>7 else 200; DEL=.1
def adj(L,al):   # grid-corrected CRC for non-monotone losses (Aldirawi, Li, Guo 2026, Theorem 1)
    n,m=L.shape; d=np.sqrt(np.log(2*m)/(2*n))+1/(2*np.sqrt(2*n*np.log(2*m))); return crc(L,al-d) if al>d else -1
RULES=[('stateless_then_snooze','st',crc),('naive_crc','sn',crc),('naive_crc_first','sn',crc_first),('grid_corrected_crc','sn',adj),('ltt_bonferroni','sn',lambda L,a: ltt_bonf(L,a,DEL)),('ltt_sequential','sn',lambda L,a: ltt_seq(L,a,DEL)),*[(f'ltt_mean_{int(100*q)}','sn',lambda L,a,q=q: ltt_mean(L,a,q)) for q in (.02,.05,.1,.2,.4)],
       ('window_crc','sh',crc),('envelope_crc','env',crc),('envelope_pac','env',lambda L,a: rcps(L,a,DEL)),('window_pac','sh',lambda L,a: rcps(L,a,DEL))]
RULES.append(('crc_c_stability','sn',crc_c))
if os.environ.get('RULES'): RULES=[r for r in RULES if r[0] in os.environ['RULES'].split(',')]
new=not os.path.exists(out); fh=open(out,'a',newline=''); w=csv.writer(fh)
if new: w.writerow('cohort seed model H h k alpha rule n_cal feasible miss miss_se exceed alarms_per_day false_per_day precision lead_h excess_p95'.split())
for seed in map(int,seeds.split(',')):
  for model in models.split(','):
    for st in sets.split(';'):
        H,h,k=map(int,st.split(',')); S,off,e,G,_=C.load(coh,seed,model,H=H,h=h); step=C.CFG[coh]['step_h']; days=np.diff(off)*step/24
        pos=np.flatnonzero(e-h>=0); neg=np.flatnonzero(e<0); miss,cnt,tim,lead=eval_snooze(S,off,e,G,k,H,h)
        LL=dict(sn=miss[pos],st=eval_window(S,off,e,G,H,h,0)[pos],env=envelope(miss[pos])); W=H-h+1
        if k<W: LL['sh']=eval_window(S,off,e,G,H,h,k)[pos]
        rng=np.random.default_rng(7); acc={}
        for r in range(REPS):
            p=rng.permutation(len(pos)); c,t=p[:len(p)//2],p[len(p)//2:]; q=rng.permutation(neg)[len(neg)//2:]; T=np.r_[pos[t],q]; dy=days[T].sum()
            for al in map(float,alphas.split(',')):
                for nm,ls,f in RULES:
                    if ls not in LL: continue
                    j=f(LL[ls][c],al); a=acc.setdefault((al,nm),[])
                    if j<0: a.append([0]+[np.nan]*5); continue
                    n=cnt[T,j].sum(); g=tim[T,j].sum(); l=lead[pos[t],j]; a.append([1,LL['sn'][t,j].mean(),n/dy,(n-g)/dy,g/max(n,1),np.median(l[l>=0])*step if (l>=0).any() else np.nan])
        for (al,nm),a in acc.items():
            a=np.array(a,float); F=a[:,0].mean(); b=a[a[:,0]>0]
            if len(b): m=b[:,1:].mean(0); w.writerow([coh,seed,model,H,h,k,al,nm,len(pos)//2,round(F,3),round(m[0],5),round(b[:,1].std(),5),round((b[:,1]>al).mean(),3),*[round(x,5) for x in m[1:4]],round(m[4],3),round(np.quantile(b[:,1],.95)-al,4)])
            else: w.writerow([coh,seed,model,H,h,k,al,nm,len(pos)//2,0]+['']*8)
        fh.flush()
