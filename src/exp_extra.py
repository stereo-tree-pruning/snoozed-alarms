"""Referral tier, rotation, cross-hospital transfer, subgroup audit, calibration-size and score-calibration studies.
usage: exp_extra.py STUDY COHORT seeds models [reps]"""
import sys,os,csv,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *; import cohort as C
study,coh,seeds,models=sys.argv[1:5]; REPS=int(sys.argv[5]) if len(sys.argv)>5 else 200; R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results'); cf=C.CFG[coh]; H,h,k=cf['H'],cf['h'],cf['k']; step=cf['step_h']
fh=open(f'{R}/{study}_{coh}_{seeds.replace(",","")}_{models.replace(",","-")}.csv','w',newline=''); w=csv.writer(fh); mean=lambda a: np.nanmean(np.array(a,float),0)
for seed in map(int,seeds.split(',')):
  for model in models.split(','):
    S,off,e,G,I=C.load(coh,seed,model,H=H,h=h); days=np.diff(off)*step/24; pos=np.flatnonzero(e-h>=0); neg=np.flatnonzero(e<0); rng=np.random.default_rng(11)
    if study=='referral':
        # miss certificate -> contact threshold; burden certificate -> direct-alert threshold (false direct alerts per event-free stay)
        if seed==int(seeds.split(',')[0]) and model==models.split(',')[0]: w.writerow('cohort seed model alpha beta feasible miss direct_timely referral_only_timely direct_per_day referral_per_day false_direct_per_free_stay precision_direct precision_referral'.split())
        miss,cnt,tim,_=eval_snooze(S,off,e,G,k,H,h); env=envelope(miss[pos]); B=int(np.ceil(np.diff(off).max()/(k+1)))
        for al in (.05,.1,.2,.3):
            for be in (.1,.25,.5,1.):
                A=[]
                for r in range(REPS):
                    p=rng.permutation(pos); c=len(p)//2; q=rng.permutation(neg); cn=len(q)//2; ii=np.searchsorted(pos,np.sort(p[:c])); t=np.r_[p[c:],q[cn:]]; dy=days[t].sum()
                    jr=crc(env[ii],al); ja=crc_down(cnt[q[:cn]].astype(float),be,B)
                    if jr<0: A.append([0]+[np.nan]*8); continue
                    if ja<0: ja=len(G)-1
                    j0=max(jr,ja); mr=miss[p[c:],jr]; md=miss[p[c:],ja]; nd=cnt[t,ja].sum(); td=tim[t,ja].sum(); nr=max(cnt[t,jr].sum()-(nd if ja>jr else cnt[t,jr].sum()),0); tr=max(tim[t,jr].sum()-td,0) if ja>jr else 0
                    A.append([1,(mr*md if ja>jr else mr).mean(),1-md.mean(),((1-mr)*md).mean() if ja>jr else 0,nd/dy,nr/dy,cnt[q[cn:],ja].mean(),td/max(nd,1),tr/max(nr,1) if nr else np.nan])
                w.writerow([coh,seed,model,al,be]+[round(float(x),5) for x in mean(A)])
    if study=='rotation':
        if seed==int(seeds.split(',')[0]) and model==models.split(',')[0]: w.writerow('cohort seed model W k_personal responders k_effective min_needed alpha feasible miss alarms_per_day per_responder_per_day min_gap_ok'.split())
        W=H-h+1
        for K in ((8,12,24,48,72) if step==1 else (10,15,20,30,60)):
            for r in range(1,-(-(K+1)//W)+2):
                ke=-(-(K+1)//r)-1; miss,cnt,_,_=eval_snooze(S,off,e,G,ke,H,h); env=envelope(miss[pos])
                for al in (.1,.2):
                    A=[]
                    for _ in range(REPS):
                        p=rng.permutation(len(pos)); c=len(p)//2; j=crc(env[p[:c]],al); q=rng.permutation(neg)[len(neg)//2:]; t=np.r_[pos[p[c:]],q]
                        A.append([0,np.nan,np.nan] if j<0 else [1,miss[pos[p[c:]],j].mean(),cnt[t,j].sum()/days[t].sum()])
                    f=np.array(A)[:,0].mean(); m=mean(A) if f>0 else [0,np.nan,np.nan]
                    w.writerow([coh,seed,model,W,K,r,ke,-(-(K+1)//W),al,round(f,3),*[round(float(x),4) for x in m[1:]],round(float(m[2]/r),4),int(r*(ke+1)>=K+1)])
    if study=='transfer':
        # thresholds from the source hospital, or recalibrated on n local event stays
        if seed==int(seeds.split(',')[0]) and model==models.split(',')[0]: w.writerow('train test seed model alpha calibration n_local feasible miss alarms_per_day'.split())
        dst='B' if coh=='A' else 'A'; S2,o2,e2,G2,_=C.load(coh,seed,model,dst,H=H,h=h); m1=envelope(eval_snooze(S,off,e,G,k,H,h)[0][pos]); m2,c2,_,_=eval_snooze(S2,o2,e2,G,k,H,h); p2=np.flatnonzero(e2-h>=0); n2=np.flatnonzero(e2<0); d2=np.diff(o2)*step/24; E2=envelope(m2[p2])
        for al in (.1,.2):
            j=crc(m1,al); w.writerow([coh,dst,seed,model,al,'source',0,int(j>=0),round(m2[p2,j].mean(),5) if j>=0 else '',round(c2[:,j].sum()/d2.sum(),5) if j>=0 else ''])
            for n in (10,20,40,80,160,320):
                A=[]
                for _ in range(REPS):
                    q=rng.permutation(len(p2)); j=crc(E2[q[:n]],al); A.append([0,np.nan,np.nan] if j<0 else [1,m2[p2[q[n:]],j].mean(),(c2[p2[q[n:]],j].sum()+c2[n2,j].sum())/(d2[p2[q[n:]]].sum()+d2[n2].sum())])
                f=np.array(A)[:,0].mean(); m=mean(A) if f>0 else [0,np.nan,np.nan]; w.writerow([coh,dst,seed,model,al,'local',n,round(f,3)]+[round(float(x),5) for x in m[1:]])
    if study=='subgroup':
        if seed==int(seeds.split(',')[0]) and model==models.split(',')[0]: w.writerow('cohort seed model alpha attribute group n_event calibration feasible miss alarms_per_day'.split())
        f=C.feat(coh); V=f['V'][f['off'][I]]; age,sex,u1,u2=V[:,34],V[:,35],V[:,36],V[:,37]   # demographics are constant within a stay
        GR=dict(sex=np.where(sex==1,'male','female'),age=np.where(age<50,'<50',np.where(age<65,'50-64',np.where(age<80,'65-79','80+'))),unit=np.where(u1==1,'MICU',np.where(u2==1,'SICU','unknown')))
        miss,cnt,_,_=eval_snooze(S,off,e,G,k,H,h); env=envelope(miss)
        for al in (.1,.2):
            for a,g in GR.items():
                acc={}
                for r in range(REPS):
                    p=rng.permutation(pos); c=len(p)//2; cal,te=p[:c],p[c:]; q=rng.permutation(neg)[len(neg)//2:]; j0=crc(env[cal],al)
                    for v in np.unique(g):
                        t=te[g[te]==v]; tt=np.r_[t,q[g[q]==v]]; cg=cal[g[cal]==v]; j1=crc(env[cg],al) if len(cg) else -1
                        for nm,j in (('pooled',j0),('per-group',j1)): acc.setdefault((v,nm),[]).append([0,np.nan,np.nan] if j<0 or not len(t) else [1,miss[t,j].mean(),cnt[tt,j].sum()/days[tt].sum()])
                for (v,nm),A in acc.items():
                    fz=np.array(A)[:,0].mean(); m=mean(A) if fz>0 else [0,np.nan,np.nan]; w.writerow([coh,seed,model,al,a,v,int((g[pos]==v).sum()),nm,round(fz,3)]+[round(float(x),5) for x in m[1:]])
    if study=='ncal':
        if seed==int(seeds.split(',')[0]) and model==models.split(',')[0]: w.writerow('cohort seed model alpha n rule feasible miss alarms_per_day'.split())
        miss,cnt,_,_=eval_snooze(S,off,e,G,k,H,h); L=miss[pos]; env=envelope(L); sh=eval_window(S,off,e,G,H,h,k)[pos]
        for al in (.05,.1,.2):
            for n in (10,20,40,80,160,240):
                acc={}
                for r in range(REPS):
                    q=rng.permutation(len(pos)); c,t=q[:n],q[n:]; tt=np.r_[pos[t],neg]
                    for nm,j in (('naive_crc',crc(L[c],al)),('envelope_crc',crc(env[c],al)),('window_crc',crc(sh[c],al)),('ltt_bonferroni',ltt_bonf(L[c],al,.1)),('envelope_pac',rcps(env[c],al,.1))):
                        acc.setdefault(nm,[]).append([0,np.nan,np.nan] if j<0 else [1,L[t,j].mean(),cnt[tt,j].sum()/days[tt].sum()])
                for nm,A in acc.items():
                    f=np.array(A)[:,0].mean(); m=mean(A) if f>0 else [0,np.nan,np.nan]; w.writerow([coh,seed,model,al,n,nm,round(f,3)]+[round(float(x),5) for x in m[1:]])
    fh.flush()
print(study,coh,'done')
