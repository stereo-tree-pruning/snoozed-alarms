"""Hypotension cohorts. usage: prep_ioh.py V|E
V: VitalDB, intraoperative, 1-minute steps. E: eICU demo, ICU stays with an arterial line, 5-minute steps.
Monitoring starts after 10 consecutive valid steps with mean pressure >= 65 and ends at onset = first of two consecutive steps below 65 mmHg."""
import sys,os,numpy as np,pandas as pd
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'); C=sys.argv[1]
def ffill(x,lim):
    y=x.copy(); 
    for c in range(y.shape[1]):
        last=np.nan; g=0
        for t in range(len(y)):
            if y[t,c]==y[t,c]: last=y[t,c]; g=0
            else:
                g+=1
                if g<=lim: y[t,c]=last
    return y
def feats(x):
    f=[x]; 
    for w in (1,3,5,10): p=np.full_like(x,np.nan); p[w:]=x[:-w]; f.append((x-p)[:,:6])
    d=pd.DataFrame(x[:,:6]); f+=[d.rolling(w,min_periods=1).agg(a).values for w,a in ((5,'std'),(10,'mean'),(10,'min'),(20,'min'))]
    return np.concatenate(f,1)
cases=[]
if C=='V':
    c=pd.read_csv(f'{D}/vitaldb/clinical_data.csv',encoding='utf-8-sig').set_index('caseid'); c['male']=(c.sex=='M')*1.
    st=c[['age','male','bmi','asa','emop','preop_htn']].apply(pd.to_numeric,errors='coerce')
    for f in sorted(os.listdir(f'{D}/vitaldb/min')): i=int(f[:-4]); cases.append((c.subjectid[i],np.load(f'{D}/vitaldb/min/{f}'),st.loc[i].values.astype(np.float32)))
else:
    v=pd.read_csv(f'{D}/eicu_demo/vitalPeriodic.csv.gz'); p=pd.read_csv(f'{D}/eicu_demo/patient.csv.gz').set_index('patientunitstayid'); p['age']=pd.to_numeric(p.age.replace('> 89',90),errors='coerce'); p['male']=(p.gender=='Male')*1.; v=v[v.observationoffset>=0]; v['b']=v.observationoffset//5
    for i,g in v.groupby('patientunitstayid'):
        if g.systemicmean.between(20,200).sum()<30: continue
        g=g.drop_duplicates('b').set_index('b').reindex(range(int(g.b.min()),int(g.b.max())+1)); x=g[['systemicmean','systemicsystolic','systemicdiastolic','heartrate','sao2','respiration','cvp','temperature']].values.astype(np.float32); x[~((x[:,0]>=20)&(x[:,0]<=200)),:3]=np.nan
        cases.append((p.uniquepid[i],x,p.loc[i,['age','male']].values.astype(np.float32)))
T,off,on,sub=[],[0],[],[]; drop=dict(nostart=0,short=0,repeat=0); seen=set()
for sid,x,s in cases:
    if sid in seen: drop['repeat']+=1; continue          # one recording per person keeps trajectories independent
    m=x[:,0]; ok=(m>=65); r=np.convolve(ok,np.ones(10),'valid')
    a=np.flatnonzero(r==10)
    if not len(a): drop['nostart']+=1; continue
    a=a[0]+9; lo=np.flatnonzero((m[a:-1]<65)&(m[a+1:]<65)); valid=np.flatnonzero(m==m); e=lo[0] if len(lo) else -1; end=a+e+1 if e>=0 else valid[-1]+1
    if end-a<20 and e<0 or end-a>4000 and False: drop['short']+=1; continue
    seen.add(sid); F=feats(ffill(x,5))[a:end]; F=np.concatenate([F,np.repeat(s[None],len(F),0),np.arange(len(F))[:,None]],1).astype(np.float32); T.append(F); off.append(off[-1]+len(F)); on.append(e); sub.append(sid)
np.savez(f'{D}/feat_{C}.npz',T=np.concatenate(T),off=np.array(off),on=np.array(on)); on=np.array(on); L=np.diff(off); print(C,'cases',len(on),'events',(on>=0).sum(),'warnable (e>=2)',(on>=2).sum(),'median steps',np.median(L),'to onset',np.median(on[on>=0]),drop)
