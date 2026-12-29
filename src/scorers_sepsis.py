"""Train hourly sepsis risk scorers and store trajectories for the calibration/test pool.
usage: scorers_sepsis.py DATA HOSPITAL SEED model[,model]   -> scores/{HOSPITAL}_{SEED}_{model}.npz with scores for BOTH hospitals"""
import sys,os,time,numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as Fn
D,HOSP,SEED,MODELS=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4].split(',')
OUT=os.path.join(D,'scores'); os.makedirs(OUT,exist_ok=True); torch.manual_seed(SEED); dev='cuda'
def load(h):
    f=os.path.join(D,f'feat_{h}.npz')
    if not os.path.exists(f):
        z=np.load(os.path.join(D,f'pn_{h}.npz')); X,off,first=z['X'],z['off'],z['first']; N=len(off)-1; L=np.diff(off); pid=np.repeat(np.arange(N),L); t=np.arange(len(X))-off[pid]
        on=np.where(first>0,first+6,-1); keep=(first!=0)[pid]&((on[pid]<0)|(t<=on[pid]))     # monitoring ends at onset; stays already labelled at hour 0 have no known onset time
        g=pd.DataFrame(X).groupby(pid); V=g.ffill().values.astype(np.float32); obs=(~np.isnan(X[:,:34])).astype(np.float32)
        idx=np.where(obs>0,t[:,None],-1); last=pd.DataFrame(idx).groupby(pid).cummax().values; age=np.where(last>=0,t[:,None]-last,-1).astype(np.float32)
        d=[]
        for w in (3,6):
            p=np.vstack([np.full((w,8),np.nan,np.float32),V[:-w,:8]]); p[t<w]=np.nan; d.append(V[:,:8]-p)
        cnt=pd.DataFrame(obs).groupby(pid).cumsum().values.astype(np.float32)
        T=np.concatenate([V,age,cnt[:,8:34].sum(1,keepdims=True)]+d+[t[:,None].astype(np.float32)],1).astype(np.float32)
        s=np.flatnonzero(first!=0); L2=np.bincount(pid[keep],minlength=N)[s]
        np.savez(f,T=T[keep],V=V[keep],obs=obs[keep],age=age[keep],off=np.r_[0,np.cumsum(L2)],on=on[s],stay=s)
    z=np.load(f); return {k:z[k] for k in z.files}
DATA={h:load(h) for h in 'AB'}
def lab(d): 
    pid=np.repeat(np.arange(len(d['on'])),np.diff(d['off'])); t=np.arange(len(pid))-d['off'][pid]; o=d['on'][pid]; return pid,((o>=0)&(t>=o-12)).astype(np.float32)
d=DATA[HOSP]; pid,y=lab(d); N=len(d['on']); rng=np.random.default_rng(1000+SEED); q=rng.permutation(N); part=np.zeros(N,int); part[q[int(.5*N):int(.6*N)]]=1; part[q[int(.6*N):]]=2
tr=part[pid]==0; va=part[pid]==1
def save(name,f,t0):
    from sklearn.metrics import roc_auc_score,average_precision_score
    s={h:f(h).astype(np.float32) for h in 'AB'}; te=part[pid]==2
    np.savez(os.path.join(OUT,f'{HOSP}_{SEED}_{name}.npz'),part=part,**{'s'+h:s[h] for h in 'AB'})
    print(f'{HOSP} seed{SEED} {name}: pool AUROC {roc_auc_score(y[te],s[HOSP][te]):.3f} AUPRC {average_precision_score(y[te],s[HOSP][te]):.3f}  {time.time()-t0:.0f}s',flush=True)
def news(h):
    V=DATA[h]['V']; b=lambda c,e,p: np.select([np.isnan(V[:,c])]+[V[:,c]<=x for x in e],[0]+p[:-1],p[-1])
    s=b(6,[8,11,20,24],[3,1,0,2,3])+b(1,[91,93,95],[3,2,1,0])+b(2,[35,36,38,39],[3,1,0,1,2])+b(3,[90,100,110,219],[3,2,1,0,3])+b(0,[40,50,90,110,130],[3,1,0,1,2,3])+2*(np.nan_to_num(V[:,10],nan=.21)>.21)
    lac=np.nan_to_num(V[:,22],nan=1.); return s+np.minimum(lac,20)/21+1e-4*np.nan_to_num(V[:,0],nan=80)/300        # lactate and heart rate only break ties
mu=np.nanmean(d['V'][tr],0); sd=np.nanstd(d['V'][tr],0)+1e-6
def dense(h):
    x=DATA[h]; v=np.nan_to_num(np.clip((x['V']-mu)/sd,-5,5)); a=np.where(x['age']<0,1.,np.minimum(x['age'],24)/24); L=np.diff(x['off']); p=np.repeat(np.arange(len(L)),L); t=(np.arange(len(p))-x['off'][p])[:,None]/72.
    return np.concatenate([v,x['obs'],a,t],1).astype(np.float32)
class Net(nn.Module):
    def __init__(s,kind,i,w=96):
        super().__init__(); s.kind=kind; s.inp=nn.Sequential(nn.Linear(i,w),nn.LayerNorm(w),nn.GELU())
        if kind=='gru': s.core=nn.GRU(w,w,2,batch_first=True,dropout=.2)
        if kind=='tcn': s.core=nn.ModuleList([nn.ModuleList([nn.Conv1d(w,w,3,dilation=2**j),nn.LayerNorm(w),nn.Dropout(.2)]) for j in range(5)])
        if kind=='transformer': s.core=nn.TransformerEncoder(nn.TransformerEncoderLayer(w,4,2*w,.2,batch_first=True,norm_first=True,activation='gelu'),2); s.pos=nn.Parameter(torch.zeros(1,400,w))
        s.out=nn.Linear(w,1)
    def forward(s,x):
        z=s.inp(x)
        if s.kind=='gru': z=s.core(z)[0]
        elif s.kind=='tcn':
            for j,(c,n,p) in enumerate(s.core): z=z+p(Fn.gelu(n(c(Fn.pad(z.transpose(1,2),(2*2**j,0))).transpose(1,2))))
        else:
            T=z.shape[1]; i=torch.arange(T,device=z.device); m=(i[None]>i[:,None])|(i[None]<i[:,None]-72); z=s.core(z+s.pos[:,:T],mask=m)
        return s.out(z).squeeze(-1)
def seqnet(kind):
    from sklearn.metrics import average_precision_score
    X=torch.from_numpy(dense(HOSP)); Y=torch.from_numpy(y); off=d['off']; ids=np.flatnonzero(part==0); vi=np.flatnonzero(part==1); net=Net(kind,X.shape[1]).to(dev); opt=torch.optim.AdamW(net.parameters(),2e-3 if kind!='transformer' else 1e-3,weight_decay=1e-2); EP=14; B=64
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3 if kind!='transformer' else 1e-3,total_steps=EP*(len(ids)//B)); sca=torch.amp.GradScaler('cuda'); L=np.diff(off); cap=336
    def batch(I,X,off,Y=None):
        l=np.minimum(np.diff(off)[I],cap); T=l.max(); x=torch.zeros(len(I),T,X.shape[1]); m=torch.zeros(len(I),T); yy=torch.zeros(len(I),T)
        for r,i in enumerate(I):
            x[r,:l[r]]=X[off[i]:off[i]+l[r]]; m[r,:l[r]]=1
            if Y is not None: yy[r,:l[r]]=Y[off[i]:off[i]+l[r]]
        return x.to(dev,non_blocking=True),m.to(dev),yy.to(dev)
    def predict(X,off,I):
        net.eval(); o=np.zeros(off[-1],np.float32); O=I[np.argsort(np.diff(off)[I])]
        with torch.no_grad(),torch.autocast('cuda',torch.float16):
            for b in range(0,len(O),256):
                J=O[b:b+256]; x,m,_=batch(J,X,off); p=torch.sigmoid(net(x)).float().cpu().numpy()
                for r,i in enumerate(J):
                    n=off[i+1]-off[i]; o[off[i]:off[i+1]]=np.r_[p[r,:min(n,cap)],np.full(max(0,n-cap),p[r,min(n,cap)-1])]
        return o
    best=(-1,None)
    for ep in range(EP):
        net.train(); O=np.random.default_rng(SEED*100+ep).permutation(ids)
        for b in range(len(ids)//B):
            J=O[b*B:(b+1)*B]; x,m,yy=batch(J,X,off,Y)
            with torch.autocast('cuda',torch.float16): l=(Fn.binary_cross_entropy_with_logits(net(x),yy,reduction='none',pos_weight=torch.tensor(5.,device=dev))*m).sum()/m.sum()
            opt.zero_grad(set_to_none=True); sca.scale(l).backward(); sca.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(),1.); sca.step(opt); sca.update(); sch.step()
        ap=average_precision_score(y[va],predict(X,off,vi)[va])
        if ap>best[0]: best=(ap,{k:v.detach().clone() for k,v in net.state_dict().items()})
    net.load_state_dict(best[1]); return lambda h: predict(torch.from_numpy(dense(h)),DATA[h]['off'],np.arange(len(DATA[h]['on'])))
for M in MODELS:
    if os.path.exists(os.path.join(OUT,f'{HOSP}_{SEED}_{M}.npz')): continue
    t0=time.time()
    if M=='news': save(M,news,t0)
    elif M=='lr':
        from sklearn.linear_model import LogisticRegression
        c=LogisticRegression(C=.1,max_iter=300).fit(dense(HOSP)[tr],y[tr]); save(M,lambda h: c.predict_proba(dense(h))[:,1],t0)
    elif M=='gbm':
        import lightgbm as lgb
        a=lgb.Dataset(d['T'][tr],y[tr]); b=lgb.train(dict(objective='binary',metric='average_precision',learning_rate=.04,num_leaves=31,min_data_in_leaf=200,feature_fraction=.5,bagging_fraction=.7,bagging_freq=1,lambda_l2=5,verbose=-1,num_threads=6,seed=SEED),a,800,valid_sets=[lgb.Dataset(d['T'][va],y[va])],callbacks=[lgb.early_stopping(60,verbose=False)]); save(M,lambda h: b.predict(DATA[h]['T']),t0)
    else: save(M,seqnet(M),t0)
