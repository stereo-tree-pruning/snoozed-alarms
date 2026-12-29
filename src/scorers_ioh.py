"""Hypotension risk scorers. usage: scorers_ioh.py V|E seed models"""
import sys,os,time,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'); C,SEED,MODELS=sys.argv[1],int(sys.argv[2]),sys.argv[3].split(','); HZ=15 if C=='V' else 12
z=np.load(f'{D}/feat_{C}.npz'); T,off,on=z['T'],z['off'],z['on']; N=len(on); pid=np.repeat(np.arange(N),np.diff(off)); t=np.arange(len(pid))-off[pid]; o=on[pid]; y=((o>=0)&(t>=o-HZ)).astype(np.float32)
q=np.random.default_rng(1000+SEED).permutation(N); part=np.zeros(N,int); part[q[int(.4*N):int(.5*N)]]=1; part[q[int(.5*N):]]=2; tr,va,te=(part[pid]==j for j in range(3))
mu=np.nanmean(T[tr],0); sd=np.nanstd(T[tr],0)+1e-6; X=np.concatenate([np.nan_to_num(np.clip((T-mu)/sd,-5,5)),np.isnan(T[:,:8])],1).astype(np.float32)
for M in MODELS:
    f=f'{D}/scores/{C}_{SEED}_{M}.npz'; t0=time.time()
    if M=='map': s=-np.nan_to_num(T[:,0],nan=np.nanmedian(T[:,0])).astype(np.float64)+1e-6*np.random.default_rng(0).random(len(T))
    if M=='lr':
        from sklearn.linear_model import LogisticRegression
        s=LogisticRegression(C=.1,max_iter=400).fit(X[tr],y[tr]).predict_proba(X)[:,1]
    if M=='gbm':
        import lightgbm as lgb
        b=lgb.train(dict(objective='binary',metric='average_precision',learning_rate=.03,num_leaves=15,min_data_in_leaf=200,feature_fraction=.5,bagging_fraction=.7,bagging_freq=1,lambda_l2=5,verbose=-1,num_threads=6,seed=SEED),lgb.Dataset(T[tr],y[tr]),800,valid_sets=[lgb.Dataset(T[va],y[va])],callbacks=[lgb.early_stopping(60,verbose=False)]); s=b.predict(T)
    if M=='gru':
        import torch,torch.nn as nn
        torch.manual_seed(SEED); dev='cuda'; XT=torch.from_numpy(X); YT=torch.from_numpy(y)
        class G(nn.Module):
            def __init__(s): super().__init__(); s.i=nn.Sequential(nn.Linear(X.shape[1],64),nn.LayerNorm(64),nn.GELU()); s.g=nn.GRU(64,64,1,batch_first=True); s.o=nn.Linear(64,1)
            def forward(s,x): return s.o(s.g(s.i(x))[0]).squeeze(-1)
        net=G().to(dev); ids=np.flatnonzero(part==0); EP=12; B=32; opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2); L=np.diff(off); best=(-1,None)
        def bat(I):
            l=L[I]; x=torch.zeros(len(I),l.max(),X.shape[1]); m=torch.zeros(len(I),l.max()); yy=m.clone()
            for r,i in enumerate(I): x[r,:l[r]]=XT[off[i]:off[i+1]]; m[r,:l[r]]=1; yy[r,:l[r]]=YT[off[i]:off[i+1]]
            return x.to(dev),m.to(dev),yy.to(dev)
        def pr(I):
            s=np.zeros(len(T),np.float32); I=I[np.argsort(L[I])]; net.eval()
            with torch.no_grad():
                for b in range(0,len(I),64):
                    J=I[b:b+64]; p=torch.sigmoid(net(bat(J)[0])).cpu().numpy()
                    for r,i in enumerate(J): s[off[i]:off[i+1]]=p[r,:L[i]]
            return s
        for ep in range(EP):
            net.train(); O=np.random.default_rng(SEED*100+ep).permutation(ids)
            for b in range(0,len(ids)-B+1,B):
                x,m,yy=bat(O[b:b+B]); l=(nn.functional.binary_cross_entropy_with_logits(net(x),yy,reduction='none')*m).sum()/m.sum(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
            a=average_precision_score(y[va],pr(np.flatnonzero(part==1))[va])
            if a>best[0]: best=(a,{k:v.clone() for k,v in net.state_dict().items()})
        net.load_state_dict(best[1]); s=pr(np.arange(N))
    np.savez(f,part=part,**{'s'+C:s}); print(f'{C} seed{SEED} {M}: pool AUROC {roc_auc_score(y[te],s[te]):.3f} AUPRC {average_precision_score(y[te],s[te]):.3f} {time.time()-t0:.0f}s',flush=True)
