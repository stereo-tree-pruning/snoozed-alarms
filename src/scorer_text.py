"""Small language model on a one-line textual rendering of the patient state (BERT-mini, 11M parameters, fine-tuned).
usage: scorer_text.py DATA HOSPITAL SEED"""
import sys,os,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as Fn
from transformers import AutoTokenizer,AutoModel
D,HOSP,SEED=sys.argv[1],sys.argv[2],int(sys.argv[3]); OUT=os.path.join(D,'scores'); o=os.path.join(OUT,f'{HOSP}_{SEED}_text.npz')
if os.path.exists(o): sys.exit()
torch.manual_seed(SEED); dev='cuda'; NAME='google/bert_uncased_L-4_H-256_A-4'; tok=AutoTokenizer.from_pretrained(NAME); t0=time.time()
VIT=[(0,'heart rate',0),(1,'oxygen saturation',0),(2,'temperature',1),(3,'systolic',0),(4,'mean pressure',0),(6,'respiration',0)]
LAB=[(8,'base excess',0),(9,'bicarbonate',0),(10,'fio2',2),(11,'ph',2),(12,'paco2',0),(15,'bun',0),(19,'creatinine',1),(21,'glucose',0),(22,'lactate',1),(25,'potassium',1),(26,'bilirubin',1),(29,'hemoglobin',1),(30,'ptt',0),(31,'wbc',0),(33,'platelets',0)]
Z={h:dict(np.load(os.path.join(D,f'feat_{h}.npz'))) for h in 'AB'}
def texts(z,I):
    V,A,T=z['V'],z['age'],z['T']; F=T[:,-17:-1]; t=T[:,-1]; out=[]     # last 17 columns: 3 h and 6 h changes of 8 vital signs, then hour index
    for i in I:
        p=[f"hour {int(t[i])} age {V[i,34]:.0f} {'male' if V[i,35]==1 else 'female'}"]
        for c,n,d in VIT:
            if V[i,c]==V[i,c]:
                q=F[i,8+c]; p.append(f"{n} {V[i,c]:.{d}f}"+('' if q!=q or abs(q)<.05*abs(V[i,c]) else ' rising' if q>0 else ' falling'))
        for c,n,d in LAB:
            if V[i,c]==V[i,c] and A[i,c]<=24: p.append(f"{n} {V[i,c]:.{d}f}")
        out.append(', '.join(p))
    return out
z=Z[HOSP]; pid=np.repeat(np.arange(len(z['on'])),np.diff(z['off'])); t=np.arange(len(pid))-z['off'][pid]; on=z['on'][pid]; y=((on>=0)&(t>=on-12)).astype(np.float32)
part=np.load(os.path.join(OUT,f'{HOSP}_{SEED}_news.npz'))['part']; tr=np.flatnonzero(part[pid]==0); pos=tr[y[tr]==1]; neg=tr[y[tr]==0]; rng=np.random.default_rng(SEED)
class M(nn.Module):
    def __init__(s): super().__init__(); s.b=AutoModel.from_pretrained(NAME); s.o=nn.Linear(256,1)
    def forward(s,x):
        h=s.b(**x).last_hidden_state; m=x['attention_mask'][...,None]; return s.o((h*m).sum(1)/m.sum(1)).squeeze(-1)
net=M().to(dev); EP=3; NN=8*len(pos); B=128; steps=EP*((len(pos)+NN)//B); opt=torch.optim.AdamW(net.parameters(),1e-4,weight_decay=.01); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-4,total_steps=steps); sc=torch.amp.GradScaler('cuda')
enc=lambda s: {k:v.to(dev) for k,v in tok(s,padding=True,truncation=True,max_length=160,return_tensors='pt',return_token_type_ids=False).items()}
prior=np.log((len(neg)/NN))                                # undo negative subsampling in the logit
for ep in range(EP):
    I=rng.permutation(np.r_[pos,rng.choice(neg,min(NN,len(neg)),False)]); net.train()
    for b in range(len(I)//B):
        J=I[b*B:(b+1)*B]
        if sch.last_epoch>=steps-1: break
        with torch.autocast('cuda',torch.float16): l=Fn.binary_cross_entropy_with_logits(net(enc(texts(z,J))),torch.from_numpy(y[J]).to(dev))
        opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.step(opt); sc.update(); sch.step()
net.eval()
def pred(h,I):
    s=np.zeros(len(Z[h]['V']),np.float32); I=I[np.argsort((~np.isnan(Z[h]['V'][I])).sum(1),kind='stable')]
    with torch.no_grad(),torch.autocast('cuda',torch.float16):
        for b in range(0,len(I),1024): J=I[b:b+1024]; s[J]=torch.sigmoid(net(enc(texts(Z[h],J))).float()-prior).cpu().numpy()
    return s
from sklearn.metrics import roc_auc_score,average_precision_score
other='B' if HOSP=='A' else 'A'; te=np.flatnonzero(part[pid]>=1); s=pred(HOSP,te); zo=np.zeros(len(Z[other]['V']),np.float32)
if SEED==0: zo=pred(other,np.arange(len(zo)))              # cross-hospital scores only for the first seed
np.savez(o,part=part,**{'s'+HOSP:s,'s'+other:zo}); q=np.flatnonzero(part[pid]==2)
print(f'{HOSP} seed{SEED} text: pool AUROC {roc_auc_score(y[q],s[q]):.3f} AUPRC {average_precision_score(y[q],s[q]):.3f} {time.time()-t0:.0f}s | e.g. {texts(z,pos[:1])[0]}',flush=True)
