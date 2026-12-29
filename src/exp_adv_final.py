"""Worst case of each rule in the construction of Theorem 3: scan p, then re-estimate the risk at the worst p with fresh draws (no max-selection bias).
usage: exp_adv_final.py n m REP_SCAN REP_FINAL -> results/advfinal_n_m.csv"""
import sys,os,csv,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results'); al=.1; n,m,A,B=map(int,sys.argv[1:5]); rng=np.random.default_rng(21)
F=dict(naive_crc=lambda L:crc(L,al),crc_c=lambda L:crc_c(L,al,30,int(rng.integers(1e9))),ltt_sequential=lambda L:ltt_seq(L,al,.1),envelope_crc=lambda L:crc(envelope(L),al))
def risk(f,p,rep):
    c=0
    for _ in range(rep): L=(rng.random((n,m))<p).astype(np.uint8); L[:,0]=0; c+=f(L)>0
    q=c/rep; return p*q,p*(q*(1-q)/rep)**.5
with open(f'{R}/advfinal_{n}_{m}.csv','w',newline='') as h:
    w=csv.writer(h); w.writerow('n m rule worst_p risk se'.split())
    for k,f in F.items():
        s={p:risk(f,p,A)[0] for p in (.101,.11,.12,.13,.14,.15,.165,.18,.2,.22)}; p=max(s,key=s.get); r,e=risk(f,p,B); w.writerow([n,m,k,p,r,e]); h.flush(); print(n,m,k,p,round(r,4),round(e,4),flush=True)
