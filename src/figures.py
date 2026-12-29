"""All paper figures, drawn only from the CSV files in results/. Vector PDF + PNG preview."""
from style import *; from matplotlib.lines import Line2D; sys.path.insert(0,H)
rd=lambda f: pd.read_csv(os.path.join(R,f))
def mechanism():
    """Same patient, two thresholds: the lower one alarms early, silences itself and misses. Schematic scores (say so in the caption); alarms are computed by core.py."""
    from core import snooze_alarms,eval_snooze
    s=np.array([.20,.24,.30,.27,.33,.31,.36,.34,.38,.46,.55,.75,.66,.52,.36,.33,.35,.31,.33,.32]); t=np.arange(len(s)); k=4; e=19; Hh,h=9,4   # window = steps 10..15, W=6>k
    m=eval_snooze(s,np.array([0,len(s)]),np.array([e]),np.array([.42,.60]),k,Hh,h)[0][0]; assert tuple(m)==(1,0),m
    f,ax=plt.subplots(1,2,figsize=(COL,1.45),sharey=True,gridspec_kw=dict(wspace=.1,left=.05,right=.995,bottom=.08,top=.89))
    for a,lam,le,ti in zip(ax,(.60,.42),'ab',('High threshold: timely','Lower threshold: missed')):
        al=np.flatnonzero(snooze_alarms(s,lam,k)); a.axvspan(e-Hh-.5,e-h+.5,color=TINT['aqua'],lw=0); a.axhline(lam,color=INK,lw=.7,ls=(0,(4,2))); a.plot(t,s,color=C['blue'],lw=1.2); a.plot(t,s,'o',ms=2.6,color=C['blue'],mec=EDGE,mew=.3)
        for i in al:
            a.add_patch(plt.Rectangle((i+.5,.03),min(k,e-i-.5),.06,fc=C['grey'],ec=EDGE,lw=.4)); hit=e-Hh<=i<=e-h
            a.plot(i,s[i],'o' if hit else 'X',ms=6.2,color=C['aqua'] if hit else C['orange'],zorder=5,**DOT); a.text(i+.2,.06,'silent' if i>6 else '',fontsize=6.2,ha='right',va='center'); a.annotate('alarm',(i,s[i]),xytext=(-5,3),textcoords='offset points',fontsize=6.2,color=DARK['aqua' if hit else 'orange'],ha='right')
        a.axvline(e,color=INK,lw=.9); panel(a,le,ti,0,.045); a.set_xlim(0,e+.6); a.set_ylim(0,1.0); a.set_xticks([]); a.set_yticks([]); a.set_xlabel('time'); a.text(.4,lam+.02,r'$\lambda$',fontsize=7.5); a.text(13.2,.985,'useful\nwindow',ha='center',va='top',linespacing=1.05,fontsize=6.2,color=DARK['aqua'])
    ax[0].set_ylabel('risk score'); ax[0].text(e-.4,.76,'onset',rotation=90,fontsize=6.2,ha='right',va='center'); save(f,'fig1_mechanism')
def phase():
    d=rd('synth_floor.csv'); f,ax=plt.subplots(1,2,figsize=(FULL,1.74),gridspec_kw=dict(wspace=.24,left=.055,right=.995,bottom=.17,top=.91)); a=ax[0]; k=np.arange(25)
    for W,c in zip((4,10),('blue','orange')):
        a.plot(k,np.maximum(0,1-W/(k+1)),color=C[c],lw=1.3); a.text(24.4,max(0,1-W/25),f'$W$={W}',fontsize=6.6,va='center',color=DARK[c])
        for dr,fc in ((0,C[c]),(6,'white')): q=d[(d.W==W)&(d.drift==dr)]; a.plot(q.k,q.miss,'o',ms=4,color=fc,mec=EDGE if dr==0 else C[c],mew=.45 if dr==0 else .9,zorder=4,clip_on=False)
    a.legend(handles=[Line2D([],[],color=SEC,lw=1.3,label='floor $1-W/(k{+}1)$'),Line2D([],[],marker='o',ls='',ms=4,color=SEC,mec=EDGE,mew=.45,label='scores ignore the onset'),Line2D([],[],marker='o',ls='',ms=4,color='white',mec=SEC,label='scores rise before it')],loc='upper left',labelspacing=.25,handlelength=1.5)
    a.set_xlim(-.5,24); a.set_ylim(-.03,.95); a.set_xlabel('snooze length $k$ (steps)'); a.set_ylabel('lowest miss over thresholds'); panel(a,'a','Simulated trajectories',-.36)
    a=ax[1]; al=.1
    for h,c,W,H_,h_,nm in (('A','blue',10,12,3,'sepsis, hospital A'),('B','orange',10,12,3,'sepsis, hospital B'),('V','aqua',14,15,2,'hypotension, surgery')):
        m=pd.concat([rd(f'sweep_{h}.csv'),rd(f'main_{h}_gbm.csv')]); m=m[(m.H==H_)&(m.h==h_)&(m.alpha==al)].drop_duplicates(['seed','k','rule']); m['x']=(m.k+1)/W
        g=m[m.rule=='stateless_then_snooze'].groupby('x').miss.agg(['mean','min','max']); a.plot(g.index,g['mean'],'-o',ms=4,color=C[c],label=nm,**DOT); a.fill_between(g.index,g['min'],g['max'],color=C[c],alpha=.16,lw=0)
        q=m[m.rule=='envelope_crc'].groupby('x').agg(f=('feasible','min'),miss=('miss','mean')); q=q[q.f>.999]; assert q.index.max()<=1/(1-al)+1e-9; a.plot(q.index,q.miss,'s',ms=3.2,color='white',mec=C[c],mew=.9,zorder=5)
    x=np.linspace(.1,2.6,200); a.plot(x,np.maximum(0,1-1/x),color=SEC,lw=1,ls=(0,(1,1.2))); hd,lb=a.get_legend_handles_labels(); hd+=[Line2D([],[],marker='s',ls='',ms=3.6,color='white',mec=SEC,label='envelope certificate'),Line2D([],[],color=SEC,lw=1,ls=(0,(1,1.2)),label='floor $1-W/(k{+}1)$')]
    a.plot([1/(1-al)]*2,[0,.34],color=INK,lw=.6); a.text(1/(1-al)+.03,.012,r'$1/(1-\alpha)$',fontsize=6.6,va='bottom'); a.axhline(al,color=INK,lw=.6,ls=(0,(4,2)),zorder=0); a.text(2.58,.108,r'$\alpha=0.1$',ha='right',va='bottom',fontsize=6.6); a.set_ylim(0,.68); a.set_xlim(0,2.6); a.set_xlabel('snooze relative to the useful window, $(k{+}1)/W$'); a.set_ylabel('timely-miss rate'); panel(a,'b','Patients: calibrate, then snooze (lines)',-.36); a.legend(handles=hd,loc='upper left',handlelength=1.8,labelspacing=.25); save(f,'fig2_phase')
def staffing():
    f,ax=plt.subplots(1,2,figsize=(COL,1.6),sharey=True,gridspec_kw=dict(wspace=.1,left=.09,right=.995,bottom=.17,top=.83))
    for a,le,h in zip(ax,'ab','AB'):
        d=rd(f'rotation_{h}_01234_gbm.csv'); d=d[d.alpha==.1]; g=d.groupby(['k_personal','responders']).feasible.mean().reset_index(); KS=sorted(g.k_personal.unique())
        for i,K in enumerate(KS):
            q=g[g.k_personal==K]; ok=q.feasible>.99; no=q.feasible<.01; mid=~ok&~no
            a.plot(np.full(no.sum(),i),q.responders[no],'x',ms=3.4,color=C['grey'],mew=.9); a.plot(np.full(mid.sum(),i),q.responders[mid],'o',ms=4.8,color=TINT['blue'],**DOT); a.plot(np.full(ok.sum(),i),q.responders[ok],'o',ms=4.8,color=C['blue'],**DOT)
            n=int(np.ceil(.9*(K+1)/10-1e-9)); a.plot([i-.38,i+.38],[n-.5]*2,color=INK,lw=1.1); assert (ok|(q.responders<int(np.ceil((K+1)/10)))).all() and (no|(q.responders>=n)).all()
        a.set_xticks(range(len(KS)),KS); panel(a,le,f'Hospital {h}',0,.045); a.set_xlabel('silence per responder (h)'); a.set_yticks(range(1,10)); a.set_xlim(-.6,len(KS)-.4)
    ax[0].set_ylabel('responders')
    f.legend(handles=[Line2D([],[],marker='o',ls='',color=C['blue'],ms=4.8,label='always certified',**DOT),Line2D([],[],marker='o',ls='',color=TINT['blue'],ms=4.8,label='sometimes',**DOT),Line2D([],[],marker='x',ls='',color=C['grey'],ms=3.4,mew=.9,label='never'),Line2D([],[],color=INK,lw=1.1,label='required')],loc='upper center',bbox_to_anchor=(.54,1.02),ncol=4,columnspacing=1,handletextpad=.3); save(f,'fig3_staffing')
def audit():
    f=plt.figure(figsize=(FULL,1.68)); a0=f.add_axes([.06,.24,.3,.66]); a1=f.add_axes([.385,.24,.3,.66],sharey=a0); a=f.add_axes([.75,.24,.245,.66],sharey=a0)
    order=[('unit','MICU'),('unit','SICU'),('unit','unknown'),('age','<50'),('age','50-64'),('age','65-79'),('age','80+'),('sex','female'),('sex','male')]; name={'unknown':'unit n/a'}
    for ax,le,h in ((a0,'a','A'),(a1,'b','B')):
        d=rd(f'subgroup_{h}_01234_gbm.csv'); d=d[d.alpha==.1]
        for i,(t,g) in enumerate(order):
            for cal,c,dx,mk in (('pooled','orange',-.17,'o'),('per-group','blue',.17,'s')):
                v=d[(d.attribute==t)&(d.group==g)&(d.calibration==cal)].miss.dropna(); ax.plot([i+dx]*2,[v.min(),v.max()],color=C[c],lw=1.3,alpha=.6); ax.plot(i+dx,v.mean(),mk,ms=4.4,color=C[c],**DOT,label={'pooled':'one threshold','per-group':'one per group'}[cal] if i==0 else None)
        ax.axhline(.1,color=INK,lw=.6,ls=(0,(4,2)),zorder=0); [ax.axvspan(z-.5,z+.5,color=PALE,lw=0,zorder=-1) for z in range(0,9,2)]; ax.set_xlim(-.5,8.5); ax.set_xticks(range(len(order)),[name.get(g,g) for _,g in order],rotation=45,ha='right',rotation_mode='anchor',fontsize=6.2); panel(ax,le,f'Hospital {h}, by subgroup',-.36 if h=='A' else 0)
    a0.set_ylabel('timely-miss rate'); a1.tick_params(labelleft=False); a1.legend(loc='upper right',handletextpad=.2)
    for s,c in (('A','blue'),('B','orange')):
        d=rd(f'transfer_{s}_01234_gbm.csv'); d=d[d.alpha==.1]; t='B' if s=='A' else 'A'; l=d[d.calibration=='local'].groupby('n_local').miss.mean(); v=d[d.calibration=='source'].miss
        a.plot(range(1,len(l)+1),l.values,'-o',ms=4.2,color=C[c],**DOT); a.plot([0,0],[v.min(),v.max()],color=C[c],lw=1.3,alpha=.6); a.plot(0,v.mean(),'D',ms=4.4,color=C[c],**DOT,label=f'trained in {s}, used in {t}')
    a.axhline(.1,color=INK,lw=.6,ls=(0,(4,2)),zorder=0); a.set_xticks(range(len(l)+1),['none']+[str(x) for x in l.index]); a.set_xlabel('local septic stays'); a.set_ylim(0,.34); a.legend(loc='upper right',handletextpad=.2); panel(a,'c','Moving between hospitals',-.3); save(f,'fig4_audit')
if __name__=='__main__':
    os.makedirs(O,exist_ok=True); [globals()[x]() for x in (sys.argv[1:] or ['mechanism','phase','staffing','audit'])]
