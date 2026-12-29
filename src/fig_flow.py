"""Flow of Algorithm 1 on hospital A (gradient boosting, seed 0): real 0/1 losses of six calibration stays, the envelope and the selected threshold."""
from figures import *; from flow import Flow; import cohort as Co; from core import eval_snooze,envelope,crc,eval_window
c=Co.CFG['A']; H_,h_,k=c['H'],c['h'],c['k']; Sp,op,e,G,_=Co.load('A',0,'gbm',H=H_,h=h_); pos=np.flatnonzero(e-h_>=0); al=.1; W=H_-h_+1
cal=np.sort(np.random.default_rng(7).permutation(pos)[:len(pos)//2]); L=eval_snooze(Sp,op,e,G,k,H_,h_)[0][cal]; E=envelope(L); lo=eval_window(Sp,op,e,G,H_,h_,0)[cal]; hi=eval_window(Sp,op,e,G,H_,h_,k)[cal]; assert (lo<=L).all() and (E<=hi).all()
n=len(cal); r=(E.sum(0)+1)/(n+1); raw=(L.sum(0)+1)/(n+1); j=crc(E,al); print('n',n,'grid',len(G),'index',j,'risk',r[j],'non-monotone',(E!=L).any(1).sum()); m=len(G)
nm=np.flatnonzero((E!=L).any(1)); gain=(E!=L)[nm].sum(1); nm=nm[np.argsort(-gain,kind='stable')][:3]; first=E.argmax(1); mono=np.flatnonzero((E==L).all(1)&E.any(1)); mono=mono[[np.abs(first[mono]-q*m).argmin() for q in (.35,.6,.85)]]; row=sorted([*nm,*mono],key=lambda i:first[i])
OR,BL,AQ=C['orange'],C['blue'],C['aqua']; d=Flow(FULL,2.06); f=d.f; V=2.06
# rule
d.head(0,1.46,'a',f'{n} stays with sepsis')
for y,ic,t in ((1.62,'heart-monitor','risk score every hour'),(1.27,'alarm','alarm if score $\\geq\\lambda$'),(.92,'no-reminders',f'then silent for $k$ = {k} h')): d.icon(ic,.17,y,.22); d.text(.37,y,t,6.3,ha='left')
d.area(0,.08,1.46,.46,PALE); d.icon('hospital-bed',.17,.31,.22); d.text(.35,.31,'missed: no alarm from\n12 h to 3 h before onset',6,ha='left')
d.line((1.5,1.0),(1.7,1.0)); X0,WD,Y0,HT=1.78,1.62,.42,1.12
# losses of six stays
d.head(X0,WD,'b','Loss at every threshold'); a=f.add_axes([X0/FULL,Y0/V,WD/FULL,HT/V]); a.set_xlim(0,m); a.set_ylim(6,0); a.axis('off')
for y,i in enumerate(row):
    a.add_patch(plt.Rectangle((0,y+.14),m,.72,fc=TINT['grey'],lw=0))
    for v,co in ((E[i]>L[i],'#f3c3a0'),(L[i]>0,OR)):
        b=np.flatnonzero(np.diff(np.r_[0,v.astype(int),0]))
        for u,w in zip(b[::2],b[1::2]): a.add_patch(plt.Rectangle((u,y+.14),w-u,.72,fc=co,lw=0))
    a.add_patch(plt.Rectangle((0,y+.14),m,.72,fc='none',ec=EDGE,lw=.45,clip_on=False))
d.box(X0+.02,1.655,.1,.08,fc=OR,ec=EDGE,lw=.4); d.text(X0+.16,1.692,'missed',6,ha='left'); d.box(X0+.56,1.655,.1,.08,fc='#f3c3a0',ec=EDGE,lw=.4); d.text(X0+.7,1.692,'filled in: envelope $\\bar L$',6,ha='left')
d.text(X0+WD/2,.31,'threshold $\\lambda$, low to high',6.4); d.text(X0+WD/2,.15,'one row per stay, six of them shown',6,SEC); d.line((3.44,1.0),(3.64,1.0))
# mean curve
X1=4.02; d.head(3.72,1.6,'c','Average, compare with $\\mathbf{\\alpha}$'); a=f.add_axes([X1/FULL,Y0/V,1.24/FULL,1.3/V]); t=np.arange(m); q=slice(0,int(m*.62)); a.fill_between(t[:j+1],0,r[:j+1],color=TINT['blue'],lw=0); a.plot(t[q],r[q],color=INK,lw=1.3); a.axhline(al,color=BL,lw=.9,ls=(0,(4,2))); a.plot([j,j],[0,al],color=BL,lw=.9); a.plot(j,r[j],'o',ms=5,color=BL,zorder=5,**DOT)
a.set_xlim(0,m*.62); a.set_ylim(0,.3); a.set_yticks([0,.1,.2,.3]); a.set_xticks([j]); a.set_xticklabels(['$\\hat\\lambda$'],color=DARK['blue'],fontsize=7.6); a.tick_params(axis='x',pad=1); a.text(4,al+.008,'$\\alpha$ = 0.1',fontsize=6.4,color=DARK['blue'])
a.text(8,.262,r'$\frac{\sum\,\bar L_i(\lambda)+1}{n+1}$',fontsize=8,va='center'); d.text(X1+.62,.15,'highest $\\lambda$ not above $\\alpha$',6,SEC); d.line((5.32,1.0),(5.5,1.0))
# guarantee and sandwich
X2=5.56; d.head(X2,1.44,'d','Next patient'); d.icon('guarantee',X2+.13,1.6,.22); d.text(X2+.3,1.6,'alarm at $\\hat\\lambda$: missed with\nprobability at most $\\alpha$',6.2,ha='left')
d.text(X2,1.26,'why the envelope costs little:',6,SEC,'left'); s=.128
for y,o,t_ in ((1.02,0,'window $I$'),(.7,k,'$I^{\\mathregular{–}}$: first $k$ steps cut')):
    for u in range(W): d.box(X2+.01+s*u,y,s,.11,fc=C['aqua']+'88' if u>=o else 'white',ec=EDGE,lw=.45)
    d.text(X2,y-.08,t_,6,ha='left')
d.text(X2,.32,'missed on $I$ $\\leq L\\leq\\bar L$ $\\leq$ missed on $I^{\\mathregular{–}}$\n(both ends: rule without silence)',5.9,ha='left')
p=d.check(); print(*p,sep='\n'); save(f,'fig5_flow'); assert not p
