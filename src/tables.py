"""LaTeX tables and number macros, written straight from results/*.csv (nothing is typed by hand)."""
import os,glob,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(H,'..','results'); O=os.path.join(H,'..','tables'); os.makedirs(O,exist_ok=True)
rd=lambda f: pd.read_csv(os.path.join(R,f)); ex=lambda f: os.path.exists(os.path.join(R,f)); N={}
def put(n,s): open(os.path.join(O,n+'.tex'),'w',encoding='utf-8').write(s); print(n)
def pct(x): return f'{100*x:+.1f}'.replace('-','$-$')
def main_all():
    d=pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R,'main_*.csv'))]); K0=dict(A=6,B=6,V=10,E=6); q=pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R,'alt_*.csv'))]); q=q[(q.k==q.cohort.map(K0))&q.rule.isin(['timer','rounds','record'])]; q=q.merge(d[['cohort','H','h']].drop_duplicates('cohort'),on='cohort'); d=pd.concat([d,q]); d=d.drop_duplicates(['cohort','model','seed','H','h','k','alpha','rule'])
    b=d[d.rule=='naive_crc'][['cohort','model','seed','alpha','alarms_per_day']].rename(columns={'alarms_per_day':'base'}); d=d.merge(b,on=['cohort','model','seed','alpha']); d['rel']=d.alarms_per_day/d.base-1; return d
D=main_all(); CO=[c for c in 'ABVE' if ((D.cohort==c)&(D.model=='gbm')).any()]; CN=dict(A='Sepsis, hospital A',B='Sepsis, hospital B',V='Hypotension, surgery',E='Hypotension, ICU')
RU=[('stateless_then_snooze','Calibrate, then snooze','none'),('naive_crc','CRC on the snoozed loss','none'),('crc_c_stability','CRC-C (bootstrap stability)','estimated'),('grid_corrected_crc','Grid-corrected CRC','mean'),('ltt_mean_10','LTT, converted to the mean','mean'),('rounds','Fixed rounds','mean'),('timer','Timer, no scores','mean'),('envelope_crc','CRC on the envelope (ours)','mean'),('ltt_bonferroni','LTT, Bonferroni','PAC'),('ltt_sequential','LTT, fixed sequence','PAC')]
def cell(q,al):
    if not len(q) or q.feasible.mean()<.01: return ['--','--','--']
    f=q.feasible.mean(); m=q.miss.mean(); s=f'{m:.3f}'; s=s if f>.999 else s+f'$^{{{100*f:.0f}\\%}}$'
    u=24 if q.cohort.iloc[0] in 'VE' else 1; return [s,f'{q.alarms_per_day.mean()/u:.2f}',pct(q.rel.mean())]
def t_main(al=.1,name='main'):
    L=['\\begin{tabular}{ll'+'rrr'*len(CO)+'}','\\toprule',' & '+''.join(f' & \\multicolumn{{3}}{{c}}{{{CN[c]}}}' for c in CO)+' \\\\',''.join(f'\\cmidrule(lr){{{3+3*i}-{5+3*i}}}' for i in range(len(CO))),'Rule & Guarantee'+' & miss & alarms & $\\Delta$\\%'*len(CO)+' \\\\','\\midrule']
    for r,n,g in RU:
        if r in('grid_corrected_crc','ltt_bonferroni'): L.append('\\midrule')
        x=[]
        for c in CO: x+=cell(D[(D.cohort==c)&(D.model=='gbm')&(D.alpha==al)&(D.rule==r)],al)
        L.append(f'{n} & {g} & '+' & '.join(x)+' \\\\')
    put(name,'\n'.join(L+['\\bottomrule','\\end{tabular}']))
    for c in CO:
        for r in ('envelope_crc','naive_crc','crc_c_stability','ltt_mean_10','window_crc','ltt_sequential','ltt_bonferroni','stateless_then_snooze','envelope_pac','timer','rounds','record'):
            q=D[(D.cohort==c)&(D.model=='gbm')&(D.alpha==al)&(D.rule==r)]; N[f'{c}/{r}/a{al}']=dict(miss=q.miss.mean(),miss_max=q.miss.max(),alarms=q.alarms_per_day.mean(),rel=q.rel.mean(),precision=q.precision.mean(),lead=q.lead_h.mean(),feasible=q.feasible.mean(),n_cal=q.n_cal.mean())
MN=dict(news='Early-warning score',map='Mean pressure only',lr='Logistic regression',gbm='Gradient boosting',gru='GRU',tcn='TCN',transformer='Transformer',text='BERT-mini on text')
def t_scorers(al=.1):
    q=pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R,'calib_*.csv'))]); L=['\\begin{tabular}{llrrrrrr}','\\toprule','Cohort & Risk model & AUROC & AUPRC & ECE & ECE$_{\\mathrm{P}}$ & miss & $\\Delta$\\% \\\\']
    for c in 'ABVE':
        x=q[q.cohort==c]
        if not len(x): continue
        L.append('\\midrule')
        for i,m in enumerate([m for m in MN if (x.model==m).any()]):
            z=x[x.model==m]; e=D[(D.cohort==c)&(D.model==m)&(D.alpha==al)&(D.rule=='envelope_crc')]; er=z.ece_raw.astype(float).mean()
            L.append((CN[c] if i==0 else '')+f' & {MN[m]} & {z.auroc.mean():.3f} & {z.auprc.mean():.3f} & '+('--' if er!=er else f'{er:.3f}')+f' & {z.ece_platt.mean():.3f} & '+(f'{e.miss.mean():.3f} & {pct(e.rel.mean())}' if len(e) else '-- & --')+' \\\\')
            N[f'{c}/{m}/seeds']=[int(z.seed.nunique()),int(e.seed.nunique())]
    put('scorers','\n'.join(L+['\\bottomrule','\\end{tabular}']))
def t_ref(al=.1):
    L=['\\begin{tabular}{lrrrrrr}','\\toprule',' & & false & \\multicolumn{2}{c}{caught in time by} & \\multicolumn{2}{c}{per patient-day} \\\\','$\\beta$ & miss & direct & direct & referral & direct & referral \\\\']
    for c in 'AB':
        f=f'referral_{c}_01234_gbm.csv'
        if not ex(f): continue
        d=rd(f); d=d[d.alpha==al].groupby('beta').mean(numeric_only=True); L+=['\\midrule',f'\\multicolumn{{7}}{{l}}{{{CN[c]}}} \\\\']
        for b,r in d.iterrows(): L.append(f'{b:.2f} & {r.miss:.3f} & {r.false_direct_per_free_stay:.3f} & {r.direct_timely:.3f} & {r.referral_only_timely:.3f} & {r.direct_per_day:.2f} & {r.referral_per_day:.2f} \\\\')
    put('referral','\n'.join(L+['\\bottomrule','\\end{tabular}']))
def t_adv():
    d=pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(R,'advfinal_*.csv'))); ms=[10,100,400]; hist={10:29,100:344,400:1394}; ns=[50,100,200]   # history steps before the window for k=6
    L=['\\begin{tabular}{l'+'rrr'*3+'}','\\toprule','Thresholds'+''.join(f' & \\multicolumn{{3}}{{c}}{{{m}}}' for m in ms)+' \\\\','History (steps, $k=6$)'+''.join(f' & \\multicolumn{{3}}{{c}}{{{hist[m]:,}}}' for m in ms)+' \\\\',''.join(f'\\cmidrule(lr){{{2+3*i}-{4+3*i}}}' for i in range(3)),'Calibration events $n$'+''.join(f' & {n}' for _ in ms for n in ns)+' \\\\','\\midrule']
    for r,nm in (('naive_crc','CRC on the snoozed loss'),('crc_c','CRC-C (bootstrap stability)'),('envelope_crc','CRC on the envelope (ours)')): L.append(nm+''.join(f' & {d[(d.n==n)&(d.m==m)&(d.rule==r)].risk.iloc[0]:.3f}' for m in ms for n in ns)+' \\\\')
    N['adversarial']=d.to_dict('records'); put('adversarial','\n'.join(L+['\\bottomrule','\\end{tabular}']))
def t_window(al=.1):
    fs=[f for f in ('sweep_win.csv','sweep_win_B.csv') if ex(f)]
    if not fs: return
    d=pd.concat(rd(f) for f in fs); d=d[d.alpha==al]; b=d[d.rule=='naive_crc'][['cohort','seed','H','h','k','alarms_per_day']].rename(columns={'alarms_per_day':'base'}); d=d.merge(b,on=['cohort','seed','H','h','k']); d['rel']=d.alarms_per_day/d.base-1
    L=['\\begin{tabular}{rrrrrrrrr}','\\toprule','$H$ & $h$ & $k$ & \\multicolumn{2}{c}{calibrate, then snooze} & \\multicolumn{2}{c}{window} & \\multicolumn{2}{c}{envelope} \\\\',' & & & miss & $\\Delta$\\% & miss & $\\Delta$\\% & miss & $\\Delta$\\% \\\\','\\midrule']
    for (H_,h,k),g in d.groupby(['H','h','k']): L.append(f'{H_} & {h} & {k}'+''.join(f' & {g[g.rule==r].miss.mean():.3f} & {pct(g[g.rule==r].rel.mean())}' for r in ('stateless_then_snooze','window_crc','envelope_crc'))+' \\\\')
    put('windows','\n'.join(L+['\\bottomrule','\\end{tabular}']))
def t_ncal(al=.1):
    L=['\\begin{tabular}{lrrrrrr}','\\toprule']
    d=rd('ncal_A_01234_gbm.csv'); d=d[d.alpha==al]; ns=sorted(d.n.unique()); L+=['Calibration events & '+' & '.join(map(str,ns))+' \\\\','\\midrule']
    for r,n in (('naive_crc','CRC on the snoozed loss'),('envelope_crc','CRC on the envelope (ours)'),('ltt_bonferroni','LTT, Bonferroni')):
        g=d[d.rule==r].groupby('n'); f=g.feasible.mean(); a=g.alarms_per_day.mean(); L.append(n+' & '+' & '.join('--' if f[x]==0 else f'{a[x]:.2f}' for x in ns)+' \\\\')
    put('ncal','\n'.join(L+['\\bottomrule','\\end{tabular}']))
def t_dismiss(al=.1):
    d=pd.concat(rd(f'dismiss_{c}_gbm.csv') for c in CO); d=d[d.alpha==al]; po=('fixed','break','random','worst')
    L=['\\begin{tabular}{llrrrrr}','\\toprule',' & & \\multicolumn{4}{c}{missed, by how silences end} & alarms \\\\\\cmidrule(lr){3-6}','Cohort & Threshold from & at $k$ & higher score & random & worst & at $k$ \\\\']
    for c in CO:
        L.append('\\midrule'); u=24 if c in 'VE' else 1
        for i,(r,n) in enumerate((('naive','snoozed loss'),('envelope','envelope'),('any','envelope of the worst policy'),('window','shortened window'))):
            q=d[(d.cohort==c)&(d.rule==r)].groupby('policy')[['miss','alarms_per_day']].mean(); L.append((CN[c] if i==0 else '')+f' & {n} & '+' & '.join(f'{q.miss[p]:.3f}' for p in po)+f' & {q.alarms_per_day.fixed/u:.2f} \\\\'); N[f'dismiss/{c}/{r}']={p:float(q.miss[p]) for p in po}|{'alarms_'+p:float(q.alarms_per_day[p]/u) for p in po[:3]}
    put('dismiss','\n'.join(L+['\\bottomrule','\\end{tabular}']))
if __name__=='__main__':
    t_dismiss(); t_main(); t_main(.05,'main_a05'); t_main(.2,'main_a20'); t_scorers(); t_ref(); t_adv(); t_window(); t_ncal()
    import json; json.dump(N,open(os.path.join(R,'numbers.json'),'w'),indent=1,default=float)
