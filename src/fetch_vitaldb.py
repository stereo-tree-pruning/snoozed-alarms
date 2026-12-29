"""Stream VitalDB (PhysioNet copy, CC BY 4.0) recordings with an arterial line, keep 1-minute vital signs, delete the raw file."""
import sys,os,hashlib,tempfile,numpy as np,pandas as pd,requests,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
D=sys.argv[1]; NMAX=int(sys.argv[2]); B='https://physionet-open.s3.amazonaws.com/vitaldb/1.0.0/vital_files/'
TR=['Solar8000/ART_MBP','Solar8000/ART_SBP','Solar8000/ART_DBP','Solar8000/HR','Solar8000/PLETH_SPO2','Solar8000/ETCO2','Solar8000/BT','Solar8000/RR_CO2','BIS/BIS','Primus/EXP_SEVO','Primus/EXP_DES','Orchestra/PPF20_CE','Orchestra/RFTN20_CE']
def one(a):
    i,sha=a; o=os.path.join(D,'min',f'{i:04d}.npy')
    if os.path.exists(o): return i,'have'
    import vitaldb
    p=None
    try:
        for k in range(4):
            try:
                b=requests.get(B+f'{i:04d}.vital',timeout=90).content
                if hashlib.sha256(b).hexdigest()==sha: break
            except requests.RequestException: b=b''
        else: return i,'checksum'
        fd,p=tempfile.mkstemp(suffix='.vital'); os.write(fd,b); os.close(fd)
        x=vitaldb.VitalFile(p,TR).to_numpy(TR,2)   # 2-second grid
        m=x[:,0]; n=len(x)//30
        if n<30: return i,'short'
        mbp=x[:,0]; bad=(mbp<20)|(mbp>200); x[bad,:3]=np.nan   # line flush, zeroing, disconnection
        with np.errstate(all='ignore'):
            import warnings; warnings.simplefilter('ignore')
            y=np.nanmedian(x[:n*30].reshape(n,30,-1),1).astype(np.float32)
        np.save(o,y); return i,'ok %.2f'%np.isfinite(y[:,0]).mean()
    except Exception as e: return i,'ERR '+repr(e)[:100]
    finally:
        if p and os.path.exists(p): os.remove(p)
if __name__=='__main__':
    os.makedirs(os.path.join(D,'min'),exist_ok=True)
    c=pd.read_csv(os.path.join(D,'clinical_data.csv'),encoding='utf-8-sig'); sh={l.split()[1].lstrip('*'):l.split()[0] for l in open(os.path.join(D,'SHA256SUMS.txt'))}
    c=c[c.aline1.notna()&(pd.to_numeric(c.age,errors='coerce')>=18)]; ids=c.caseid.sample(frac=1,random_state=0).tolist()[:NMAX]; print('eligible',len(c),'taking',len(ids),flush=True)
    with ProcessPoolExecutor(8) as ex:
        F=[ex.submit(one,(i,sh.get(f'vital_files/{i:04d}.vital'))) for i in ids]
        for n,f in enumerate(as_completed(F)):
            r=f.result()
            if n<6 or n%100==0 or 'ERR' in r[1] or r[1]=='checksum': print(n,*r,flush=True)
    print('finished',len(os.listdir(os.path.join(D,'min'))),flush=True)
