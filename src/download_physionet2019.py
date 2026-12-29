"""Download the PhysioNet/CinC Challenge 2019 training sets from the official open S3 mirror."""
import sys,os,re,hashlib,urllib.request,urllib.parse
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter
OUT=sys.argv[1]; B='https://physionet-open.s3.amazonaws.com/'
S=requests.Session(); S.mount('https://',HTTPAdapter(pool_connections=48,pool_maxsize=48,max_retries=5))
def listing(prefix):
    tok=None; out=[]
    while True:
        p={'list-type':'2','prefix':prefix,'max-keys':'1000'}
        if tok: p['continuation-token']=tok
        t=S.get(B,params=p,timeout=60).text
        out+=re.findall(r'<Key>([^<]+)</Key>.*?<ETag>&quot;([0-9a-f]+)&quot;</ETag>',t)
        m=re.search(r'<NextContinuationToken>([^<]+)<',t)
        if not m: return out
        tok=m.group(1).replace('&amp;','&')
def get(a):
    k,etag=a; s='A' if 'setA' in k else 'B'; f=os.path.join(OUT,'raw_'+s,os.path.basename(k))
    if os.path.exists(f) and os.path.getsize(f)>0: return 0
    r=S.get(B+urllib.parse.quote(k),timeout=60); r.raise_for_status()
    if hashlib.md5(r.content).hexdigest()!=etag: raise IOError('checksum '+k)
    open(f,'wb').write(r.content); return 1
for s in 'AB':
    os.makedirs(os.path.join(OUT,'raw_'+s),exist_ok=True)
    L=[x for x in listing(f'challenge-2019/1.0.0/training/training_set{s}/') if x[0].endswith('.psv')]
    print(s,'files',len(L),flush=True)
    with ThreadPoolExecutor(48) as ex: n=sum(ex.map(get,L))
    print(s,'downloaded',n,'on disk',len(os.listdir(os.path.join(OUT,'raw_'+s))),flush=True)
