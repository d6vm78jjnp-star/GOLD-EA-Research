import urllib.request,zipfile,io,csv,collections,bisect,itertools
import numpy as np,pandas as pd
from pathlib import Path
out=Path('results/btc_js_replay');out.mkdir(parents=True,exist_ok=True)
rows=[]
for day in ['2025-01-15','2025-04-15','2025-07-15','2025-10-15','2026-01-15','2026-04-15']:
 url=f'https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{day}.zip'
 with urllib.request.urlopen(url,timeout=120) as r: b=r.read()
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  a=pd.read_csv(z.open(z.namelist()[0]),header=None,usecols=[0,1,2,5,6],names=['id','price','qty','time','maker'])
 a=a.sort_values('id').drop_duplicates('id');t=a.time.to_numpy(dtype=np.int64);t=t//1000 if t[0]>10**14 else t
 p=a.price.to_numpy(float);q=a.qty.to_numpy(float)*np.where(a.maker.astype(str).str.lower()=='true',-1,1)
 # Original JS uses event time E; archive only has trade time T.
 start=np.searchsorted(t,t-10,side='right');cum=np.r_[0.,np.cumsum(q)];vol=cum[1:]-cum[start];delta=p-p[start]
 sig=np.where((vol>1.5)&(delta>1.5),1,np.where((vol< -1.5)&(delta< -1.5),-1,0))
 ix=np.flatnonzero(sig)
 for cooldown,delay,tp,sl,cost in itertools.product([0,5000],[100,500,3000],[10,20],[10,20],[0,5,10,30]):
  last=-1;lastsignal=-10**15;v=[]
  for i in ix:
   if t[i]-lastsignal<=cooldown:continue
   lastsignal=t[i]
   j=np.searchsorted(t,t[i]+delay,side='left')
   if j<=last or j>=len(t):continue
   end=np.searchsorted(t,t[j]+30000,side='left')
   if end>=len(t):continue
   d=sig[i];moves=d*(p[j:end+1]-p[j]);hit=np.flatnonzero((moves>=tp)|(moves<=-sl));k=j+hit[0] if len(hit) else end
   last=k;v.append(d*(p[k]-p[j])-cost)
  x=np.array(v);rows.append([day,cooldown,delay,tp,sl,cost,len(x),int((x>0).sum()),x[x>0].sum(),-x[x<0].sum(),x.sum()])
 pd.DataFrame(rows,columns=['day','cooldown_ms','delay_ms','tp','sl','cost_usd','trades','wins','gross_profit','gross_loss','net_usd_per_btc']).to_csv(out/'results.csv',index=False)
