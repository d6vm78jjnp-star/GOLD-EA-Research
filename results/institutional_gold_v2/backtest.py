import pandas as pd,numpy as np,zipfile,pathlib
from numba import njit
out=pathlib.Path('results/institutional_gold_v2');out.mkdir(parents=True,exist_ok=True)
@njit
def sim(o,h,l,c,ts,signal,atr,sl,tp,hold):
 last=-1; n=0;w=0;g=0.;loss=0.;eq=0.;peak=0.;dd=0.
 for i in range(100,len(c)-hold-1):
  d=signal[i]
  if d==0 or i<=last or ts[i+1]-ts[i]!=60:continue
  entry=o[i+1];stop=entry-d*sl*atr[i];target=entry+d*tp*atr[i];exit=c[i+hold];j=i+hold
  for k in range(i+1,i+hold+1):
   if ts[k]-ts[k-1]!=60:exit=o[k];j=k;break
   if (d==1 and l[k]<=stop) or (d==-1 and h[k]>=stop):exit=min(stop,o[k]) if d==1 else max(stop,o[k]);j=k;break
   if (d==1 and h[k]>=target) or (d==-1 and l[k]<=target):exit=target;j=k;break
  last=j;v=(d*(exit-entry)-.30)*150;n+=1;w+=v>0;g+=max(v,0);loss+=max(-v,0);eq+=v;peak=max(peak,eq);dd=max(dd,peak-eq)
 return n,w,g,loss,eq,dd
rows=[]
for year in range(2020,2026):
 with zipfile.ZipFile(f'histdata_raw/DAT_ASCII_XAUUSD_M1_{year}.zip') as z:
  a=pd.read_csv(z.open(next(x for x in z.namelist() if x.upper().endswith('.CSV'))),sep=';',header=None,names=['time','o','h','l','c','v'])
 a.time=pd.to_datetime(a.time,format='%Y%m%d %H%M%S');a=a.sort_values('time').drop_duplicates('time').reset_index(drop=True)
 o,h,l,c=[a[x].to_numpy(float) for x in ['o','h','l','c']];ts=a.time.astype('int64').to_numpy()//10**9
 atr=(a.h-a.l).shift().rolling(20).mean();ema=a.c.ewm(span=60,adjust=False).mean();slope=ema-ema.shift(15)
 hi=a.h.shift().rolling(20).max();lo=a.l.shift().rolling(20).min();body=a.c-a.o
 for threshold in [1.,1.5,2.]:
  impulse=np.select([(a.c>hi)&(body>threshold*atr),(a.c<lo)&(-body>threshold*atr)],[1,-1],0)
  sweep=np.select([(a.l<lo)&(a.c>lo)&(body>threshold*atr),(a.h>hi)&(a.c<hi)&(-body>threshold*atr)],[1,-1],0)
  for name,base in [('impulse',impulse),('absorption_proxy',sweep)]:
   for filt in ['none','trend']:
    sig=base if filt=='none' else np.where(((base==1)&(slope>0))|((base==-1)&(slope<0)),base,0)
    sig=np.where(atr>=.3,sig,0)
    for sl,tp in [(1.5,3),(2,4),(2,6),(3,6)]:
     for hold in [30,60]:
      r=sim(o,h,l,c,ts,sig,atr.to_numpy(),sl,tp,hold);rows.append([year,name,threshold,filt,sl,tp,hold,*r,len(a)])
 pd.DataFrame(rows,columns=['year','mode','threshold','filter','sl','tp','hold','trades','wins','gross_profit','gross_loss','net','closed_dd','bars']).to_csv(out/'annual.csv',index=False)
