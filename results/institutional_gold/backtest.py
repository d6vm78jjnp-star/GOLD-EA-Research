import pandas as pd,numpy as np,zipfile,pathlib
out=pathlib.Path('results/institutional_gold');out.mkdir(parents=True,exist_ok=True)
rows=[];trades=[]
for year in range(2020,2026):
 p=pathlib.Path(f'histdata_raw/DAT_ASCII_XAUUSD_M1_{year}.zip')
 with zipfile.ZipFile(p) as z:
  f=next(x for x in z.namelist() if x.upper().endswith('.CSV'))
  a=pd.read_csv(z.open(f),sep=';',header=None,names=['time','o','h','l','c','v'])
 a.time=pd.to_datetime(a.time,format='%Y%m%d %H%M%S');a=a.sort_values('time').drop_duplicates('time').reset_index(drop=True)
 a['hi']=a.h.shift().rolling(20).max();a['lo']=a.l.shift().rolling(20).min()
 a['trend']=pd.Series(np.select([a.c>a.h.shift().rolling(5).max(),a.c<a.l.shift().rolling(5).min()],[1,-1],default=np.nan)).ffill()
 sw=np.select([(a.l<a.lo)&(a.c>a.lo),(a.h>a.hi)&(a.c<a.hi)],[1,-1],default=0)
 for mode in ['sweep','cper']:
  for t in [5,15,30]:
   last=-1; pnl=[]
   for i in np.flatnonzero(sw):
    if i<=last or i<30 or i+t>=len(a) or (mode=='cper' and sw[i]!=a.trend.iloc[i]):continue
    if a.time.iloc[i+t]-a.time.iloc[i]!=pd.Timedelta(minutes=t):continue
    last=i+t;v=(sw[i]*(a.c.iloc[i+t]-a.o.iloc[i+1])-.30)*150;pnl.append(v);trades.append([year,mode,t,a.time.iloc[i+1],sw[i],v])
   x=np.array(pnl);eq=np.r_[0,x.cumsum()];loss=-x[x<0].sum()
   rows.append([year,mode,t,len(x),float((x>0).mean()) if len(x) else 0,x[x>0].sum()/loss if loss else np.nan,x.sum(),(np.maximum.accumulate(eq)-eq).max(),len(a)])
 pd.DataFrame(rows,columns=['year','mode','minutes','trades','win_rate','pf','net_jpy','closed_dd_jpy','bars']).to_csv(out/'annual.csv',index=False)
 pd.DataFrame(trades,columns=['year','mode','minutes','entry','direction','pnl_jpy']).to_csv(out/'trades.csv.gz',index=False)
