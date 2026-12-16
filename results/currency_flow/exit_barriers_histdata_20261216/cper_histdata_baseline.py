"""USDJPY CPER multi-timeframe replay using HistData generic ASCII BID M1.
M1/5/15/30/H1/H4/D1 UTC completed bars, entry next observed open. Assumed costs.
"""
import argparse, pathlib, zipfile, hashlib
import pandas as pd
import numpy as np
P=argparse.ArgumentParser();P.add_argument('--data',default='histdata_raw');P.add_argument('--out',default='hist_cper_out');P.add_argument('--years',nargs='+',default=[str(y) for y in range(2020,2026)]);a=P.parse_args()
D=pathlib.Path(a.data);O=pathlib.Path(a.out);O.mkdir(parents=True,exist_ok=True)
parts=[];cov=[]
for y in a.years:
 p=D/f'DAT_ASCII_USDJPY_M1_{y}.zip'
 with zipfile.ZipFile(p) as z:
  d=pd.concat([pd.read_csv(z.open(s),sep=';',names=['Time','Open','High','Low','Close','Volume']) for s in z.namelist() if s.upper().endswith('.CSV')],ignore_index=True)
 d.Time=pd.to_datetime(d.Time,format='%Y%m%d %H%M%S',utc=True)+pd.Timedelta(hours=5)
 d=d.set_index('Time').sort_index()
 raw_rows=len(d); duplicate_rows=int(d.index.duplicated(keep=False).sum()); d=d[~d.index.duplicated(keep=False)]
 assert d.index.is_unique and (d.index.second==0).all() and d.Low.gt(0).all() and d.Low.le(d[['Open','Close']].min(axis=1)).all() and d.High.ge(d[['Open','Close']].max(axis=1)).all()
 cov.append(dict(year=y,raw_rows=raw_rows,duplicate_rows_excluded=duplicate_rows,rows=len(d),start=d.index.min(),end=d.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 parts.append(d[['Open','High','Low','Close']])
d=pd.concat(parts).sort_index()
assert d.index.is_unique
pd.DataFrame(cov).to_csv(O/'coverage.csv',index=False)
def metrics(g,cost):
 v=g-cost; pos=v[v>0].sum();neg=-v[v<0].sum();eq=np.r_[0,np.cumsum(v)*10]
 return dict(trades=len(v),pf=pos/neg if neg else np.nan,win_pct=100*np.mean(v>0) if len(v) else np.nan,net_pips=v.sum(),net_jpy=v.sum()*10,closed_dd_jpy=(np.maximum.accumulate(eq)-eq).max())
rows=[];logs=[]
for tf in [1,5,15,30,60,240,1440]:
 b=d.resample(f'{tf}min',label='left',closed='left').agg(dict(Open='first',High='max',Low='min',Close='last')).dropna()
 b=b[(b.index>=d.index.min())&(b.index+pd.Timedelta(minutes=tf)<=d.index.max()+pd.Timedelta(minutes=1))]
 up=b.Close>b.High.shift(1).rolling(5).max();dn=b.Close<b.Low.shift(1).rolling(5).min()
 st=pd.Series(np.select([up,dn],[1.,-1.],default=np.nan),index=b.index).ffill().fillna(0)
 ev=st[(st!=0)&st.ne(st.shift(fill_value=0))]
 t=ev.index+pd.Timedelta(minutes=tf);j=d.index.searchsorted(t);ok=j<len(d)
 x=pd.DataFrame(dict(j=j[ok],side=ev.to_numpy()[ok],signal_close=t[ok])).drop_duplicates('j',keep='last');x=x[x.side.ne(x.side.shift())]
 idx=x.j.to_numpy();s=x.side.to_numpy()[:-1];e=idx[:-1];ex=idx[1:]
 gross=(d.Open.to_numpy()[ex]-d.Open.to_numpy()[e])*s*100
 assert np.all(d.index[e]>=pd.DatetimeIndex(x.signal_close.iloc[:-1])) and np.all(ex>e)
 year=d.index[e].year.to_numpy()
 for period,m in [('all',np.ones(len(e),bool))]+[(str(y),year==int(y)) for y in a.years]:
  for cost in [0.,1.,2.4]:rows.append(dict(tf_min=tf,period=period,cost_pips=cost,**metrics(gross[m],cost)))
 logs.append(pd.DataFrame(dict(tf_min=tf,signal_close=x.signal_close.iloc[:-1].to_numpy(),entry=d.index[e],exit=d.index[ex],side=s,entry_quote=d.Open.to_numpy()[e],exit_quote=d.Open.to_numpy()[ex],gross_pips=gross,net_1pip_jpy=(gross-1)*10,net_2_4pip_jpy=(gross-2.4)*10)))
 print(tf,'done',len(e),flush=True)
pd.DataFrame(rows).to_csv(O/'results.csv',index=False)
pd.concat(logs,ignore_index=True).to_csv(O/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('USDJPY M1',len(d),d.index.min(),d.index.max())
print(pd.DataFrame(rows).query('period=="all" and cost_pips==2.4').to_string(index=False))
