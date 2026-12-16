"""Lead/lag of cross rates and metals vs executable-proxy USDJPY future movement.
Pinned HF dataset, source hashes reported, OHLC only, assumed costs.
"""
import pathlib,hashlib,itertools,os
import numpy as np,pandas as pd
O=pathlib.Path(__file__).parent;D=pathlib.Path('alt_data')
pairs='EURUSD GBPUSD AUDUSD NZDUSD USDCHF USDCAD USDJPY EURGBP EURAUD EURNZD EURCHF EURCAD EURJPY GBPAUD GBPNZD GBPCHF GBPCAD GBPJPY AUDNZD AUDCHF AUDCAD AUDJPY NZDCHF NZDCAD NZDJPY CADCHF CADJPY CHFJPY XAUUSD XAGUSD'.split()
data={};audit=[]
for s in pairs:
 p=D/(s+'.parquet')
 if not p.exists():continue
 q=pd.read_parquet(p).set_index('Time').sort_index()
 assert q.index.is_unique and (q.index.second==0).all() and q.index.tz is not None
 assert q.Low.gt(0).all() and (q.Low<=q[['Open','Close']].min(axis=1)).all() and (q.High>=q[['Open','Close']].max(axis=1)).all()
 data[s]=q
 audit.append(dict(symbol=s,rows=len(q),start=q.index.min(),end=q.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
pd.DataFrame(audit).to_csv(O/'coverage.csv',index=False)
q=data['USDJPY'];ix=pd.date_range(q.index.min(),q.index.max(),freq='min',tz='UTC');n=len(ix)
ts=ix.asi8//60000000000
cut1=pd.Timestamp('2026-02-01',tz='UTC');cut2=pd.Timestamp('2026-04-01',tz='UTC')
split=np.select([ix<cut1,ix<cut2],[0,1],2);phase=['train','validation','test']
op=q.Open.reindex(ix).to_numpy();cl=np.log(q.Close.reindex(ix))
targetvalid=q.Close.reindex(ix).notna().astype(int)
W=[1,3,5,15,30];L=[0,1,3,5];H=[1,3,5,10,15,30]
def ret(c,w):return (c.diff(w)).where(c.notna().rolling(w+1).sum()==w+1).to_numpy()
def shift(x,l):
 if not l:return x
 v=np.full(len(x),np.nan);v[l:]=x[:-l];return v
rd={w:ret(cl,w) for w in W}
ys={}
for h in H:
 y=np.full(n,np.nan);y[:-h-1]=(op[h+1:]-op[1:-h])*100
 v=targetvalid.rolling(h+2).sum().shift(-h-1).to_numpy()==h+2
 y[~v]=np.nan
 same=np.r_[split[h+1:]==split[:-h-1],np.zeros(h+1,bool)]
 y[~same]=np.nan
 ys[h]=y
def corr(x,y,z):
 z=z&np.isfinite(x)&np.isfinite(y)
 a=x[z];b=y[z]
 if len(a)<100:return len(a),np.nan
 a=a-a.mean();b=b-b.mean()
 den=np.sqrt(np.dot(a,a)*np.dot(b,b))
 return len(a),np.dot(a,b)/den if den>0 else np.nan
def feature(s,w,l,kind):
 x=shift(ret(np.log(data[s].Close.reindex(ix)),w),l)
 if kind=='raw':return x,None
 # Remove both USDJPY return for same historical interval and current interval,
 # estimating regression from train only; no test data used in coefficient.
 a=rd[w];b=shift(a,l);cols=[a] if not l else [a,b]
 z=np.isfinite(x)&np.isfinite(a)&np.isfinite(b);tr=z&(split==0)
 mat=np.column_stack([np.ones(n),*cols])
 beta=np.linalg.lstsq(mat[tr],x[tr],rcond=None)[0]
 return np.where(z,x-mat@beta,np.nan),beta
def simulate(x,d,h,thr):
 signal=np.where(np.isfinite(x)&(np.abs(x)>=thr),np.sign(np.nan_to_num(x))*d,0).astype(int)
 idx=np.flatnonzero((signal!=0)&np.r_[True,signal[1:]!=signal[:-1]])
 chosen=[];next_i=-1
 for i in idx:
  e=i+1;j=e+h
  if e<next_i or e>=n or not np.isfinite(op[e]):continue
  next_i=j
  if j>=n or not np.isfinite(ys[h][i]):continue
  chosen.append((i,e,j))
 a=np.array(chosen,dtype=int).reshape(-1,3)
 return a, signal[a[:,0]],ys[h][a[:,0]]*signal[a[:,0]]
def metric(v,c):
 p=v-c; win=p[p>0].sum(); loss=-p[p<0].sum()
 eq=np.r_[0,np.cumsum(p)]*10
 return dict(n=len(p),pf=win/loss if loss else np.nan,net_jpy=p.sum()*10,win_pct=100*(p>0).mean() if len(p) else np.nan,closed_dd_jpy=(np.maximum.accumulate(eq)-eq).max())

pool=pd.read_csv(O/'lead_candidates.csv')
tr=[];records=[]
for _,m in pool.iterrows():
 s,w,l,k,h=m.symbol,int(m.window),int(m.lag),m.kind,int(m.horizon)
 x,_=feature(s,w,l,k);train=x[(split==0)&np.isfinite(x)]
 for days in [1,3,5,10,20]:
  # A label for signal i becomes known at open i+h+1. Conservative
  # shift h+1 so correlation at t contains only exits at/before open t.
  roll=pd.Series(x).rolling(days*1440,min_periods=max(300,days*144)).corr(pd.Series(ys[h])).shift(h+1).to_numpy()
  score=np.where(np.abs(roll)>=.02,x*np.sign(roll),np.nan)
  for pct in [.85,.95]:
   thr=np.quantile(np.abs(train),pct);a,sign,p=simulate(score,1,h,thr)
   model=f'{s}_{k}_w{w}_l{l}_h{h}_days{days}_q{pct}'
   for i,period in enumerate(phase):
    z=split[a[:,1]]==i
    for c in [0,1,2.4]:
     tr.append(dict(model=model,kind=k,days=days,threshold=thr,period=period,cost_pips=c,**metric(p[z],c)))
   records.append(pd.DataFrame(dict(model=model,signal=ix[a[:,0]],entry=ix[a[:,1]],exit=ix[a[:,2]],direction=sign,entry_price=op[a[:,1]],exit_price=op[a[:,2]],gross_pips=p,net_jpy=(p-2.4)*10,period=np.array(phase)[split[a[:,1]]])))
r=pd.DataFrame(tr);r.to_csv(O/'adaptive_grid.csv',index=False)
v=r[(r.period=='validation')&(r.cost_pips==2.4)&(r.n>=100)].sort_values('pf',ascending=False)
sel=r[r.model==v.iloc[0].model] if len(v) else r.iloc[:0]
sel.to_csv(O/'adaptive_selected.csv',index=False)
rec=pd.concat(records);rec=rec[rec.model.isin(sel.model.unique())]
rec.to_csv(O/'adaptive_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print(sel.to_string(index=False))
