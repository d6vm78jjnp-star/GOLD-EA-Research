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
rows=[];features={}
for s in data:
 if s=='USDJPY':continue
 for w,l in itertools.product(W,L):
  # compute once; loops over horizons
  raw,_=feature(s,w,l,'raw');res,beta=feature(s,w,l,'residual')
  for kind,x in [('raw',raw),('residual',res)]:
   for h in H:
    y=ys[h];r=dict(symbol=s,window=w,lag=l,kind=kind,horizon=h)
    for i,p in enumerate(phase):
     k,c=corr(x,y,split==i);r[p+'_n']=k;r[p+'_corr']=c
    rows.append(r)
 print('scanned',s,flush=True)
r=pd.DataFrame(rows)
r.to_csv(O/'correlations.csv.gz',index=False,compression={'method':'gzip','mtime':0})
# Discovery selection: train sign fixed; validation same sign required.
# Test correlation excluded from all selection and thresholds.
r['direction']=np.sign(r.train_corr)
r['val_aligned']=r.validation_corr*r.direction
r['train_abs']=r.train_corr.abs()
c=r[(r.train_abs>=.02)&(r.val_aligned>=.01)&(r.train_n>=10000)&(r.validation_n>=10000)].copy()
# within each kind, rank on validation and select distinct symbols, ceiling 8.
pool=[]
for kind in ['raw','residual']:
 for _,g in c[c.kind==kind].sort_values('val_aligned',ascending=False).groupby('symbol',sort=False):
  pool.append(g.iloc[0])
pool=pd.DataFrame(pool)
if len(pool):pool=pool.sort_values('val_aligned',ascending=False).groupby('kind').head(8)
else:raise RuntimeError('No stable train/validation lead feature')
pool.to_csv(O/'lead_candidates.csv',index=False)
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
tr=[];records=[];daily=[]
for _,m in pool.iterrows():
 s,w,l,k,h,d=m.symbol,int(m.window),int(m.lag),m.kind,int(m.horizon),int(m.direction)
 x,b=feature(s,w,l,k);train=x[(split==0)&np.isfinite(x)]
 for pct in [.70,.85,.95]:
  thr=np.quantile(np.abs(train),pct);a,sign,p=simulate(x,d,h,thr)
  model=f'{s}_{k}_w{w}_l{l}_h{h}_q{pct}'
  for i,period in enumerate(phase):
   mask=split[a[:,1]]==i
   for cost in [0,1,2.4]:
    tr.append(dict(model=model,symbol=s,kind=k,window=w,lag=l,horizon=h,quantile=pct,threshold=thr,direction=d,period=period,cost_pips=cost,**metric(p[mask],cost)))
  records.append(pd.DataFrame(dict(model=model,signal=ix[a[:,0]],entry=ix[a[:,1]],exit=ix[a[:,2]],direction=sign,entry_price=op[a[:,1]],exit_price=op[a[:,2]],gross_pips=p,net_jpy=(p-2.4)*10,period=np.array(phase)[split[a[:,1]]])))
m=pd.DataFrame(tr);m.to_csv(O/'trade_grid.csv',index=False)
selected=[]
for kind in ['raw','residual']:
 a=m[(m.kind==kind)&(m.period=='validation')&(m.cost_pips==2.4)&(m.n>=100)].sort_values('pf',ascending=False)
 if len(a):
  best=a.iloc[0].model
  selected.append(m[m.model==best])
sel=pd.concat(selected);sel.to_csv(O/'selected.csv',index=False)
rec=pd.concat(records);rec=rec[rec.model.isin(sel.model.unique())]
rec.to_csv(O/'selected_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
for (model,period,day),p in rec.groupby(['model','period',rec.exit.dt.date]):
 daily.append(dict(model=model,period=period,day=day,**metric(p.gross_pips.to_numpy(),2.4)))
pd.DataFrame(daily).to_csv(O/'daily.csv',index=False)
print('symbols',len(data),'full grid rows',len(r),'candidates',len(pool),'trades',len(rec))
print(pool[['symbol','kind','window','lag','horizon','train_corr','validation_corr','test_corr']].to_string(index=False))
print(sel[sel.cost_pips==2.4].to_string(index=False))
