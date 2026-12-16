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
W=[1,3,5,15,30];L=[0,1,3,5];H=[1,3,5,10,15,30,60]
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

LEAD=pathlib.Path('results/currency_flow/lead_residual_20261216/lead_candidates.csv')
pool=pd.read_csv(LEAD)
features=[]
# Re-use preselected feature family from prior lead-lag research. Direction is
# re-estimated independently for each binary expiry from TRAIN only.
for _,m in pool.iterrows():
 s,w,l,k=m.symbol,int(m.window),int(m.lag),m.kind
 x,_=feature(s,w,l,k);features.append((f'{s}_{k}_w{w}_l{l}',x))
# True USDJPY pressure and direct price momentum controls.
P=[('EURUSD','EURJPY',-1,-1),('GBPUSD','GBPJPY',-1,-1),('AUDUSD','AUDJPY',-1,-1),('NZDUSD','NZDJPY',-1,-1),('USDCHF','CHFJPY',1,-1),('USDCAD','CADJPY',1,-1)]
for w in [1,3,5,10,15,30,60]:
 u=np.column_stack([a*ret(np.log(data[s].Close.reindex(ix)),w) for s,j,a,b in P])
 j=np.column_stack([b*ret(np.log(data[j].Close.reindex(ix)),w) for s,j,a,b in P])
 for k in [3,6]:
  U=u[:,:k];J=j[:,:k];ok=np.isfinite(U).all(1)&np.isfinite(J).all(1)
  for ratio in [2/3,1]:
   bull=((U>0).sum(1)>=k*ratio)&((J<0).sum(1)>=k*ratio)
   bear=((U<0).sum(1)>=k*ratio)&((J>0).sum(1)>=k*ratio)
   x=np.where(ok,np.select([bull,bear],[1,-1],0),np.nan)
   features.append((f'both_k{k}_w{w}_agree{ratio:.3f}',x))
 features.append((f'direct_w{w}',ret(cl,w)))
# Binary ties separately; conservative assumed tie loses. 1.8/1.9 gross
# payout are hypothetical, not specified platform rates.
def met(v):
 n=len(v);win=int((v>1e-7).sum());loss=int((v< -1e-7).sum());ties=n-win-loss
 return dict(n=n,wins=win,losses=loss,ties=ties,win_pct=100*win/n if n else np.nan,win_pct_no_ties=100*win/(win+loss) if win+loss else np.nan,net_per_100_stakes_p18=(1.8*win-n)*100/n if n else np.nan,net_per_100_stakes_p19=(1.9*win-n)*100/n if n else np.nan)
rows=[];models={}
for name,x in features:
 train=x[(split==0)&np.isfinite(x)&(np.abs(x)>0)]
 if not len(train):continue
 # strength indicator discrete +/-1 uses single threshold
 qs=[.70,.85,.95] if not name.startswith('both_') else [0]
 for q in qs:
  thr=np.quantile(np.abs(train),q)
  for h in H:
   # Compare direction using only training trades and conservative ties.
   a,sign,p=simulate(x,1,h,thr)
   trainp=p[split[a[:,1]]==0]
   if len(trainp)<100:continue
   d=1 if (trainp>1e-7).sum()>=(trainp< -1e-7).sum() else -1
   p=p*d;sign=sign*d
   model=f'{name}_h{h}_q{q}'
   for i,period in enumerate(phase):
    rows.append(dict(model=model,feature=name,horizon=h,quantile=q,threshold=thr,direction=d,period=period,**met(p[split[a[:,1]]==i])))
   models[model]=(a,sign,p)
r=pd.DataFrame(rows);r.to_csv(O/'binary_grid.csv.gz',index=False,compression={'method':'gzip','mtime':0})
# Only choose by validation; train min and validation min 200. One per
# expiry. Separately preserve all selected trade rows.
t=r[r.period=='train'][['model','n']].rename(columns={'n':'train_n'})
v=r[r.period=='validation'].merge(t,on='model')
v=v[(v.n>=200)&(v.train_n>=200)].sort_values(['win_pct','n'],ascending=False)
chosen=v.groupby('horizon',sort=True).head(1)
sel=r[r.model.isin(chosen.model)].sort_values(['horizon','period'])
sel.to_csv(O/'binary_selected.csv',index=False)
recs=[]
for name in chosen.model:
 a,sign,p=models[name]
 recs.append(pd.DataFrame(dict(model=name,signal=ix[a[:,0]],entry=ix[a[:,1]],expiry=ix[a[:,2]],direction=sign,entry_price=op[a[:,1]],expiry_price=op[a[:,2]],result=np.where(p>1e-7,'win',np.where(p< -1e-7,'loss','tie')),period=np.array(phase)[split[a[:,1]]])))
d=pd.concat(recs);d.to_csv(O/'binary_selected_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('feature count',len(features),'variants',r.model.nunique(),'chosen',len(chosen),'selected trades',len(d))
print(sel[['model','horizon','period','n','wins','losses','ties','win_pct','net_per_100_stakes_p18','net_per_100_stakes_p19']].to_string(index=False))
# Baseline previous selected fixed and adaptive models: inspect their exact
# existing trade records, no retraining.
base=[]
for f in ['selected_trades.csv.gz','adaptive_trades.csv.gz']:
 a=pd.read_csv(LEAD.parent/f)
 for (m,period),g in a.groupby(['model','period']):
  base.append(dict(model=m,period=period,**met(g.gross_pips.to_numpy())))
pd.DataFrame(base).to_csv(O/'prior_binary.csv',index=False)
