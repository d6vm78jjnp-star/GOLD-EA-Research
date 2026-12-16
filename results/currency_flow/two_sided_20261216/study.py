"""Two-sided USD/JPY pressure pilot, HF public forex OHLCV, not observed Bid/Ask.
Run with Python pandas numpy pyarrow, from repo root after download.py.
No live execution. Fixed UTC split 2026-03-01. All signals use completed M1.
"""
import hashlib, pathlib, itertools, numpy as np, pandas as pd
OUT=pathlib.Path(__file__).resolve().parent
D=pathlib.Path('alt_data')
PAIRS={'EUR':('EURUSD','EURJPY',-1,-1),'GBP':('GBPUSD','GBPJPY',-1,-1),'AUD':('AUDUSD','AUDJPY',-1,-1),'NZD':('NZDUSD','NZDJPY',-1,-1),'CHF':('USDCHF','CHFJPY',1,-1),'CAD':('USDCAD','CADJPY',1,-1)}
SETS={3:['EUR','GBP','AUD'],4:['EUR','GBP','AUD','NZD'],5:['EUR','GBP','AUD','NZD','CHF'],6:list(PAIRS)}
symbols=['USDJPY']+[v for pair in PAIRS.values() for v in pair[:2]]
raw={};audit=[]
for s in symbols:
 p=D/(s+'.parquet'); d=pd.read_parquet(p).set_index('Time').sort_index()
 assert d.index.is_unique and d.index.tz is not None and (d.index.second==0).all()
 assert (d.Low>0).all() and (d.Low<=d[['Open','Close']].min(axis=1)).all() and (d.High>=d[['Open','Close']].max(axis=1)).all()
 assert np.isfinite(d[['Open','High','Low','Close']].values).all()
 audit.append(dict(symbol=s,rows=len(d),first=d.index.min(),last=d.index.max(),gap_count=int((d.index.to_series().diff()>pd.Timedelta(minutes=1)).sum()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 raw[s]=d
pd.DataFrame(audit).to_csv(OUT/'coverage.csv',index=False)
# Common intersection, not forward-filled. Same timestamps for every candidate.
ix=raw['USDJPY'].index
for d in raw.values():ix=ix.intersection(d.index)
ix=ix.sort_values()
log=np.log(pd.DataFrame({s:d.Close.reindex(ix) for s,d in raw.items()}))
q=raw['USDJPY'].reindex(ix)
ts=ix.asi8//60_000_000_000
n=len(ix)
split=int(pd.Timestamp('2026-03-01',tz='UTC').value//60_000_000_000)
op=q.Open.values
def contiguous(w):
 a=np.zeros(n,bool);a[w:]=ts[w:]-ts[:-w]==w;return a
# CPER uses preceding 5 M1 highs/lows, present close, and resets on missing minute.
g=pd.Series(np.cumsum(np.r_[True,np.diff(ts)!=1]),index=ix)
hh=q.High.groupby(g).transform(lambda x:x.shift().rolling(5).max())
ll=q.Low.groupby(g).transform(lambda x:x.shift().rolling(5).min())
cp=pd.Series(np.select([q.Close>hh,q.Close<ll],[1,-1],0),index=ix)
cp=cp.replace(0,np.nan).groupby(g).ffill().fillna(0).values
# Entry is bar open after signal close (strict minute next), exit fixed 5/15/30/60 min later.
# No lookahead when starting trades. Censor if exit is missing or crosses fixed split/end.
def simulate(sig,h):
 idx=np.flatnonzero((sig!=0)&np.r_[True,sig[1:]!=sig[:-1]])
 idx=idx[(idx+1<n)]
 idx=idx[ts[idx+1]==ts[idx]+1]
 chosen=[];next_t=-1
 for i in idx:
  e=i+1
  if ts[e]<next_t:continue
  target=ts[e]+h;next_t=target
  if ts[e]<split<=target:continue
  j=e+h
  if j>=n or ts[j]!=target or j-e!=h:continue
  chosen.append((i,e,j))
 if not chosen:return np.empty((0,3),int),np.array([])
 arr=np.array(chosen); pips=(op[arr[:,2]]-op[arr[:,1]])*sig[arr[:,0]]*100
 return arr,pips

def calc(p,c):
 x=p-c; win=x[x>0].sum();loss=-x[x<0].sum();eq=np.r_[0,np.cumsum(x)]*10
 return dict(n=len(x),pf=win/loss if loss else np.nan,win_pct=100*np.mean(x>0) if len(x) else np.nan,net_jpy=10*sum(x),closed_dd_jpy=max(np.maximum.accumulate(eq)-eq))
rows=[];conditions={}
for w in [1,3,5,10,15,30,60]:
 ret=log.diff(w).values
 ok=contiguous(w)
 col={s:i for i,s in enumerate(log.columns)}
 direct=ret[:,col['USDJPY']]
 # The triangular return reconstructed below almost duplicates simultaneous USDJPY.
 U=np.stack([a*ret[:,col[u]] for u,j,a,b in PAIRS.values()],axis=1)
 J=np.stack([b*ret[:,col[j]] for u,j,a,b in PAIRS.values()],axis=1)
 for k,ratio in itertools.product(SETS,[.5,2/3,5/6,1.]):
  p=[list(PAIRS).index(s) for s in SETS[k]]
  u=U[:,p];j=J[:,p]
  bull=((u>0).sum(1)>=k*ratio)&((j<0).sum(1)>=k*ratio)&(u.mean(1)>0)&(j.mean(1)<0)
  bear=((u<0).sum(1)>=k*ratio)&((j>0).sum(1)>=k*ratio)&(u.mean(1)<0)&(j.mean(1)>0)
  # competing one-side and triangle controls
  usdonly=np.select([((u>0).sum(1)>=k*ratio)&(u.mean(1)>0),((u<0).sum(1)>=k*ratio)&(u.mean(1)<0)],[1,-1],0)
  jpyonly=np.select([((j<0).sum(1)>=k*ratio)&(j.mean(1)<0),((j>0).sum(1)>=k*ratio)&(j.mean(1)>0)],[1,-1],0)
  two=np.select([bull,bear],[1,-1],0)
  for typ,sig0 in [('both',two),('usd_only',usdonly),('jpy_only',jpyonly)]:
   for gate in [False,True]:
    sig=np.where(ok & ((cp==sig0) if gate else True),sig0,0)
    name=f'{typ}_k{k}_w{w}_ratio{ratio:.3f}_cper{int(gate)}'
    conditions[name]=sig.astype('int8')
 # direct momentum baseline on exact same common bars
 conditions[f'direct_w{w}']=np.where(ok,np.sign(np.nan_to_num(direct)),0).astype('int8')
 conditions[f'direct_w{w}_cper']=np.where(ok&(np.sign(direct)==cp),cp,0).astype('int8')
for name,sig in conditions.items():
 for h in [5,15,30,60]:
  a,p=simulate(sig,h)
  train=ts[a[:,1]]<split
  for period,mask in [('train',train),('test',~train)]:
   for cost in [0,1,2.4]:
    rows.append(dict(model=name,hold=h,period=period,cost_pips=cost,**calc(p[mask],cost)))
r=pd.DataFrame(rows);r.to_csv(OUT/'grid.csv.gz',index=False,compression={'method':'gzip','mtime':0})
# Only rank with training data, not test. Compare best training candidates by family with >=100 trades, at 2.4 pips.
sel=[]
for fam in ['both','usd_only','jpy_only','direct']:
 c=r[(r.period=='train')&(r.cost_pips==2.4)&r.model.str.startswith(fam+'_')&(r.n>=100)].sort_values(['pf','n'],ascending=False)
 if len(c):sel.append(c.iloc[0])
trades=[];daily=[];selected=[]
for c in sel:
 name=c.model;h=int(c.hold);a,p=simulate(conditions[name],h);sig=conditions[name]
 d=pd.DataFrame(dict(model=name,hold=h,signal=ix[a[:,0]],entry=ix[a[:,1]],exit=ix[a[:,2]],direction=sig[a[:,0]],entry_price=op[a[:,1]],exit_price=op[a[:,2]],gross_pips=p,net_jpy=(p-2.4)*10,period=np.where(ts[a[:,1]]<split,'train','test')))
 trades.append(d)
 for (period,day),v in d.groupby(['period',d.exit.dt.date]):
  daily.append(dict(model=name,period=period,day=day,**calc(v.gross_pips.values,2.4)))
 selected.append(r[(r.model==name)&(r.hold==h)])
pd.concat(selected).to_csv(OUT/'selected.csv',index=False)
pd.concat(trades).to_csv(OUT/'selected_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
pd.DataFrame(daily).to_csv(OUT/'daily.csv',index=False)
# Simultaneous triangle consistency vs forward relationship, split separately
lead=[]
for w,h in itertools.product([1,3,5,10,15,30,60],[1,3,5,10,15,30]):
 ret=log.diff(w)
 u=pd.concat([ret[a]*sa for a,b,sa,sb in PAIRS.values()],axis=1).mean(1)
 j=pd.concat([ret[b]*sb for a,b,sa,sb in PAIRS.values()],axis=1).mean(1)
 diff=(u-j).values;actual=ret.USDJPY.values
 future=np.full(n,np.nan);future[:-h]=log.USDJPY.values[h:]-log.USDJPY.values[:-h]
 valid=contiguous(w)&np.r_[ts[h:]-ts[:-h]==h,np.zeros(h,bool)]&np.isfinite(diff)&np.isfinite(future)
 for period,m in [('train',ts<split),('test',ts>=split)]:
  z=valid&m
  if period=='train':z &= ts+h<split
  lead.append(dict(w=w,h=h,period=period,n=z.sum(),same_corr=np.corrcoef(diff[z],actual[z])[0,1],future_corr=np.corrcoef(diff[z],future[z])[0,1]))
pd.DataFrame(lead).to_csv(OUT/'triangular_audit.csv',index=False)
print('common',n,ix.min(),ix.max(),'conditions',len(conditions),'configs',len(conditions)*4)
print(pd.concat(selected).query('cost_pips==2.4').to_string(index=False))
