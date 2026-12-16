"""USDJPY cross-network, ATR-normalized breadth/acceleration and local ridge study.
Source pinned to Yllvar/fx-historical-data revision; compare coverage file hashes.
M1 source OHLCV, quote side unknown, NOT Bid/Ask. UTC; no forward fill of prices.
Run python study.py --data /path/to/alt_data --out output
"""
import argparse, hashlib, itertools, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings('ignore',category=RuntimeWarning)
P=argparse.ArgumentParser()
P.add_argument('--data',required=True);P.add_argument('--out',required=True)
p=P.parse_args(); D=Path(p.data); O=Path(p.out);O.mkdir(parents=True,exist_ok=True)
pairs='EURUSD GBPUSD AUDUSD NZDUSD USDCHF USDCAD USDJPY EURGBP EURAUD EURNZD EURCHF EURCAD EURJPY GBPAUD GBPNZD GBPCHF GBPCAD GBPJPY AUDNZD AUDCHF AUDCAD AUDJPY NZDCHF NZDCAD NZDJPY CADCHF CADJPY CHFJPY XAUUSD'.split()
curr='USD JPY EUR GBP AUD NZD CHF CAD'.split(); common=curr[2:]
data={}; coverage=[]
for s in pairs:
 f=D/(s+'.parquet');d=pd.read_parquet(f).set_index('Time').sort_index()
 assert d.index.is_unique and d.index.tz is not None and (d.index.second==0).all()
 assert d.Low.gt(0).all() and d.Low.le(d[['Open','Close']].min(axis=1)).all() and d.High.ge(d[['Open','Close']].max(axis=1)).all()
 data[s]=d
 coverage.append(dict(symbol=s,rows=len(d),start=d.index.min(),end=d.index.max(),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False)
q=data['USDJPY']; ix=pd.date_range(q.index.min(),q.index.max(),freq='min',tz='UTC'); n=len(ix)
cuts=[pd.Timestamp('2026-02-01',tz='UTC'),pd.Timestamp('2026-04-01',tz='UTC')]
phase=np.select([ix<cuts[0],ix<cuts[1]],[0,1],2); names=['train','validation','test']
endidx=[ix.searchsorted(cuts[0]),ix.searchsorted(cuts[1]),n]
bar=q.reindex(ix); op=bar.Open.to_numpy(); hi=bar.High.to_numpy(); lo=bar.Low.to_numpy(); close=bar.Close.to_numpy()
observed=np.flatnonzero(np.isfinite(op))
next_obs=np.full(n+1,n,int); next_obs[:n]=np.where(np.isfinite(op),np.arange(n),n); next_obs=np.minimum.accumulate(next_obs[::-1])[::-1]
def shift(x,k): 
 z=np.full(x.shape,np.nan);z[k:]=x[:-k];return z
def logret(s,w):
 l=np.log(data[s].Close.reindex(ix)); return l.diff(w).where(l.notna().rolling(w+1,min_periods=w+1).sum().eq(w+1)).to_numpy()
def atr(s):
 b=data[s].reindex(ix); c=np.log(b.Close); h=np.log(b.High); l=np.log(b.Low)
 # True range, using only previous close if consecutive. 60 consecutive ranges, as of previous minute.
 t=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).where(c.notna()&c.shift().notna())
 return t.rolling(60,min_periods=60).mean().shift(1).to_numpy()
atrmap={s:atr(s) for s in pairs}
# CPER M1 direction with no prices forward-filled; sparse gaps reset 5-bar calculation and state.
up=bar.Close>bar.High.shift().rolling(5).max(); dn=bar.Close<bar.Low.shift().rolling(5).min()
events=pd.Series(np.select([up,dn],[1.,-1.],default=np.nan),index=ix)
groups=(~bar.Close.notna()).cumsum()
cper=events.groupby(groups).ffill().fillna(0).to_numpy()
# Graph fit: 27 observed edges, USDJPY omitted. Weighted least squares with fixed training median ATR.
edges=[s for s in pairs if s not in ('USDJPY','XAUUSD')]
A=np.zeros((len(edges),8))
for j,s in enumerate(edges):A[j,curr.index(s[:3])]=1;A[j,curr.index(s[3:])]=-1
assert np.linalg.matrix_rank(A)==7
scale=np.array([np.nanmedian(atrmap[s][phase==0]) for s in edges]); weights=1/scale
projection=np.linalg.pinv(A*weights[:,None]) * weights[None,:]
pd.DataFrame({'pair':edges,'train_median_lagged_log_atr':scale}).to_csv(O/'network_weights.csv',index=False)
def leg(s,x,w,r):
 a=x+s;b=s+x
 if a in r:return r[a], atrmap[a]
 return -r[b],atrmap[b]
def getlegs(cc,w,r):
 u=[];j=[];un=[];jn=[]
 for x in cc:
  a,aa=leg(x,'USD',w,r);b,bb=leg(x,'JPY',w,r)
  u.append(a);j.append(b);un.append(a/(aa*np.sqrt(w)));jn.append(b/(bb*np.sqrt(w)))
 return np.column_stack(u),np.column_stack(j),np.column_stack(un),np.column_stack(jn)
H=[1,3,5,10,15,30]
# Entry exactly next scheduled open (one-minute expiry). Exit next available open at or after horizon.
# Only scheduling-known split restrictions; if unforeseen gap runs across split/end, flag as censored.
target={}
for h in H:
 e=np.arange(n)+1; planned=e+h
 valid=(planned<n)&(e<n)
 valid&=planned<np.take(endidx,phase)
 x=np.full(n,n,int);x[valid]=next_obs[planned[valid]]
 valid&=x<n
 valid&=x<np.take(endidx,phase)
 # entry open missing => canceled order.
 valid&=np.r_[np.isfinite(op[1:]),False]
 target[h]=(e,x,valid)
def trades(signal,h,latency=0):
 sig=np.nan_to_num(signal).astype(np.int8); cand=np.flatnonzero((sig!=0)&np.r_[True,sig[1:]!=sig[:-1]])
 e,x,valid=target[h]
 if latency:
  e=np.arange(n)+1+latency; plan=e+h; vv=plan<n; x=np.full(n,n,int); x[vv]=next_obs[plan[vv]]
  valid=vv&(x<np.take(endidx,phase))&(plan<np.take(endidx,phase))
  valid&=np.r_[np.isfinite(op[1+latency:]),np.zeros(1+latency,bool)]
 cand=cand[valid[cand]]
 chosen=[];last=-1
 for t in cand:
  if e[t]<last:continue
  chosen.append(t);last=x[t]
 t=np.asarray(chosen,int); en=e[t];ex=x[t]
 d=sig[t];gross=(op[ex]-op[en])*d*100
 assert np.all(en>t) and np.all(ex>en) and np.all(en[1:]>=ex[:-1])
 return t,en,ex,d,gross
def metrics(gross,cost):
 v=gross-cost; n=len(v);g=v[v>0].sum();l=-v[v<0].sum(); equity=np.r_[0,np.cumsum(v)*10]
 return dict(n=n,pf=g/l if l else np.nan,win_pct=100*np.mean(v>0) if n else np.nan,net_jpy=v.sum()*10,closed_dd_jpy=(np.maximum.accumulate(equity)-equity).max())
def stat(rows,cond,model,h,tr,latency=0):
 t,en,ex,d,g=tr
 for i,name in enumerate(names):
  z=phase[t]==i
  for cost in [0.,1.,2.4]:
   rows.append(dict(model=model,configuration=cond,hold=h,latency_min=latency,phase=name,cost_pips=cost,**metrics(g[z],cost)))
def save_trades(tr,model,cond,h,latency=0):
 t,en,ex,d,g=tr
 # Actual observed OHLC adverse/favorable extremes while held; proxy, includes gaps in data.
 ad=[];fav=[]
 for a,b,s in zip(en,ex,d):
  l=min(np.nanmin(lo[a:b]),op[b]);h_=max(np.nanmax(hi[a:b]),op[b])
  ad.append(min(0,(l-op[a])*100 if s==1 else (op[a]-h_)*100))
  fav.append(max(0,(h_-op[a])*100 if s==1 else (op[a]-l)*100))
 return pd.DataFrame(dict(model=model,configuration=cond,hold=h,latency_min=latency,phase=np.array(names)[phase[t]],signal_bar_open=ix[t],entry=ix[en],exit=ix[ex],side=d,entry_quote=op[en],exit_quote=op[ex],elapsed_minutes=ex-en,gross_pips=g,net_1pip_jpy=(g-1)*10,net_2_4pip_jpy=(g-2.4)*10,min_observed_adverse_pips=ad,max_observed_favorable_pips=fav))
# Store signal configurations compactly only until each window complete; retain selected signals later via re-creation.
W=[1,3,5,10,15,30,60]; rows=[]; audit=[]; model_features={}; best={}; chosen_signals={}
def update_best(model,key,h,sig,tr):
 t,en,ex,d,g=tr
 v=g[phase[t]==1]; trn=g[phase[t]==0]
 m=metrics(v,2.4);tm=metrics(trn,2.4)
 # rank validation only: minimum 100 validation and train trades, nonnan PF
 if m['n']>=100 and tm['n']>=100 and np.isfinite(m['pf']):
  score=m['pf']
  if model not in best or score>best[model][0]:
   best[model]=(score,key,h,tr);chosen_signals[model]=sig.copy()
def evalsig(model,key,h,sig):
 tr=trades(sig,h);stat(rows,key,model,h,tr);update_best(model,key,h,sig,tr)
for w in W:
 r={s:logret(s,w) for s in pairs}; mat=np.column_stack([r[s] for s in edges]); net=mat@projection.T
 full=np.isfinite(mat).all(axis=1)
 network_delta=net[:,0]-net[:,1]
 uq,jq,un,jn=getlegs(common,w,r)
 # raw difference across triangles is contemporaneous USDJPY return, audit on all complete pairs.
 tri=np.mean(uq-jq,axis=1); market=r['USDJPY']
 for i,ph in enumerate(names):
  z=np.isfinite(tri)&np.isfinite(market)&(phase==i)
  for h in [0,*H]:
   if h==0:y=market
   else:
    e,x,valid=target[h];y=np.full(n,np.nan);y[valid]=np.log(op[x[valid]]/op[e[valid]])
   zz=z&np.isfinite(y)
   audit.append(dict(window=w,phase=ph,horizon=h,n=int(zz.sum()),triangle_corr=np.corrcoef(tri[zz],y[zz])[0,1],network_corr=np.corrcoef(network_delta[zz&full],y[zz&full])[0,1]))
 # Model features are normalized signed legs, raw graph strengths, breadth and cross dispersion.
 diff=(np.mean(un,axis=1)-np.mean(jn,axis=1))
 netnorm=net/(np.asarray([np.nanmedian(atrmap['USDJPY'][phase==0])])*np.sqrt(w))
 gold=r['XAUUSD']/(atrmap['XAUUSD']*np.sqrt(w))
 # volume field used neither as true exchange volume nor volume-based feature.
 v=np.column_stack([np.mean(un,axis=1),np.mean(jn,axis=1),np.std(un,axis=1),np.std(jn,axis=1),
    np.mean(un>0,axis=1),np.mean(jn>0,axis=1),diff,diff-shift(diff,w),netnorm,
    gold, np.nanstd(mat/scale/np.sqrt(w),axis=1)])
 v[~(full&np.isfinite(un).all(axis=1)&np.isfinite(jn).all(axis=1))]=np.nan
 model_features[w]=v
 for k,qagree in itertools.product([3,4,5,6],[.5,2/3,5/6,1.]):
  a=un[:,:k]; b=jn[:,:k]; u=np.mean(a,axis=1); j=np.mean(b,axis=1); delta=u-j
  buy=(u>0)&(j<0)&(np.mean(a>0,axis=1)>=qagree)&(np.mean(b<0,axis=1)>=qagree)
  sell=(u<0)&(j>0)&(np.mean(a<0,axis=1)>=qagree)&(np.mean(b>0,axis=1)>=qagree)
  s=np.select([buy,sell],[1,-1],0)
  accel=(delta-shift(delta,w))*s
  # Acceleration is direction-specific, compare unfiltered, accelerating, decelerating trend,
  # and fade of a decelerating strong move. None uses future prices.
  for mode,sg in [('breadth',s),('accelerate',np.where(accel>0,s,0)),('decelerate',np.where(accel<0,s,0)),('fade',np.where(accel<0,-s,0))]:
   for cp in [0,1]:
    ss=np.where((cper==sg)| (cp==0),sg,0)
    key=f'w={w};k={k};agreement={qagree:.4f};mode={mode};CPER={cp}'
    for h in [3,10,30]:
     evalsig('ATR_'+mode,key,h,ss)
 # graph strength differential; strong opposite signs & growth or contraction.
 for mode in ['network','network_accel','network_fade']:
  s=np.select([(net[:,0]>0)&(net[:,1]<0),(net[:,0]<0)&(net[:,1]>0)],[1,-1],0)
  a=s*(network_delta-shift(network_delta,w))
  if mode=='network_accel':s=np.where(a>0,s,0)
  if mode=='network_fade':s=np.where(a<0,-s,0)
  for cp in [0,1]:
   ss=np.where((cper==s)|(cp==0),s,0)
   for h in H:evalsig(mode,f'w={w};CPER={cp}',h,ss)
 print('window',w,'done',flush=True)
pd.DataFrame(audit).to_csv(O/'triangles_and_lead.csv',index=False)
# Local supervised ridge: use fixed train period, no USDJPY features in cross-only model.
# Second model permits CPER and own returns as separately identified controls.
X=np.column_stack([model_features[w] for w in [1,5,15,60]])
target_features=np.column_stack([logret('USDJPY',w)/(atrmap['USDJPY']*np.sqrt(w)) for w in [1,5,15,60]]+[cper])
# Two target-only / cross-only / combined model variants; choose alpha, prediction threshold,
# horizon via validation only; train targets must mature strictly inside train.
for name,features in [('ridge_cross',X),('ridge_target',target_features),('ridge_combined',np.column_stack([X,target_features]))]:
 finite=np.isfinite(features).all(axis=1)
 for h in H:
  e,x,valid=target[h]; y=np.full(n,np.nan); y[valid]=(op[x[valid]]-op[e[valid]])*100
  train=finite&valid&(phase==0)
  for alpha in [10.,1000.]:
   mdl=make_pipeline(StandardScaler(),Ridge(alpha=alpha));mdl.fit(features[train],y[train])
   pred=np.full(n,np.nan);pred[finite]=mdl.predict(features[finite])
   for quantile in [.50,.80,.95]:
    thr=np.quantile(np.abs(pred[train]),quantile)
    sig=np.where(finite&(np.abs(pred)>=thr),np.sign(np.nan_to_num(pred)),0).astype(int)
    evalsig(name,f'alpha={alpha};q={quantile};threshold={thr:.8f}',h,sig)
 print(name,'done',flush=True)
pd.DataFrame(rows).to_csv(O/'grid.csv.gz',index=False,compression={'method':'gzip','mtime':0})
# selected model: report untouched-by-this-model test, delay stress, trade logs and observed adverse.
selected=[]; logs=[]
for model,(score,key,h,tr) in best.items():
 for lag in [0,1]:
  tt=tr if lag==0 else trades(chosen_signals[model],h,latency=lag)
  stat(selected,key,model,h,tt,lag)
  logs.append(save_trades(tt,model,key,h,lag))
pd.DataFrame(selected).to_csv(O/'selected.csv',index=False)
trade=pd.concat(logs,ignore_index=True)
trade.to_csv(O/'selected_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
trade['date']=pd.to_datetime(trade.exit,utc=True).dt.strftime('%Y-%m-%d')
trade['year']=pd.to_datetime(trade.exit,utc=True).dt.year
for freq in ['date','year']:
 trade.groupby(['model','phase','latency_min',freq],as_index=False).agg(n=('side','size'),net_jpy=('net_2_4pip_jpy','sum'),worst_observed_adverse_pips=('min_observed_adverse_pips','min')).to_csv(O/(freq+'.csv'),index=False)
# CPER-only reversal baseline. Actual complete calendar buckets with observed prices; no
# incomplete first/last bucket; missing M1 not filled. For D1, use UTC daily buckets.
baserows=[]; baselogs=[]
for tf in [1,5,15,30,60,240,1440]:
 rule=f'{tf}min'
 b=q.resample(rule,closed='left',label='left').agg(dict(Open='first',High='max',Low='min',Close='last')).dropna()
 b=b[(b.index>=ix[0])&(b.index+pd.Timedelta(minutes=tf)<=ix[-1]+pd.Timedelta(minutes=1))]
 u=b.Close>b.High.shift().rolling(5).max();d=b.Close<b.Low.shift().rolling(5).min()
 st=pd.Series(np.select([u,d],[1.,-1.],default=np.nan),index=b.index).ffill().fillna(0)
 ev=st[(st!=0)&(st!=st.shift(fill_value=0))]
 stamp=ev.index+pd.Timedelta(minutes=tf);j=q.index.searchsorted(stamp);ok=j<len(q);j=j[ok];s=ev.to_numpy()[ok]
 # drop simultaneous same execution due to gaps (keep latest direction);
 # consecutive states may then match, collapse implicit non-reversal.
 z=pd.DataFrame({'j':j,'s':s}).drop_duplicates('j',keep='last');z=z[z.s.ne(z.s.shift())]
 jj=z.j.to_numpy();ss=z.s.to_numpy()[:-1]
 en=jj[:-1];ex=jj[1:];entry=q.Open.to_numpy()[en];exit=q.Open.to_numpy()[ex]
 gross=(exit-entry)*ss*100
 ph=np.select([q.index[en]<cuts[0],q.index[en]<cuts[1]],[0,1],2)
 for phase_n,mask in [('all',np.ones(len(en),bool))]+[(name,ph==i) for i,name in enumerate(names)]:
  for cost in [0.,1.,2.4]:baserows.append(dict(timeframe_min=tf,phase=phase_n,cost_pips=cost,**metrics(gross[mask],cost)))
 baselogs.append(pd.DataFrame(dict(timeframe_min=tf,phase=np.array(names)[ph],entry=q.index[en],exit=q.index[ex],side=ss,entry_quote=entry,exit_quote=exit,gross_pips=gross,net_2_4pip_jpy=(gross-2.4)*10)))
pd.DataFrame(baserows).to_csv(O/'cper_baseline.csv',index=False)
pd.concat(baselogs,ignore_index=True).to_csv(O/'cper_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print(pd.DataFrame(selected).query('phase=="test" and cost_pips==2.4 and latency_min==0').sort_values('pf',ascending=False).to_string(index=False))
print('signals',len(rows)//9,'selected trade logs',len(trade),'raw rows',sum(x['rows'] for x in coverage),flush=True)
