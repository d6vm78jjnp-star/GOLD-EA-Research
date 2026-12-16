"""New conditional-exit test. No synthetic price or future inputs.
Parquet: Yllvar pinned OHLCV, quote side unknown. HistData: M1 Bid OHLC, fixed EST.
Costs are hypothetical round-trip pips. Stop first on ambiguous intrabar barrier hits.
"""
import argparse, hashlib, itertools, pathlib, zipfile
import numpy as np
import pandas as pd
from numba import njit
P=argparse.ArgumentParser()
P.add_argument('--data',required=True);P.add_argument('--out',required=True);P.add_argument('--source',choices=['parquet','histdata'],default='parquet')
P.add_argument('--cuts',nargs=2,default=['2026-02-01','2026-04-01']);P.add_argument('--years',nargs='+',default=[str(y) for y in range(2020,2026)])
a=P.parse_args(); D=pathlib.Path(a.data);O=pathlib.Path(a.out);O.mkdir(exist_ok=True,parents=True)
pairs='USDJPY EURUSD EURJPY GBPUSD GBPJPY AUDUSD AUDJPY NZDUSD NZDJPY USDCHF CHFJPY USDCAD CADJPY'.split()
cuts=pd.to_datetime(a.cuts,utc=True)
coverage=[]
def load(s):
 if a.source=='parquet':
  p=D/(s+'.parquet');q=pd.read_parquet(p).set_index('Time').sort_index()[['Open','High','Low','Close']]
  coverage.append(dict(symbol=s,file=p.name,rows=len(q),start=q.index.min(),end=q.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 else:
  parts=[]
  for yr in a.years:
   p=D/f'DAT_ASCII_{s}_M1_{yr}.zip'
   with zipfile.ZipFile(p) as z:
    files=[x for x in z.namelist() if x.upper().endswith('.CSV')]
    if not files:raise ValueError(p)
    pp=[]
    for f in files:
     q=pd.read_csv(z.open(f),sep=';',header=None,names=['Time','Open','High','Low','Close','Volume'])
     q.Time=pd.to_datetime(q.Time,format='%Y%m%d %H%M%S',errors='raise',utc=True)+pd.Timedelta(hours=5)
     pp.append(q.set_index('Time')[['Open','High','Low','Close']])
    q=pd.concat(pp).sort_index(); raw_rows=len(q); duplicate_rows=int(q.index.duplicated(keep=False).sum());q=q[~q.index.duplicated(keep=False)]
    coverage.append(dict(symbol=s,file=p.name,raw_rows=raw_rows,duplicate_rows_excluded=duplicate_rows,rows=len(q),start=q.index.min(),end=q.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    parts.append(q)
  q=pd.concat(parts).sort_index()
 if not(q.index.is_unique and q.index.tz is not None and (q.index.second==0).all() and q.notna().all().all() and (q.Low>0).all() and q.Low.le(q[['Open','Close']].min(axis=1)).all() and q.High.ge(q[['Open','Close']].max(axis=1)).all()):raise ValueError('invalid data '+s)
 return q
q=load('USDJPY');ix=pd.date_range(q.index.min(),q.index.max(),freq='min',tz='UTC');n=len(ix)
bar=q.reindex(ix);op,hi,lo,cl=[bar[c].to_numpy() for c in ['Open','High','Low','Close']]
phase=np.searchsorted(cuts.asi8,ix.asi8,side='right').astype(np.int8); phase_names=['train','validation','test']
endidx=np.array([ix.searchsorted(cuts[0]),ix.searchsorted(cuts[1]),n])
nextobs=np.full(n+1,n,np.int64);nextobs[:n]=np.where(np.isfinite(op),np.arange(n),n);nextobs=np.minimum.accumulate(nextobs[::-1])[::-1]
log={s:np.log(load(s).Close.reindex(ix)) for s in pairs[1:]}
pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False)
def ret(s,w):
 z=log[s];return z.diff(w).where(z.notna().rolling(w+1,min_periods=w+1).sum()==w+1).to_numpy()
def cper(b):
 up=b.Close>b.High.shift(1).rolling(5).max();dn=b.Close<b.Low.shift(1).rolling(5).min()
 ev=pd.Series(np.select([up,dn],[1.,-1.],default=np.nan),index=b.index)
 return ev.groupby(b.Close.isna().cumsum()).ffill().fillna(0).where(b.Close.notna(),0)
m1=cper(bar).to_numpy()
b5=bar.resample('5min',closed='left',label='right').agg(Open=('Open','first'),High=('High','max'),Low=('Low','min'),Close=('Close','last'),Count=('Close','count'))
b5.loc[b5.Count!=5,['Open','High','Low','Close']]=np.nan
# m5 bucket timestamp is its closing time. M1 t closes at t+1; align at that clock.
m5=cper(b5).reindex(ix+pd.Timedelta(minutes=1),method='ffill').fillna(0).to_numpy()
align=np.where(m1==m5,m1,0)
sma=bar.Close.rolling(4,min_periods=4).mean()
prev_diff=bar.Close.shift(1)-sma.shift(1);diff=bar.Close-sma
reclaim=np.select([(prev_diff<=0)&(diff>0),(prev_diff>=0)&(diff<0)],[1,-1],0)
tr=np.maximum.reduce([hi-lo,np.abs(hi-bar.Close.shift(1).to_numpy()),np.abs(lo-bar.Close.shift(1).to_numpy())])
atr=pd.Series(tr,index=ix).rolling(30,min_periods=30).mean().shift(1).to_numpy()*100
def edge(s):return (s!=0)&np.r_[True,s[1:]!=s[:-1]]
@njit
def execute(cands,sig,flow,both_lost,op,hi,lo,atr,phase,endidx,nextobs,hold,sl,tp,exitmode,atr_mode,latency):
 # Event -> open after confirmed minute. Gap cancels new order, existing exposure exits next available open.
 size=len(cands);ee=np.empty(size,np.int64);xx=np.empty(size,np.int64);tt=np.empty(size,np.int64)
 ss=np.empty(size,np.int8);qq=np.empty(size);px=np.empty(size);reason=np.empty(size,np.int8);mae=np.empty(size);mfe=np.empty(size)
 k=0;last=-1;n=len(op)
 for t in cands:
  en=t+1+latency
  end=endidx[phase[t]]
  if en>=n or en>=end or en<last or en+hold>=end or not np.isfinite(op[en]):continue
  s=sig[t];p=op[en];stop=sl;target=tp
  if atr_mode:
   if not np.isfinite(atr[t]):continue
   stop=max(3.,atr[t]*sl);target=stop*tp
  worst=0.;best=0.;xp=0.;re=0;x=-1
  for i in range(en,min(en+hold+1,n)):
   if i>=end:break
   if not np.isfinite(op[i]):
    j=nextobs[i]
    if j<end:
     x=j;xp=op[j];re=4;d=s*(xp-p)*100;worst=min(worst,d);best=max(best,d)
    break
   # Exit at open when scheduled, or when condition had failed on prior close.
   if i==en+hold or (i>en and ((exitmode==1 and flow[i-1]!=s) or (exitmode==2 and ((both_lost[i-1] & (1 if s==1 else 2))==0 or flow[i-1]==-s)))):
    x=i;xp=op[i];re=3 if i==en+hold else 2
    d=s*(xp-p)*100;worst=min(worst,d);best=max(best,d);break
   g=s*(op[i]-p)*100
   top=(hi[i]-p)*100 if s==1 else (p-lo[i])*100
   bot=(lo[i]-p)*100 if s==1 else (p-hi[i])*100
   # Intrabar ambiguity: stop first. For gap through stop use actual open.
   if stop>0 and g<=-stop:
    x=i;xp=op[i];re=-1;worst=min(worst,g);break
   if target>0 and g>=target:
    x=i;xp=p+s*target/100;re=1;best=max(best,target);break
   if stop>0 and bot<=-stop:
    x=i;xp=p-s*stop/100;re=-1;worst=min(worst,-stop);break
   if target>0 and top>=target:
    x=i;xp=p+s*target/100;re=1;best=max(best,target);worst=min(worst,bot);break
   worst=min(worst,bot);best=max(best,top)
  if x<0:continue # outcome unobservable within phase (boundary censoring)
  ee[k]=en;xx[k]=x;tt[k]=t;ss[k]=s;px[k]=xp;qq[k]=s*(xp-p)*100;reason[k]=re;mae[k]=worst;mfe[k]=best;k+=1
  last=x+1 # no second fill in same minute, even if first exits at open
 return tt[:k],ee[:k],xx[:k],ss[:k],px[:k],qq[:k],reason[:k],mae[:k],mfe[:k]
exits=[
 ('fixed30',30,0.,0.,0,False),('fixed60',60,0.,0.,0,False),
 ('either_end',120,0.,0.,1,False),('both_end',120,0.,0.,2,False),
 ('SL6_TP12',120,6.,12.,0,False),('SL12_TP24',120,12.,24.,0,False),
 ('SL20_TP40',120,20.,40.,0,False),('SL6_TP12_either',120,6.,12.,1,False),
 ('SL12_TP24_both',120,12.,24.,2,False),('ATR3_R2',120,3.,2.,0,True),
 ('ATR5_R2_both',120,5.,2.,2,True),('SL12_TP12',120,12.,12.,0,False)]
def stats(g,cost):
 v=g-cost; pos=v[v>0].sum();neg=-v[v<0].sum();eq=np.r_[0,np.cumsum(v)*10]
 return dict(trades=len(v),pf=pos/neg if neg>0 else np.nan,win_pct=np.mean(v>0)*100 if len(v) else np.nan,net_jpy=v.sum()*10,closed_dd_jpy=(np.maximum.accumulate(eq)-eq).max())
rows=[];best={};stored={};allconfigs=0
def evaluate(family,w,k,s,fl,bl):
 global allconfigs
 c=np.flatnonzero(edge(s))
 for ex in exits:
  name,h,sl,tp,em,am=ex
  if family=='CPER_MA4_control' and em:continue
  allconfigs+=1
  t,e,x,sd,p,g,re,ma, mf=execute(c,s,fl,bl,op,hi,lo,atr,phase,endidx,nextobs,h,sl,tp,em,am,0)
  key=(family,w,k,name)
  res={}
  for ph,pn in enumerate(phase_names):
   mask=phase[t]==ph
   for cost in [0.,1.,2.4]:
    z=stats(g[mask],cost);rows.append(dict(family=family,lookback=w,agree=k,exit=name,phase=pn,cost_pips=cost,**z));res[ph,cost]=z
  v=res[1,2.4];tr=res[0,2.4]
  if min(v['trades'],tr['trades'])>=100 and np.isfinite(v['pf']):
   # validation ranking only; no test selection
   if family not in best or v['pf']>best[family][0]:
    best[family]=(v['pf'],key);stored[family]=(s.copy(),fl.copy(),bl.copy(),ex)
# CPER-only MA4 benchmark
control=np.where(align==reclaim,reclaim,0).astype(np.int8)
evaluate('CPER_MA4_control',0,0,control,align.astype(np.int8),align.astype(np.int8))
for w in [5,15,30,60]:
 r={s:ret(s,w) for s in pairs[1:]}
 u=np.column_stack([-r['EURUSD'],-r['GBPUSD'],-r['AUDUSD'],-r['NZDUSD'],r['USDCHF'],r['USDCAD']])
 j=np.column_stack([-r['EURJPY'],-r['GBPJPY'],-r['AUDJPY'],-r['NZDJPY'],-r['CHFJPY'],-r['CADJPY']])
 valid=np.isfinite(u).all(axis=1)&np.isfinite(j).all(axis=1)
 for k in [4,5,6]:
  ub=(u>0).sum(1)>=k;us=(u<0).sum(1)>=k;jb=(j>0).sum(1)>=k;js=(j<0).sum(1)>=k
  flow=np.select([valid&ub&js,valid&us&jb],[1,-1],0).astype(np.int8)
  # Decay only when both sides no longer support the original direction. Opposite flow forces exit.
  # Bitmask: 1 = long supported by at least one leg, 2 = short supported.
  # Both fail only if neither supporting leg survives; opposite full state exits.
  bl=(valid&(ub|js)).astype(np.int8)+2*(valid&(us|jb)).astype(np.int8)
  s2=np.where(flow==align,flow,0).astype(np.int8)
  s3=np.where(flow==reclaim,flow,0).astype(np.int8)
  s4=np.where(s2==reclaim,s2,0).astype(np.int8)
  for f,s in [('flow_start',flow),('flow_CPER_M1M5',s2),('flow_MA4_reclaim',s3),('flow_CPER_MA4_reclaim',s4)]:
   evaluate(f,w,k,s,flow,bl)
 print('window',w,'done',flush=True)
df=pd.DataFrame(rows);df.to_csv(O/'grid.csv',index=False)
selected=[];logs=[]
for fam,(_,key) in best.items():
 s,fl,bl,ex=stored[fam];name,h,sl,tp,em,am=ex
 for lag in [0,1]:
  t,e,x,sd,p,g,re,ma,mf=execute(np.flatnonzero(edge(s)),s,fl,bl,op,hi,lo,atr,phase,endidx,nextobs,h,sl,tp,em,am,lag)
  assert np.all(e>t) and np.all(x>=e) and np.all(e[1:]>x[:-1]) and np.allclose(g,(p-op[e])*sd*100)
  for ph,pn in enumerate(phase_names):
   for cost in [0.,1.,2.4]:
    selected.append(dict(family=fam,lookback=key[1],agree=key[2],exit=name,phase=pn,lag_min=lag,cost_pips=cost,**stats(g[phase[t]==ph],cost)))
  logs.append(pd.DataFrame(dict(family=fam,lookback=key[1],agree=key[2],exit_type=name,lag_min=lag,phase=np.array(phase_names)[phase[t]],signal=ix[t],entry=ix[e],exit=ix[x],side=sd,entry_price=op[e],exit_price=p,gross_pips=g,net_2_4pips_jpy=(g-2.4)*10,exit_reason=re,mae_proxy_pips=ma,mfe_proxy_pips=mf)))
sel=pd.DataFrame(selected);sel.to_csv(O/'selected.csv',index=False)
trades=pd.concat(logs,ignore_index=True);trades.to_csv(O/'selected_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('CONFIGS',allconfigs,'OBSERVED USDJPY',len(q),'TRADE LOG',len(trades))
print(sel.query('cost_pips==2.4 and lag_min==0').to_string(index=False))
