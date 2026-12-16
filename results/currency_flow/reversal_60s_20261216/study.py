"""60s direction forecast: excursion, rejection and cross-currency residual.
Run from repo root after acquiring pinned public OHLC parquet inputs (README).
"""
import pathlib,hashlib,itertools
import numpy as np,pandas as pd
O=pathlib.Path(__file__).parent;D=pathlib.Path("alt_data")
P=[('EURUSD','EURJPY',-1),('GBPUSD','GBPJPY',-1),('AUDUSD','AUDJPY',-1),('NZDUSD','NZDJPY',-1),('USDCHF','CHFJPY',1),('USDCAD','CADJPY',1)]
syms=['USDJPY','XAUUSD']+[v for u,j,a in P for v in (u,j)]
data={};coverage=[]
for s in syms:
 p=D/(s+'.parquet');q=pd.read_parquet(p).set_index('Time').sort_index()
 assert q.index.is_unique and q.index.tz is not None
 data[s]=q;coverage.append(dict(symbol=s,n=len(q),start=q.index.min(),end=q.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False)
def metrics(p):
 n=len(p);win=p>1e-8;ties=np.abs(p)<=1e-8;w=int(win.sum())
 bad=np.flatnonzero(np.r_[True,win,True]);streak=int(np.diff(bad).max()-1) if len(bad)>1 else 0
 return dict(n=n,wins=w,losses=int(n-w-ties.sum()),ties=int(ties.sum()),win_pct=100*w/n if n else np.nan,max_loss_streak=streak,net_per100_at1p8=100*(1.8*w-n)/n if n else np.nan)
rows=[];selected=[];records=[];parameters=[]
for s in ['XAUUSD','USDJPY']:
 d=data[s];ix=pd.date_range(d.index.min(),d.index.max(),freq='min',tz='UTC');q=d.reindex(ix);C=q.Close
 phase=np.select([ix<pd.Timestamp('2026-02-01',tz='UTC'),ix<pd.Timestamp('2026-04-01',tz='UTC')],['train','validation'],default='test')
 # Require all three actual prices and no missing bars for baseline lookback.
 valid=q.Open.shift(-1).notna()&q.Open.shift(-2).notna()&C.notna()&C.rolling(61,min_periods=61).count().eq(61)
 valid &= ~(((ix<pd.Timestamp('2026-02-01',tz='UTC'))&(ix+pd.Timedelta(minutes=2)>=pd.Timestamp('2026-02-01',tz='UTC')))|((ix<pd.Timestamp('2026-04-01',tz='UTC'))&(ix+pd.Timedelta(minutes=2)>=pd.Timestamp('2026-04-01',tz='UTC'))))
 valid=valid.to_numpy()
 tr=pd.concat([q.High-q.Low,(q.High-C.shift()).abs(),(q.Low-C.shift()).abs()],axis=1).max(axis=1).where(C.notna())
 atr=tr.shift().rolling(60,min_periods=60).mean().where(lambda x:x>0)
 delta=(q.Open.shift(-2)-q.Open.shift(-1)).to_numpy()
 train=(phase=='train')&valid
 candidates=[]
 def evaluate(name,mask,direction,meta):
  mask=mask&valid&np.isfinite(direction)&(direction!=0)
  ret=delta*direction
  stats={}
  for per in ['train','validation','test']:
   m=mask&(phase==per);stats[per]=metrics(ret[m]);rows.append(dict(symbol=s,rule=name,period=per,**stats[per]))
  if stats['train']['n']>=400 and stats['validation']['n']>=400:
   candidates.append((stats['validation']['win_pct'],stats['validation']['n'],name,mask.copy(),direction.copy(),meta))
 for w in [1,3,5,10]:
  base=C.shift(w);up=(q.High-base)/atr;dn=(base-q.Low)/atr
  direction=np.where(up>=dn,1,-1);imp=np.maximum(up,dn).to_numpy()
  # extreme-to-close rejection and retracement fraction relative to excursion
  retreat=np.where(direction>0,q.High-C,C-q.Low)/atr.to_numpy()
  rejection=retreat/np.where(imp>0,imp,np.nan)
  # previous closed w bars: sweep (prior high/low breach then close back inside)
  hi=q.High.shift().rolling(max(5,w),min_periods=max(5,w)).max();lo=q.Low.shift().rolling(max(5,w),min_periods=max(5,w)).min()
  sweep=np.where(direction>0,(q.High>hi)&(C<hi),(q.Low<lo)&(C>lo))
  body=(C-q.Open).to_numpy()*direction/atr.to_numpy()
  # Observe cross-market returns at signal close only, predict next bar separately.
  U=[];J=[]
  for u,j,a in P:
   for k,b,out in [(u,a,U),(j,-1,J)]:
    c=np.log(data[k].Close.reindex(ix));out.append((b*c.diff(w).where(c.rolling(w+1,min_periods=w+1).count()==w+1)).to_numpy())
  u=np.stack(U,axis=1).mean(1);j=np.stack(J,axis=1).mean(1)
  x=u if s=='XAUUSD' else u-j
  y=np.log(C).diff(w).to_numpy();fit=train&np.isfinite(x)&np.isfinite(y)
  beta,alpha=np.linalg.lstsq(np.c_[x[fit],np.ones(fit.sum())],y[fit],rcond=None)[0]
  # standardize with train only, residual in direction of excursion = overextension.
  resid=(y-alpha-beta*x)*direction
  scale=np.std((y-alpha-beta*x)[fit]);resid=resid/scale
  parameters.append(dict(symbol=s,w=w,beta=beta,alpha=alpha,resid_scale=scale,fit_n=fit.sum()))
  for iq in [.75,.9,.97]:
   threshold=np.quantile(imp[train&np.isfinite(imp)],iq)
   large=imp>=threshold
   for filt,mask in [('large',large),('reject25',large&(rejection>=.25)),('reject50',large&(rejection>=.5)),('sweep',large&sweep),('stall',large&(body<=0)),('resid1',large&(resid>=1)),('reject25_resid1',large&(rejection>=.25)&(resid>=1)),('reject50_resid1',large&(rejection>=.5)&(resid>=1)),('sweep_resid1',large&sweep&(resid>=1)),('stall_resid1',large&(body<=0)&(resid>=1))]:
    for orient in [-1,1]:
     name=f'w{w}_q{iq}_{filt}_'+('fade' if orient<0 else 'follow')
     evaluate(name,mask,orient*direction,dict(w=w,excursion_threshold=threshold,filter=filt,orientation=orient))
 # Choose independently for reverse and follow, threshold was train-only.
 for orient in ['fade','follow']:
  for family in ['any','residual']:
   cc=[a for a in candidates if a[2].endswith(orient) and (family=='any' or 'resid' in a[2])]
   if not cc:continue
   _,_,name,mask,direction,meta=max(cc,key=lambda a:(a[0],a[1]))
   for per in ['train','validation','test','all']:
    m=mask&((phase==per) if per!='all' else True)
    selected.append(dict(symbol=s,family=family,orientation=orient,rule=name,period=per,opposite_win_pct=metrics(-delta[m]*direction[m])['win_pct'],threshold=meta['excursion_threshold'],**metrics(delta[m]*direction[m])))
   t=pd.DataFrame(dict(symbol=s,family=family,rule=name,period=phase[mask],signal_open=ix[mask],entry=ix[mask]+pd.Timedelta(minutes=1),expiry=ix[mask]+pd.Timedelta(minutes=2),direction=direction[mask],entry_price=q.Open.shift(-1).to_numpy()[mask],expiry_price=q.Open.shift(-2).to_numpy()[mask]))
   ret=delta[mask]*direction[mask];t['outcome']=np.where(ret>1e-8,'win',np.where(ret< -1e-8,'loss','tie'));assert (t.entry.iloc[1:].to_numpy()>=t.expiry.iloc[:-1].to_numpy()).all()
   records.append(t)
 print(s,'eligible',valid.sum(),'candidates',len(candidates),flush=True)
pd.DataFrame(rows).to_csv(O/'grid.csv',index=False)
pd.DataFrame(parameters).to_csv(O/'residual_fit.csv',index=False)
sel=pd.DataFrame(selected);sel.to_csv(O/'selected.csv',index=False)
t=pd.concat(records);t.to_csv(O/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
t['day']=t.expiry.dt.date
t.groupby(['symbol','family','rule','period','day','outcome']).size().rename('count').reset_index().to_csv(O/'daily.csv',index=False)
print(sel.to_string(index=False))
# Day-cluster bootstrap (descriptive interval; not adjusted for repeated historical test reuse).
rng=np.random.default_rng(123);boot=[]
for (s,f,rule),g in t[t.period.eq('test')].groupby(['symbol','family','rule']):
 g=g.copy();g['win']=g.outcome.eq('win');d=g.groupby('day').win.agg(['sum','count']).to_numpy()
 draws=rng.integers(0,len(d),size=(10000,len(d)));b=d[draws].sum(1);ci=np.quantile(b[:,0]/b[:,1]*100,[.025,.975])
 boot.append(dict(symbol=s,family=f,rule=rule,days=len(d),pct_low=ci[0],pct_high=ci[1]))
pd.DataFrame(boot).to_csv(O/'day_bootstrap.csv',index=False)
