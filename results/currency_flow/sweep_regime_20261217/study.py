"""New USDJPY M1 test: confirmed sweep, BOS, volatility compression and FVG first-retest.
Source A HistData 2025 BID; source B Yllvar pinned OHLC quote side unknown, 2026.
No synthetic quotes. Costs hypothetical. Each strategy max one position; no averaging."""
import argparse,hashlib,itertools,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
P=argparse.ArgumentParser()
P.add_argument('--hist',required=True);P.add_argument('--parquet',required=True);P.add_argument('--out',required=True)
a=P.parse_args();O=Path(a.out);O.mkdir(exist_ok=True,parents=True)
pairs='USDJPY EURUSD EURJPY GBPUSD GBPJPY AUDUSD AUDJPY NZDUSD NZDJPY USDCHF CHFJPY USDCAD CADJPY'.split()
extra='EURGBP EURAUD EURNZD EURCHF EURCAD GBPAUD GBPNZD GBPCHF GBPCAD AUDNZD AUDCHF AUDCAD NZDCHF NZDCAD CADCHF XAUUSD'.split()
coverage=[]
def load(s,source):
 if source==0:
  f=Path(a.hist)/f'DAT_ASCII_{s}_M1_2025.zip'
  with zipfile.ZipFile(f) as z:
   c=[n for n in z.namelist() if n.upper().endswith('.CSV')]
   q=pd.concat([pd.read_csv(z.open(n),sep=';',header=None,names=['Time','Open','High','Low','Close','Volume']) for n in c],ignore_index=True)
  q.Time=pd.to_datetime(q.Time,format='%Y%m%d %H%M%S',utc=True)+pd.Timedelta(hours=5)
 else:
  f=Path(a.parquet)/(s+'.parquet');q=pd.read_parquet(f)
 q=q.set_index('Time').sort_index();raw=len(q);q=q[~q.index.duplicated(keep=False)]
 assert q.index.is_unique and (q.index.second==0).all() and q[['Open','High','Low','Close']].notna().all().all()
 assert q.Low.gt(0).all() and q.Low.le(q[['Open','Close']].min(axis=1)).all() and q.High.ge(q[['Open','Close']].max(axis=1)).all()
 coverage.append(dict(source=source,symbol=s,raw_rows=raw,duplicate_excluded=raw-len(q),rows=len(q),start=q.index.min(),end=q.index.max(),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
 return q.loc[(q.index<pd.Timestamp('2026-01-01',tz='UTC')) if source==0 else (q.index>=pd.Timestamp('2026-01-01',tz='UTC'))]
def ret(x,w):
 return x.diff(w).where(x.notna().rolling(w+1).sum()==w+1)
def cp(b):
 up=b.Close>b.High.shift().rolling(5).max();dn=b.Close<b.Low.shift().rolling(5).min()
 e=pd.Series(np.select([up,dn],[1.,-1.],default=np.nan),index=b.index)
 return e.groupby(b.Close.isna().cumsum()).ffill().fillna(0).where(b.Close.notna(),0)
@njit
def fvg_retest(hi,lo,cl):
 n=len(cl);s=np.zeros(n,np.int8)
 # Last newly confirmed FVG, 15-minute maximum lifetime, first touch only.
 direction=0;lower=0.;upper=0.;created=-999
 for i in range(2,n):
  if not(np.isfinite(cl[i]) and np.isfinite(cl[i-1]) and np.isfinite(cl[i-2])):
   direction=0;continue
  if direction!=0 and i-created<=15:
   if direction==1 and lo[i]<=upper:
    if cl[i]>upper and lo[i]>=lower:s[i]=1
    direction=0
   elif direction==-1 and hi[i]>=lower:
    if cl[i]<lower and hi[i]<=upper:s[i]=-1
    direction=0
  else: direction=0
  if lo[i]>hi[i-2]:
   direction=1;lower=hi[i-2];upper=lo[i];created=i
  elif hi[i]<lo[i-2]:
   direction=-1;lower=hi[i];upper=lo[i-2];created=i
 return s
def build(source):
 syms=pairs+(extra if source==1 else [])
 d={s:load(s,source) for s in syms}
 q=d['USDJPY'];ix=pd.date_range(q.index.min(),q.index.max(),freq='min',tz='UTC')
 b=q.reindex(ix);op,hi,lo,cl=[b[c].to_numpy() for c in ['Open','High','Low','Close']]
 # Date partition known in advance. 2026 data held separate, no parameter selection.
 phase=np.searchsorted(pd.to_datetime(['2025-07-01','2025-10-01'],utc=True).asi8,ix.asi8,side='right').astype(np.int8) if source==0 else np.full(len(ix),3,np.int8)
 endidx=np.array([ix.searchsorted(pd.Timestamp('2025-07-01',tz='UTC')),ix.searchsorted(pd.Timestamp('2025-10-01',tz='UTC')),len(ix),len(ix)])
 nextobs=np.full(len(ix)+1,len(ix),np.int64);nextobs[:-1]=np.where(np.isfinite(op),np.arange(len(ix)),len(ix));nextobs=np.minimum.accumulate(nextobs[::-1])[::-1]
 log={s:np.log(d[s].Close.reindex(ix)) for s in syms}
 trs=pd.Series(np.maximum.reduce([hi-lo,np.abs(hi-b.Close.shift().to_numpy()),np.abs(lo-b.Close.shift().to_numpy())]),index=ix)
 atr=trs.rolling(30).mean().shift().to_numpy()*100
 short=trs.rolling(15).mean().shift();long=trs.rolling(120).mean().shift()
 compress=(short/long<.75).to_numpy()
 # Previous structure (excluding current bar). Sweep requires break and close back across boundary.
 upper=b.High.shift().rolling(10).max();lower=b.Low.shift().rolling(10).min()
 sweep=np.select([(b.Low<lower)&(b.Close>lower)&(b.Close>b.Open),(b.High>upper)&(b.Close<upper)&(b.Close<b.Open)],[1,-1],0)
 bos=np.select([b.Close>upper,b.Close<lower],[1,-1],0)
 fvg=fvg_retest(hi,lo,cl)
 m1=cp(b).to_numpy()
 b5=b.resample('5min',closed='left',label='right').agg(Open=('Open','first'),High=('High','max'),Low=('Low','min'),Close=('Close','last'),Count=('Close','count'))
 b5.loc[b5.Count!=5,['Open','High','Low','Close']]=np.nan
 m5=cp(b5).reindex(ix+pd.Timedelta(minutes=1),method='ffill').to_numpy()
 align=np.where(m1==m5,m1,0)
 flows={};corr=[]
 for w in [5,15,30,60]:
  r={s:ret(log[s],w).to_numpy() for s in syms}
  u=np.column_stack([-r['EURUSD'],-r['GBPUSD'],-r['AUDUSD'],-r['NZDUSD'],r['USDCHF'],r['USDCAD']])
  j=np.column_stack([-r['EURJPY'],-r['GBPJPY'],-r['AUDJPY'],-r['NZDJPY'],-r['CHFJPY'],-r['CADJPY']])
  # Equal weights, exclude USDJPY completely. Magnitude in log-return units.
  for k in [3,4,5,6]:
   U=u[:,:k];J=j[:,:k];mu=U.mean(axis=1);mj=J.mean(axis=1);diff=mu-mj
   for q in [.5,2/3,5/6,1.]:
    buy=(mu>0)&(mj<0)&((U>0).mean(axis=1)>=q)&((J<0).mean(axis=1)>=q)
    sell=(mu<0)&(mj>0)&((U<0).mean(axis=1)>=q)&((J>0).mean(axis=1)>=q)
    flows[(w,k,q)]=(np.select([buy,sell],[1,-1],0).astype(np.int8),diff)
  # Redundancy audit: same vs strictly next 5m open-to-open, consecutive.
  x=(u-j).mean(axis=1)
  y=ret(log['USDJPY'],w).to_numpy();z=np.log(b.Open.shift(-6)/b.Open.shift(-1)).where(b.Open.notna().rolling(6).sum().shift(-6)==6).to_numpy()
  for label,tar in [('same',y),('next5',z)]:
   mask=np.isfinite(x)&np.isfinite(tar);corr.append(dict(source=source,w=w,kind=label,n=mask.sum(),corr=np.corrcoef(x[mask],tar[mask])[0,1]))
 return dict(ix=ix,op=op,hi=hi,lo=lo,cl=cl,phase=phase,endidx=endidx,nextobs=nextobs,atr=atr,align=align,flows=flows,triggers={'sweep':sweep,'bos':bos,'compress_bos':np.where(compress,bos,0),'fvg':fvg},corr=corr)
@njit
def sim(cand,signal,flow,diff,op,hi,lo,cl,atr,phase,endidx,nextobs,hold,mode,latency):
 n=len(op);allrows=np.empty((len(cand),10)); k=0;last=-1
 for t in cand:
  e=t+1+latency;end=endidx[phase[t]]
  if e>=end or e<last or e+hold>=end or not np.isfinite(op[e]):continue
  s=signal[t];p=op[e];v=atr[t]
  if mode==2 and not np.isfinite(v):continue
  stop=max(3.,2*v) if mode==2 else 10.
  init=diff[t]*s;worst=0.;best=0.;x=-1;reason=0
  for i in range(e,e+hold+1):
   if i>=end:break
   if not np.isfinite(op[i]):
    j=nextobs[i]
    if j<end:x=j;reason=4
    break
   if i==e+hold:x=i;reason=1;break
   # At close decide; fill *following* observed open. No intrabar assumed fills.
   worst=min(worst,((lo[i]-p) if s==1 else (p-hi[i]))*100)
   best=max(best,((hi[i]-p) if s==1 else (p-lo[i]))*100)
   pnl=(cl[i]-p)*100*s
   exitnow=False
   if mode==1:
    exitnow=flow[i]!=s or (np.isfinite(diff[i]) and diff[i]*s<=init*.5)
   elif mode==2 or mode==3:
    exitnow=pnl<=-stop or pnl>=2*stop
   if exitnow:
    j=nextobs[i+1]
    if j<end:x=j;reason=2 if mode==1 else 3
    break
  if x<0:
   # Do not allow further trades from same phase if open position is unresolved.
   last=end;continue
  g=(op[x]-p)*100*s
  worst=min(worst,g);best=max(best,g)
  allrows[k]=np.array([t,e,x,s,g,worst,best,reason,phase[t],stop])
  k+=1;last=x
 return allrows[:k]
def metrics(t,c):
 g=t[:,4]-c;gain=g[g>0].sum();loss=-g[g<0].sum();eq=np.r_[0,np.cumsum(g)*10]
 return dict(n=len(g),pf=gain/loss if loss else np.nan,win_pct=100*(g>0).mean() if len(g) else np.nan,net_jpy=g.sum()*10,closed_dd_jpy=(np.maximum.accumulate(eq)-eq).max(),worst_bar_mark_jpy=(t[:,5].min()-c)*10 if len(g) else np.nan)
def run(D,cfg,latency=0):
 fam,w,k,q,cpflag,hold,mode=cfg
 base=D['triggers'][fam]
 if w:
  f,d=D['flows'][(w,k,q)];s=np.where(base==f,base,0)
 else:f=np.zeros(len(base),np.int8);d=np.zeros(len(base));s=base.copy()
 if cpflag:s=np.where(s==D['align'],s,0)
 cand=np.flatnonzero(s!=0)
 return sim(cand,s.astype(np.int8),f,d,D['op'],D['hi'],D['lo'],D['cl'],D['atr'],D['phase'],D['endidx'],D['nextobs'],hold,mode,latency)
A=build(0);B=build(1);pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False);pd.DataFrame(A['corr']+B['corr']).to_csv(O/'correlations.csv',index=False)
print('loaded',len(A['ix']),len(B['ix']),flush=True)
rows=[];best={};best_control={}
# Compare all breadth levels across nested currency counts; modes fixed 15/30/60, shrink, ATR, 10/20 close.
# Full grid 4* (4*4*4*2*6 + controls); choose train/validation only.
exits=[(15,0),(30,0),(60,0),(60,1),(60,2),(60,3)]
for fam in A['triggers']:
 for w,k,q,cpflag in itertools.chain(itertools.product([5,15,30,60],[3,4,5,6],[.5,2/3,5/6,1.],[0,1]),[(0,0,0,0),(0,0,0,1)]):
  for hold,mode in exits:
   if w==0 and mode==1:continue
   cfg=(fam,w,k,q,cpflag,hold,mode);t=run(A,cfg)
   rec=[]
   for p in range(3):
    m=metrics(t[t[:,8]==p],2.4);rec.append(m)
    rows.append(dict(family=fam,window=w,k=k,agreement=q,cper=cpflag,hold=hold,mode=mode,phase=p,cost_pips=2.4,**m))
   if rec[0]['n']>=100 and rec[1]['n']>=100 and np.isfinite(rec[1]['pf']):
    dest=best if w else best_control
    if fam not in dest or rec[1]['pf']>dest[fam][0]:dest[fam]=(rec[1]['pf'],cfg)
 print('done',fam,flush=True)
pd.DataFrame(rows).to_csv(O/'grid.csv.gz',index=False,compression={'method':'gzip','mtime':0})
selected=[];trades=[];daily=[]
for group,bb in [('flow',best),('control',best_control)]:
 for fam,(_,cfg) in bb.items():
  for source,D in enumerate([A,B]):
   for delay in [0,1]:
    t=run(D,cfg,delay);tt=t.astype(float);phs=[0,1,2] if source==0 else [3]
    label=group+'_'+fam
    for phase in phs:
     for cost in [0,1,2.4]:
      selected.append(dict(model=label,configuration=str(cfg),source=source,phase=phase,latency_min=delay,cost_pips=cost,**metrics(t[t[:,8]==phase],cost)))
    ti,e,x=t[:,:3].astype(int).T
    assert np.all(e>ti) and np.all(x>e) and np.all(e[1:]>=x[:-1]) and np.allclose((D['op'][x]-D['op'][e])*t[:,3]*100,t[:,4])
    assert np.all(e==ti+1+delay)
    g=pd.DataFrame(dict(model=label,configuration=str(cfg),source=source,latency_min=delay,phase=t[:,8].astype(int),signal_bar_open=D['ix'][ti],entry=D['ix'][e],exit=D['ix'][x],side=t[:,3].astype(int),entry_quote=D['op'][e],exit_quote=D['op'][x],gross_pips=t[:,4],net_jpy=(t[:,4]-2.4)*10,mae_pips=t[:,5],mfe_pips=t[:,6],reason=t[:,7].astype(int)))
    trades.append(g)
sel=pd.DataFrame(selected);sel.to_csv(O/'selected.csv',index=False)
tr=pd.concat(trades,ignore_index=True);tr.to_csv(O/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
tr['day']=pd.to_datetime(tr.exit,utc=True).dt.strftime('%Y-%m-%d');tr['year']=pd.to_datetime(tr.exit,utc=True).dt.year
for col in ['day','year']:
 tr.groupby(['model','source','latency_min','phase',col],as_index=False).agg(n=('side','size'),net_jpy=('net_jpy','sum'),worst_observed_mae_pips=('mae_pips','min')).to_csv(O/(col+'.csv'),index=False)
print(sel.query('phase>=2 and latency_min==0 and cost_pips==2.4').to_string(index=False),flush=True)
print('configs',len(rows)//3,'trade rows',len(tr),'coverage',len(coverage),flush=True)
