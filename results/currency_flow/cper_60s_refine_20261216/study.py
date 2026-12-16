"""M1 CPER on 60s expiry: conditional exhaustion vs continuation. OHLC proxy only."""
import pathlib,hashlib,itertools,numpy as np,pandas as pd
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
O=pathlib.Path(__file__).parent;D=pathlib.Path('alt_data');A=pathlib.Path('results/currency_flow/cper_binary_1m_20261216')
P=[('EURUSD','EURJPY',-1,-1),('GBPUSD','GBPJPY',-1,-1),('AUDUSD','AUDJPY',-1,-1),('NZDUSD','NZDJPY',-1,-1),('USDCHF','CHFJPY',1,-1),('USDCAD','CADJPY',1,-1)]
symbols=['USDJPY','XAUUSD']+[s for pair in P for s in pair[:2]]
data={};audit=[]
for s in symbols:
 p=D/(s+'.parquet');q=pd.read_parquet(p).set_index('Time').sort_index()
 assert q.index.is_unique and q.index.tz is not None
 data[s]=q;audit.append(dict(symbol=s,rows=len(q),first=q.index.min(),last=q.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
pd.DataFrame(audit).to_csv(O/'coverage.csv',index=False)
def metrics(p):
 n=len(p);wins=int((p>1e-8).sum());ties=int((np.abs(p)<=1e-8).sum());mx=run=0
 for v in p:
  run=0 if v>1e-8 else run+1;mx=max(run,mx)
 return dict(n=n,wins=wins,losses=n-wins-ties,ties=ties,win_pct=wins/n*100 if n else np.nan,max_loss_streak=mx,net_per_100_stakes_1p8=(1.8*wins-n)*100/n if n else np.nan)
rows=[];chosen=[];records=[];rules=[]
for s in ['USDJPY','XAUUSD']:
 d=data[s];ix=pd.date_range(d.index.min(),d.index.max(),freq='min',tz='UTC');q=d.reindex(ix)
 if not (A/f'trades_{s}.csv.gz').exists():raise RuntimeError('Replay original one-minute CPER archive first')
 ev=pd.read_csv(A/f'trades_{s}.csv.gz',parse_dates=['signal_bar_open','entry','expiry'])
 ev=ev[(ev.timeframe==1)&(ev.orientation=='follow')].sort_values('entry').reset_index(drop=True)
 z=ix.get_indexer(ev.signal_bar_open);assert (z>=0).all()
 assert (ev.entry==ev.signal_bar_open+pd.Timedelta(minutes=1)).all() and (ev.expiry==ev.entry+pd.Timedelta(minutes=1)).all()
 assert np.allclose(q.Open.reindex(ev.entry),ev.entry_price) and np.allclose(q.Open.reindex(ev.expiry),ev.expiry_price)
 ds=ev.direction.to_numpy();p=(ev.expiry_price-ev.entry_price).to_numpy()*ds
 phase=ev.period.to_numpy();train=phase=='train';val=phase=='validation';test=phase=='test';fit=train&(np.abs(p)>1e-8);y=(p>1e-8).astype(int)
 C=q.Close;prev=C.shift();tr=pd.concat([q.High-q.Low,(q.High-prev).abs(),(q.Low-prev).abs()],axis=1).max(axis=1).where(C.notna())
 r=q.High-q.Low;den=r.where(r>0);body=(q.Close-q.Open)
 f={}
 def add(name,x,oriented=False):
  a=np.asarray(x)[z];f[name]=a*ds if oriented else a
 add('body_frac',body/den,True)
 add('upper_wick',(q.High-q[['Open','Close']].max(axis=1))/den)
 add('lower_wick',(q[['Open','Close']].min(axis=1)-q.Low)/den)
 f['opposing_wick']=np.where(ds>0,f['upper_wick'],f['lower_wick'])
 f['supporting_wick']=np.where(ds>0,f['lower_wick'],f['upper_wick'])
 for w in [3,5,10,14,30,60]:
  atr=tr.rolling(w,min_periods=w).mean()
  add(f'atr_{w}',atr)
  add(f'range_atr_{w}',r/atr.where(atr>0))
  add(f'momentum_atr_{w}',(C-C.shift(w))/atr.where(atr>0),True)
  delta=C.diff();up=delta.clip(lower=0).rolling(w,min_periods=w).sum();down=(-delta.clip(upper=0)).rolling(w,min_periods=w).sum()
  rsi=100*up/(up+down).where(up+down>0);add(f'rsi_{w}',rsi-50,True)
  rr=C.rolling(w,min_periods=w).max()-C.rolling(w,min_periods=w).min()
  add(f'close_range_{w}',(C-C.rolling(w,min_periods=w).min())/rr.where(rr>0)-.5,True)
  add(f'rel_volume_{w}',q.Volume/q.Volume.rolling(w,min_periods=w).mean().where(lambda v:v>0))
 add('vol_contraction',tr.rolling(5,min_periods=5).mean()/tr.rolling(30,min_periods=30).mean().where(lambda v:v>0))
 hi=q.High.shift().rolling(5,min_periods=5).max().to_numpy();lo=q.Low.shift().rolling(5,min_periods=5).min().to_numpy()
 f['break_distance_atr']=np.where(ds>0,C.to_numpy()[z]-hi[z],lo[z]-C.to_numpy()[z])/tr.rolling(14,min_periods=14).mean().to_numpy()[z]
 for w in [1,3,5,15,30]:
  U=[];J=[]
  for u,j,a,b in P:
   for name,k,sign,out in [('usd',u,a,U),('jpy',j,b,J)]:
    c=np.log(data[k].Close.reindex(ix));v=c.diff(w).where(c.notna().rolling(w+1,min_periods=w+1).sum()==w+1)
    out.append(sign*v.to_numpy()[z])
  u=np.stack(U,axis=1);j=np.stack(J,axis=1)
  f[f'usd_pressure_{w}']=ds*u.mean(1);f[f'jpy_pressure_{w}']=-ds*j.mean(1)
  f[f'currency_breadth_{w}']=np.where(np.isfinite(u).all(1)&np.isfinite(j).all(1),((u*ds[:,None]>0).sum(1)+(j*ds[:,None]<0).sum(1))/12,np.nan)
  f[f'currency_gap_{w}']=ds*(u.mean(1)-j.mean(1))
 hour=ev.signal_bar_open.dt.hour+ev.signal_bar_open.dt.minute/60
 f['hour_sin']=np.sin(2*np.pi*hour/24);f['hour_cos']=np.cos(2*np.pi*hour/24)
 X=pd.DataFrame(f).replace([np.inf,-np.inf],np.nan); candidates=[]
 def evaluate(name,d,mask,meta):
  for per in ['train','validation','test']:
   m=(phase==per)&mask
   rows.append(dict(symbol=s,model=name,period=per,follow=int((m&(d==1)).sum()),fade=int((m&(d==-1)).sum()),**metrics(p[m]*d[m])))
  if (train&mask).sum()>=500 and (val&mask).sum()>=500:
   v=metrics(p[val&mask]*d[val&mask]);candidates.append((v['win_pct'],v['n'],name,d.copy(),mask.copy(),meta))
 for direction,name in [(1,'follow'),(-1,'fade')]:evaluate(name,np.full(len(p),direction),np.ones(len(p),bool),{})
 # Simple one-feature tail filter, side determined from FIT only.
 for col in X:
  x=X[col].to_numpy();finite=fit&np.isfinite(x)
  if finite.sum()<1000:continue
  for pct in [.2,.4,.6,.8]:
   thr=np.quantile(x[finite],pct)
   for side,condition in [('low',x<=thr),('high',x>=thr)]:
    mask=condition&np.isfinite(x);a=p[fit&mask]
    if len(a)<500:continue
    direction=1 if (a>1e-8).sum()>=(a< -1e-8).sum() else -1
    evaluate(f'{col}_{side}_q{pct}',np.full(len(p),direction),mask,dict(feature=col,threshold=thr,side=side,orientation=direction))
 for name,clf in [(f'tree_d{depth}_leaf{leaf}',DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,random_state=42)) for depth,leaf in itertools.product([1,2,3],[200,500,1000])]+[(f'logit_C{c}',LogisticRegression(C=c,max_iter=500,random_state=42)) for c in [.01,.1,1]]:
  pipe=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),clf);pipe.fit(X[fit],y[fit])
  prob=pipe.predict_proba(X)[:,1];direction=np.where(prob>=.5,1,-1)
  for conf in [.5,.53,.55,.58,.6]:
   mask=np.maximum(prob,1-prob)>=conf
   evaluate(f'{name}_conf{conf}',direction,mask,dict(model=name,confidence=conf))
 # choose based on validation only, distinct simple and learned family
 for mode,cc in [('rule',[x for x in candidates if x[2] not in ['follow','fade'] and not x[2].startswith(('tree_','logit_'))]),('learned',[x for x in candidates if x[2].startswith(('tree_','logit_'))])]:
  if not cc:continue
  _,_,name,d,mask,meta=max(cc,key=lambda a:(a[0],a[1]))
  rules.append(dict(symbol=s,mode=mode,model=name,rule=str(meta)))
  for per in ['train','validation','test']:
   m=mask&(phase==per);base=metrics(-p[m])
   chosen.append(dict(symbol=s,mode=mode,model=name,period=per,baseline_same_entries_fade_win_pct=base['win_pct'],baseline_same_entries_max_loss_streak=base['max_loss_streak'],**metrics(p[m]*d[m])))
  v=ev.loc[mask,['symbol','signal_bar_open','entry','expiry','entry_price','expiry_price','period']].copy();v['model']=name;v['mode']=mode;v['direction']=ds[mask]*d[mask];v['result']=np.where(p[mask]*d[mask]>1e-8,'win',np.where(p[mask]*d[mask]<-1e-8,'loss','tie'));records.append(v)
 print(s,len(ev),'features',len(X.columns),'candidates',len(candidates),flush=True)
g=pd.DataFrame(rows);g.to_csv(O/'grid.csv.gz',index=False,compression={'method':'gzip','mtime':0})
sel=pd.DataFrame(chosen);sel.to_csv(O/'selected.csv',index=False);pd.DataFrame(rules).to_csv(O/'rules.csv',index=False)
g[g.model.isin(['follow','fade'])].to_csv(O/'baseline.csv',index=False)
a=pd.concat(records);a.to_csv(O/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
a['day']=a.expiry.dt.date
daily=a.groupby(['symbol','mode','model','period','day']).result.value_counts().unstack(fill_value=0).reset_index()
for c in ['win','loss','tie']:
 if c not in daily:daily[c]=0
daily['n']=daily.win+daily.loss+daily.tie;daily['win_pct']=100*daily.win/daily.n;daily.to_csv(O/'daily.csv',index=False)
print('models',g.groupby('symbol').model.nunique().sum(),'selected_records',len(a));print(sel.to_string(index=False))
