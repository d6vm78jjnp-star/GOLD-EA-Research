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

def met(v):
 n=len(v);win=int((v>1e-7).sum());loss=int((v< -1e-7).sum());ties=n-win-loss
 return dict(n=n,wins=win,losses=loss,ties=ties,win_pct=100*win/n if n else np.nan,win_pct_no_ties=100*win/(win+loss) if win+loss else np.nan,net_per_100_stakes_p18=(1.8*win-n)*100/n if n else np.nan,net_per_100_stakes_p19=(1.9*win-n)*100/n if n else np.nan)

from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
P=[('EURUSD','EURJPY',-1,-1),('GBPUSD','GBPJPY',-1,-1),('AUDUSD','AUDJPY',-1,-1),('NZDUSD','NZDJPY',-1,-1),('USDCHF','CHFJPY',1,-1),('USDCAD','CADJPY',1,-1)]
U={};J={}
for w in [1,3,5,10,15,30,60]:
 U[w]=np.column_stack([a*ret(np.log(data[s].Close.reindex(ix)),w) for s,j,a,b in P])
 J[w]=np.column_stack([b*ret(np.log(data[j].Close.reindex(ix)),w) for s,j,a,b in P])
u=U[30];j=J[30]
ok=np.isfinite(u).all(1)&np.isfinite(j).all(1)
bull=(u>0).all(1)&(j<0).all(1);bear=(u<0).all(1)&(j>0).all(1)
base=np.where(ok,np.select([bull,bear],[1,-1],0),np.nan)
ds=np.nan_to_num(base)
f={}
# Features computed from confirmed, trailing bars only, oriented by initial six-currency signal.
for w in U:
 um=U[w].mean(1);jm=J[w].mean(1)
 f[f'usd_{w}_speed']=ds*um/w;f[f'jpy_{w}_speed']=-ds*jm/w
 f[f'breadth_{w}']=((U[w]*ds[:,None]>0).sum(1)+(J[w]*ds[:,None]<0).sum(1))/12
 f[f'direct_{w}_speed']=ds*ret(cl,w)/w
 if w in [1,5,15,30,60]:f[f'dispersion_{w}']=np.std(U[w],axis=1)+np.std(J[w],axis=1)
 f[f'balance_{w}']=np.minimum(ds*um,-ds*jm)/w
pressure=(u.mean(1)-j.mean(1))/30
for w in [1,3,5,10,15]:
 f[f'accel_{w}_vs30']=ds*((U[w].mean(1)-J[w].mean(1))/w-pressure)
 f[f'pressure_change_{w}']=ds*(pressure-shift(pressure,w))
 # count agreement at preceding time in current direction (not today's state).
 priorU=shift(U[30].mean(1),w);priorJ=shift(J[30].mean(1),w)
 f[f'prior_pressure_{w}']=ds*(priorU-priorJ)/30
# Duration of at-least-4/6 pressure alignment up to signal, no future.
for sign in [1,-1]:
 state=((u*sign>0).sum(1)>=4)&((j*sign<0).sum(1)>=4)&ok
 lastbad=np.maximum.accumulate(np.where(~state,np.arange(n),-1))
 duration=np.arange(n)-lastbad
 f[f'weak_duration_{sign}']=np.where(ds==sign,duration,np.nan)
f['weak_duration']=np.where(ds==1,f.pop('weak_duration_1'),f.pop('weak_duration_-1'))
# Current and recent volatility regime from trailing observable bars.
q1=q.reindex(ix);pr=q1.Close.shift(1);tr=pd.concat([q1.High-q1.Low,(q1.High-pr).abs(),(q1.Low-pr).abs()],axis=1).max(axis=1).where(q1.Close.notna())
atr5=tr.rolling(5,min_periods=5).mean().to_numpy();atr30=tr.rolling(30,min_periods=30).mean().to_numpy();atr60=tr.rolling(60,min_periods=60).mean().to_numpy()
f['atr30']=atr30;f['atr5_to30']=atr5/np.where(atr30>0,atr30,np.nan);f['atr30_to60']=atr30/np.where(atr60>0,atr60,np.nan)
f['trend_atr30']=ds*ret(cl,30)*q1.Close.to_numpy()/np.where(atr30>0,atr30,np.nan)
high=q1.High.rolling(30,min_periods=30).max().to_numpy();low=q1.Low.rolling(30,min_periods=30).min().to_numpy()
f['range_position']=ds*((q1.Close.to_numpy()-low)/np.where(high>low,high-low,np.nan)-.5)
hour=ix.hour+ix.minute/60
f['time_sin']=np.sin(2*np.pi*hour/24);f['time_cos']=np.cos(2*np.pi*hour/24)
X=pd.DataFrame(f).replace([np.inf,-np.inf],np.nan)
rows=[];archives=[];explanations=[];delta_rows=[];chosen=[]
for h in H:
 a,signal,p=simulate(base,1,h,1)
 ids=a[:,0];period=split[a[:,1]];xx=X.iloc[ids].reset_index(drop=True)
 train=period==0;val=period==1;test=period==2
 # target: trend wins (1) or reverse wins (0); exclude exact ties from training.
 fit=train&(np.abs(p)>1e-7)
 y=(p>1e-7).astype(int)
 default=1 if (p[train]>1e-7).sum()>=(p[train]<-1e-7).sum() else -1
 candidates=[]
 def score(name,d,mask,meta):
  for i,ph in enumerate(phase):
   m=(period==i)&mask
   rows.append(dict(horizon=h,model=name,period=ph,follow=int((m&(d==1)).sum()),fade=int((m&(d==-1)).sum()),**met(p[m]*d[m])))
  if mask[train].sum()>=200 and mask[val].sum()>=100:
   v=met(p[mask&val]*d[mask&val]);candidates.append((v['win_pct'],v['n'],name,d.copy(),mask.copy(),meta))
 for name,d in [('follow',1),('fade',-1),('train_fixed',default)]:
  score(name,np.full(len(a),d),np.ones(len(a),bool),{})
 # Single-feature thresholds, train-only orientation for each side. Missing -> default.
 for col in xx:
  z=xx[col].to_numpy();valid=fit&np.isfinite(z)
  if valid.sum()<200:continue
  for quant in [.25,.5,.75]:
   thr=np.quantile(z[valid],quant);above=z>=thr
   group=[valid&~above,valid&above]
   if min(g.sum() for g in group)<40:continue
   signs=[1 if (p[g]>1e-7).sum()>=(p[g]<-1e-7).sum() else -1 for g in group]
   if signs[0]==signs[1]:continue
   d=np.where(np.isfinite(z),np.where(above,signs[1],signs[0]),default)
   score(f'stump_{col}_q{quant}',d,np.ones(len(a),bool),dict(feature=col,threshold=thr,below=signs[0],above=signs[1]))
 # Learned switch, fitted strictly train. Imputation learned only on train.
 for name,clf in [(f'tree_d{dep}_leaf{leaf}',DecisionTreeClassifier(max_depth=dep,min_samples_leaf=leaf,random_state=42)) for dep,leaf in itertools.product([1,2,3],[40,80,120])]+[(f'logit_C{c}',LogisticRegression(C=c,max_iter=500,random_state=42)) for c in [.01,.1,1]]:
  pipe=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),clf)
  pipe.fit(xx[fit],y[fit])
  prob=pipe.predict_proba(xx)[:,1];d=np.where(prob>=.5,1,-1)
  meta=dict(model=name)
  if name.startswith('tree'):
   meta['tree_scaled']=export_text(clf,feature_names=list(xx.columns))
  for conf in [.5,.55,.60]:
   mask=np.maximum(prob,1-prob)>=conf
   score(f'{name}_conf{conf}',d,mask,meta)
 # select switch only on validation; separate unfiltered and abstain
 for mode,cc in [('full',[c for c in candidates if c[4].all() and c[2] not in ['follow','fade','train_fixed']]),('filtered',[c for c in candidates if not c[4].all()])]:
  if not cc:continue
  _,_,name,d,mask,meta=max(cc,key=lambda x:(x[0],x[1]))
  chosen.append((h,mode,name))
  explanations.append(dict(horizon=h,mode=mode,model=name,metadata=str(meta)))
  for i,ph in enumerate(phase):
   m=(period==i)&mask
   rr=met(p[m]*d[m]);brr=met(p[m]*default)
   delta_rows.append(dict(horizon=h,mode=mode,model=name,period=ph,base_full_n=int((period==i).sum()),follow=int((m&(d==1)).sum()),fade=int((m&(d==-1)).sum()),baseline_same_n=brr['n'],baseline_same_win_pct=brr['win_pct'],**rr))
  z=np.flatnonzero(mask)
  archives.append(pd.DataFrame(dict(horizon=h,mode=mode,model=name,signal=ix[a[z,0]],entry=ix[a[z,1]],expiry=ix[a[z,2]],base_signal=signal[z],orientation=d[z],direction=signal[z]*d[z],entry_price=op[a[z,1]],expiry_price=op[a[z,2]],period=np.array(phase)[period[z]],result=np.where(p[z]*d[z]>1e-7,'win',np.where(p[z]*d[z]< -1e-7,'loss','tie')))))
 print('horizon',h,'entries',len(a),'candidates',len(candidates),flush=True)
r=pd.DataFrame(rows);r.to_csv(O/'grid.csv.gz',index=False,compression={'method':'gzip','mtime':0})
sel=pd.DataFrame(delta_rows);sel.to_csv(O/'selected.csv',index=False)
r[r.model.isin(['follow','fade','train_fixed'])].to_csv(O/'baseline.csv',index=False)
pd.DataFrame(explanations).to_csv(O/'rules.csv',index=False)
arc=pd.concat(archives);arc.to_csv(O/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('features',X.shape[1],'models',r.groupby('horizon').model.nunique().sum(),'trade records',len(arc))
print(r[(r.model=='train_fixed')&(r.period=='test')][['horizon','n','win_pct']].to_string(index=False))
print(sel[sel.period=='test'][['horizon','mode','model','n','follow','fade','win_pct','baseline_same_win_pct']].to_string(index=False))
