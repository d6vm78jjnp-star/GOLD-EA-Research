import pandas as pd,numpy as np,hashlib,sys,itertools,json,os
P=sys.argv[1]; OUT=os.path.dirname(os.path.abspath(__file__))
H='7c3fa7bb2ca2336a88de642974f2238de5b8796603c6694aef327692e7b700c9'
assert hashlib.file_digest(open(P,'rb'),'sha256').hexdigest()==H
X=pd.read_csv(P,header=None).values
assert X.shape==(2159062,9)
CUT=1696118400 # 2023-10-01
def features(x):
 t=x[:,0].astype('int64'); assert np.all(np.diff(t)>0)
 c=(x[:,4]+x[:,8])/2; o=(x[:,1]+x[:,5])/2
 day=t//86400; S=pd.Series
 v=S(c).groupby(day).cumsum().values/(S(c).groupby(day).cumcount().values+1)
 r=S(abs(np.diff(c,prepend=c[0]))).rolling(60).mean().values
 z=(c-v)/np.maximum(r,1e-6); ratio=(x[:,8]-x[:,4])/np.maximum(r,1e-6)
 prev=np.r_[np.nan,z[:-1]]
 s=np.where((z>=10)&(prev<10),1,np.where((z<=-10)&(prev>-10),-1,0))
 s=np.where(ratio<=1,s,0)
 return t,c,o,r,z,s
t,c,o,r,z,s=features(X)
audit=[]
for n in [10000,500000,1080000,1720000]:
 f=features(X[:n]); a=[np.allclose(v[:n],w,equal_nan=True,rtol=0,atol=1e-10) for v,w in zip((t,c,o,r,z,s),f)]
 assert all(a);audit.append([n,*a])
def entries(n,delay=0):
 signal=np.flatnonzero(s[:n-1]); a=signal+1+delay; mask=a<n
 return signal[mask],a[mask],s[signal[mask]]
# Policy: fixed wall-clock time plus optional close-confirmed exit based on
# direction-adjusted z or mid-price peak giveback and entry-time vol.
def run(n,hold,invalid,trail,stop,reverse=0,delay=0):
 sig,a,d=entries(n,delay);d=d*(-1 if reverse else 1)
 end=np.minimum(np.searchsorted(t[:n],t[a]+hold*60),n)
 b=end.copy(); reason=np.full(len(a),'time',dtype='U12');reason[b==n]='open'
 peak=np.zeros(len(a)); active=np.ones(len(a),bool);base=o[a];scale=r[sig]
 if invalid is not None or trail is not None or stop is not None:
  for k in range(hold+1):
   idx=np.flatnonzero(active&(a+k<end)&(a+k+1<n))
   if not len(idx):break
   j=a[idx]+k
   gain=d[idx]*(c[j]-base[idx]);peak[idx]=np.maximum(peak[idx],gain)
   hit=np.zeros(len(idx),bool); why=np.full(len(idx),'',dtype='U12')
   if invalid is not None:
    q=d[idx]*z[j]<=invalid; hit|=q;why[q]='anchor'
   if trail is not None:
    q=(peak[idx]>=trail*scale[idx])&(peak[idx]-gain>=trail*scale[idx]);hit|=q;why[q]='trail'
   if stop is not None:
    q=gain<=-stop*scale[idx];hit|=q;why[q]='stop'
   selected=idx[hit];b[selected]=np.minimum(j[hit]+1+delay,n);reason[selected]=why[hit];active[selected]=False
   # Once exit deadline reached no more close-based decisions.
   active &= (a+k+1<end)
  reason[b==n]='open'
 closed=b<n; e=np.minimum(b,n-1)
 entry=np.where(d>0,X[a,5],X[a,1]); exit=np.where(d>0,X[e,1],X[e,5])
 gross=d*(exit-entry)*150; fixed=(d*(o[e]-o[a])-.30)*150
 return pd.DataFrame(dict(signal=sig,entry=a,exit=b,side=d,entry_price=entry,exit_price=np.where(closed,exit,np.nan),reason=reason,bidask_jpy=np.where(closed,gross,np.nan),fixed_jpy=np.where(closed,fixed,np.nan),stress_jpy=np.where(closed,gross-45,np.nan)))
def stats(v):
 v=np.asarray(v); v=v[np.isfinite(v)];p=v[v>0].sum();l=-v[v<0].sum()
 return dict(n=len(v),net=float(v.sum()),pf=float(p/l) if l else None,win=float((v>0).mean()) if len(v) else None)
params=[(180,None,None,None,0)]
# 3 separate families, not selected from the second half.
for hold in [60,180,360]:
 for invalid in [0,5]:
  params.append((hold,invalid,None,None,0))
 for trail in [5,10,20]:
  params.append((hold,None,trail,None,0))
 for stop in [10,20]:
  params.append((hold,None,None,stop,0))
 for trail in [10,20]:
  params.append((hold,0,trail,20,0))
# fixed contrarian diagnostic, same signal dates
params += [(h,None,None,None,1) for h in [60,180,360]]
m=np.searchsorted(t,CUT)
rows=[]
for k,p in enumerate(params):
 df=run(m,*p);v=stats(df.stress_jpy)
 rows.append(dict(id=k,params=str(p),**v,open=int(df.exit.ge(m).sum())))
train=pd.DataFrame(rows);train.to_csv(OUT+'/training.csv',index=False)
# Minimum 3900 closed trades in first 36 months; no post-cut scores.
eligible=train[train.n>=3900].sort_values(['pf','net'],ascending=False)
best=int(eligible.iloc[0].id); print('training',eligible.head(8).to_string(index=False),flush=True)
ids=list(dict.fromkeys([0,best]+[int(eligible[eligible.id.between(lo,hi)].iloc[0].id) for lo,hi in [(1,9),(10,18),(19,27),(28,30)] if len(eligible[eligible.id.between(lo,hi)])]))
# independent sequential feature/entry audit for all rows (Python loop).
def sequential():
 day=-1;count=0;total=0.; ring=np.zeros(60);rs=0.;prevz=float('nan');prev=c[0];mismatch=0
 for i in range(len(t)):
  dd=t[i]//86400
  if day!=dd: day=dd;count=0;total=0.
  count+=1;total+=c[i];delta=abs(c[i]-prev);prev=c[i];k=i%60;rs+=delta-ring[k];ring[k]=delta
  rr=rs/60
  zz=(c[i]-total/count)/max(rr,1e-6) if i>=59 else float('nan')
  ss=1 if zz>=10 and prevz<10 else (-1 if zz<=-10 and prevz>-10 else 0)
  if not (i>=59 and (X[i,8]-X[i,4])/max(rr,1e-6)<=1):ss=0
  mismatch+=ss!=s[i];prevz=zz
 return int(mismatch)
# conservative bar-level individual negative mark and account equity bound.
# For fixed completed schedules: prove margin sufficient if worst-case equity
# always covers gross margin before/after all opens; else no LC0 conclusion.
def risk(df,mode,lev):
 n=len(t); neg=np.zeros(n);floatp=np.zeros(n);margin=np.zeros(n);real=np.zeros(n);openct=np.zeros(n,dtype=int)
 unit_cost=45 if mode=='stress_jpy' else 0
 for row in df.itertuples(index=False):
  a,b,d=row.entry,row.exit,row.side; last=min(b,n-1); units=getattr(row,"units",1);cost=unit_cost*units
  # include bar of entry, all intervening full bars, and only exit open.
  j=slice(a,last);ep=row.entry_price
  p=d*((X[j,3] if d>0 else X[j,6])-ep)*150*units-cost
  neg[j]+=np.minimum(p,0);floatp[j]+=p
  margin[j]+=np.maximum(X[j,2],X[j,6])*150*units/lev
  openct[j]+=1
  if b<n:
   # conservative overlap: existing positions still exposed at exit open.
   # include exit-open floating loss solely for gap risk; realized equity below counts only once.
   pexit=getattr(row,mode);real[b]+=pexit
  else:
   p=d*((X[last,3] if d>0 else X[last,6])-ep)*150*units-cost
   neg[last]+=min(p,0);floatp[last]+=p;margin[last]+=max(X[last,2],X[last,6])*150*units/lev;openct[last]+=1
 # exit-open exposures BEFORE exit, including entries at same open (upper bound)
 exitneg=np.zeros(n);exiteq=np.zeros(n);exitmargin=np.zeros(n)
 for row in df.itertuples(index=False):
  if row.exit<n:
   p=getattr(row,mode);exitneg[row.exit]+=min(p,0);exiteq[row.exit]+=p
   exitmargin[row.exit]+=max(X[row.exit,1],X[row.exit,5])*150*getattr(row,"units",1)/lev
 balance=1e6+np.cumsum(real);equity=balance+floatp
 # if exits are included in balance, adding their mark again would double count.
 # before close equity at simultaneous conservative mark is same balance+floatp.
 margin_bound=margin+exitmargin
 maxloss=float(-np.min(neg+exitneg));free=float(np.min(equity-margin_bound))
 endmark=0.
 for row in df[df.exit>=n].itertuples(index=False):endmark+=row.side*((X[-1,4] if row.side>0 else X[-1,8])-row.entry_price)*150*getattr(row,"units",1)-unit_cost*getattr(row,"units",1)
 return dict(max_negative_bound=maxloss,min_equity_bound=float(equity.min()),min_free_bound=free,
  margin_sufficiency_proven=bool(free>0),max_concurrent=int(openct.max()),end_balance=float(balance[-1]),end_equity=float(balance[-1]+endmark),open_count=int(df.exit.ge(n).sum()),leverage=lev)
print('selected',ids,flush=True)
res=[]; detail=[]
for k in ids:
 for delay in [0,1]:
  df=run(len(t),*params[k],delay=delay)
  # no selection from full-period results.
  df['entry_utc']=pd.to_datetime(t[df.entry],unit='s',utc=True)
  df['exit_utc']=pd.to_datetime(np.where(df.exit<len(t),t[np.minimum(df.exit,len(t)-1)],np.nan),unit='s',utc=True)
  df['signal_utc']=pd.to_datetime(t[df.signal],unit='s',utc=True)
  for mode in ['fixed_jpy','bidask_jpy','stress_jpy']:
   for period,mask in [('all',np.ones(len(df),bool)),('train',df.exit_utc<pd.Timestamp('2023-10-01',tz='UTC')),('test',df.entry_utc>=pd.Timestamp('2023-10-01',tz='UTC'))]+[(str(y),df.exit_utc.dt.year==y) for y in range(2020,2027)]+[(f'2y{i+1}',(df.exit_utc>=pd.Timestamp(f'{2020+2*i}-10-01',tz='UTC'))&(df.exit_utc<pd.Timestamp(f'{2022+2*i}-10-01',tz='UTC'))) for i in range(3)]:
    res.append(dict(id=k,delay=delay,mode=mode,period=period,**stats(df.loc[mask,mode])))
  for lev in [100,1000]:
   for mode in ['bidask_jpy','stress_jpy']:
    detail.append(dict(id=k,delay=delay,mode=mode,**risk(df,mode,lev)))
  df.to_csv(OUT+f'/trades_{k}_delay{delay}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
pd.DataFrame(res).to_csv(OUT+'/evaluation.csv',index=False);pd.DataFrame(detail).to_csv(OUT+'/risk.csv',index=False)
print(pd.DataFrame(res).query("period=='all' and delay==0").to_string(index=False),flush=True)
print(pd.DataFrame(detail).query("delay==0 and mode=='stress_jpy' and leverage==100").to_string(index=False),flush=True)
mismatch=sequential()
json.dump(dict(hash=H,rows=len(t),prefix_checks=audit,signals_match=len(t)-mismatch,signal_mismatch=mismatch,selected=ids,parameters=[str(p) for p in params]),open(OUT+'/audit.json','w'),indent=2)
print('sequential mismatch',mismatch,flush=True)
# Additional order hypothesis: one extra per basket on a confirmed favorable
# or adverse movement from initial entry; lot factor 1 or 2. No portfolio cap.
# Parent exit decision has priority over an add at the same open.
def add_orders(base,n,threshold,polarity,units):
 parent=base.copy();parent['basket']=np.arange(len(parent));parent['units']=1
 a=parent.entry.to_numpy();b=parent.exit.to_numpy();d=parent.side.to_numpy();sg=parent.signal.to_numpy()
 chosen=np.full(len(a),-1);active=np.ones(len(a),bool)
 for k in range(361):
  ii=np.flatnonzero(active & (a+k+1<b) & (a+k+1<n))
  if not len(ii):break
  j=a[ii]+k; move=d[ii]*(c[j]-o[a[ii]])
  hit=polarity*move>=threshold*r[sg[ii]]
  chosen[ii[hit]]=j[hit]+1;active[ii[hit]]=False
  active &= (a+k+2<b)
 jj=np.flatnonzero(chosen>=0);aa=chosen[jj];bb=b[jj];dd=d[jj];ee=np.minimum(bb,n-1)
 entry=np.where(dd>0,X[aa,5],X[aa,1]);ex=np.where(dd>0,X[ee,1],X[ee,5]);closed=bb<n
 g=dd*(ex-entry)*150*units; f=(dd*(o[ee]-o[aa])-.30)*150*units
 extra=pd.DataFrame(dict(signal=aa-1,entry=aa,exit=bb,side=dd,entry_price=entry,exit_price=np.where(closed,ex,np.nan),reason='parent_exit',bidask_jpy=np.where(closed,g,np.nan),fixed_jpy=np.where(closed,f,np.nan),stress_jpy=np.where(closed,g-45*units,np.nan),basket=jj,units=units))
 return pd.concat([parent,extra],ignore_index=True)
arows=[];ap=[]
for parent in [0,best]:
 base=run(m,*params[parent])
 for th,pol,units in itertools.product([5,10,20],[-1,1],[1,2]):
  v=add_orders(base,m,th,pol,units)
  k=len(ap);ap.append((parent,th,pol,units))
  arows.append(dict(id=k,parent=parent,threshold=th,polarity=pol,units=units,**stats(v.stress_jpy),basket_pf=stats(v.groupby('basket').stress_jpy.sum(min_count=1))['pf']))
at=pd.DataFrame(arows);at.to_csv(OUT+'/add_training.csv',index=False)
selected=[]
for parent in [0,best]:
 for pol in [-1,1]:
  for units in [1,2]:
   selected.append(int(at.query('parent==@parent and polarity==@pol and units==@units').sort_values(['pf','net'],ascending=False).iloc[0].id))
ar=[];rr=[]
for k in selected:
 parent,th,pol,units=ap[k];v=add_orders(run(len(t),*params[parent]),len(t),th,pol,units)
 v['entry_utc']=pd.to_datetime(t[v.entry],unit='s',utc=True);v['exit_utc']=pd.to_datetime(np.where(v.exit<len(t),t[np.minimum(v.exit,len(t)-1)],np.nan),unit='s',utc=True)
 for mode in ['fixed_jpy','bidask_jpy','stress_jpy']:
  for period,mask in [('all',np.ones(len(v),bool)),('train',v.exit_utc<pd.Timestamp('2023-10-01',tz='UTC')),('test',v.entry_utc>=pd.Timestamp('2023-10-01',tz='UTC'))]+[(str(y),v.exit_utc.dt.year==y) for y in range(2020,2027)]+[(f'2y{i+1}',(v.exit_utc>=pd.Timestamp(f'{2020+2*i}-10-01',tz='UTC'))&(v.exit_utc<pd.Timestamp(f'{2022+2*i}-10-01',tz='UTC'))) for i in range(3)]:
   w=v.loc[mask];baskets=w.groupby('basket')[mode].sum(min_count=1)
   # For test period, basket whose parent entered before boundary not counted as complete basket.
   if period=='test':baskets=baskets.loc[baskets.index.intersection(w.loc[w.reason!='parent_exit','basket'])]
   ar.append(dict(id=k,parent=parent,threshold=th,polarity=pol,units=units,mode=mode,period=period,**stats(w[mode]),basket_pf=stats(baskets)['pf'],basket_n=stats(baskets)['n']))
 for lev in [100,1000]:
  for mode in ['bidask_jpy','stress_jpy']:rr.append(dict(id=k,mode=mode,**risk(v,mode,lev)))
 v.to_csv(OUT+f'/add_trades_{k}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
pd.DataFrame(ar).to_csv(OUT+'/add_evaluation.csv',index=False);pd.DataFrame(rr).to_csv(OUT+'/add_risk.csv',index=False)
print('ADD',pd.DataFrame(ar).query("period=='all'").to_string(index=False),flush=True)
print('ADD RISK',pd.DataFrame(rr).query("mode=='stress_jpy' and leverage==100").to_string(index=False),flush=True)
