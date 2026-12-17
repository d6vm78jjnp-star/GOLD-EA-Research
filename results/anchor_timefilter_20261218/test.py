import pandas as pd,numpy as np,hashlib,sys,os,json
P=sys.argv[1];OUT=os.path.dirname(os.path.abspath(__file__))
H='7c3fa7bb2ca2336a88de642974f2238de5b8796603c6694aef327692e7b700c9'
assert hashlib.file_digest(open(P,'rb'),'sha256').hexdigest()==H
x=pd.read_csv(P,header=None).values;t=x[:,0].astype('int64');n=len(t);assert n==2159062 and np.all(np.diff(t)>0)
cut=1696118400;mid=(x[:,4]+x[:,8])/2;o=(x[:,1]+x[:,5])/2;hour=(t//3600+9)%24
def signals(x):
 tt=x[:,0].astype('int64');c=(x[:,4]+x[:,8])/2;day=tt//86400;S=pd.Series
 v=S(c).groupby(day).cumsum().values/(S(c).groupby(day).cumcount().values+1)
 r=S(abs(np.diff(c,prepend=c[0]))).rolling(60).mean().values
 z=(c-v)/np.maximum(r,1e-6);prev=np.r_[np.nan,z[:-1]]
 ss=np.where((z>=10)&(prev<10),1,np.where((z<=-10)&(prev>-10),-1,0))
 return np.where((x[:,8]-x[:,4])/np.maximum(r,1e-6)<=1,ss,0),r
s,r=signals(x)
def build(limit):
 sig=np.flatnonzero(s[:limit-1]);a=sig+1;d=s[sig];b=np.searchsorted(t[:limit],t[a]+180*60)
 def frame(sg,aa,bb,dd,basket,role):
  cl=bb<limit;e=np.minimum(bb,limit-1);entry=np.where(dd>0,x[aa,5],x[aa,1]);xp=np.where(dd>0,x[e,1],x[e,5]);g=dd*(xp-entry)*150
  return pd.DataFrame(dict(signal=sg,entry=aa,exit=bb,side=dd,basket=basket,role=role,entry_price=entry,exit_price=np.where(cl,xp,np.nan),fixed_jpy=np.where(cl,(dd*(o[e]-o[aa])-.3)*150,np.nan),bidask_jpy=np.where(cl,g,np.nan),stress_jpy=np.where(cl,g-45,np.nan)))
 parent=frame(sig,a,b,d,np.arange(len(a)),0)
 chosen=np.full(len(a),-1);active=np.ones(len(a),bool)
 for k in range(361):
  ii=np.flatnonzero(active&(a+k+1<b)&(a+k+1<limit))
  if not len(ii):break
  hit=-d[ii]*(mid[a[ii]+k]-o[a[ii]])>=5*r[sig[ii]]
  chosen[ii[hit]]=a[ii[hit]]+k+1;active[ii[hit]]=False
  active&=(a+k+2<b)
 j=np.flatnonzero(chosen>=0);aa=chosen[j]
 tab=pd.concat([parent,frame(aa-1,aa,b[j],d[j],j,1)],ignore_index=True)
 tab['hour']=hour[tab.entry];tab['root_hour']=hour[a[tab.basket]];return tab
def filt(tab,start,length,mode):
 w=(tab.root_hour-start)%24<length
 if mode=='all_orders':w&=(tab.hour-start)%24<length
 return tab[w]
def stats(v):
 v=np.asarray(v);v=v[np.isfinite(v)];p=v[v>0].sum();l=-v[v<0].sum()
 return dict(n=len(v),net=float(v.sum()),pf=float(p/l) if l else float('nan'),win=float((v>0).mean()) if len(v) else float('nan'))
M=np.searchsorted(t,cut);train=build(M)
# Fix candidates and selection before the complete period is constructed:
# minimum 500 orders for per-length diagnostics, 3900 for formal-count proxy.
screen=[]
for mode in ['root_only','all_orders']:
 for length in [4,6,8,12,16,20,24]:
  for start in range(24 if length!=24 else 1):
   d=filt(train,start,length,mode);v=stats(d.stress_jpy)
   screen.append(dict(mode=mode,start=start,length=length,**v))
sc=pd.DataFrame(screen);sc.to_csv(OUT+'/train_screen.csv',index=False)
picked=[]
for mode in ['root_only','all_orders']:
 for length in [4,6,8,12,16,20,24]:
  q=sc[(sc['mode']==mode)&(sc.length==length)&(sc.n>=500)].sort_values(['pf','net','start'],ascending=[False,False,True])
  if len(q):picked.append((mode,int(q.iloc[0].start),length,'width'))
 q=sc[(sc['mode']==mode)&(sc.n>=3900)].sort_values(['pf','net','start'],ascending=[False,False,True])
 if len(q):picked.append((mode,int(q.iloc[0].start),int(q.iloc[0].length),'count'))
root_count=next(q for q in picked if q[0]=='root_only' and q[3]=='count');picked.append(('all_orders',root_count[1],root_count[2],'matched_root_count'));
picked.append(('root_only',9,6,'fixed_tokyo'));picked.append(('root_only',16,6,'fixed_europe'));picked.append(('root_only',21,6,'fixed_us'))
pd.DataFrame(picked,columns=['mode','start','length','selection']).to_csv(OUT+'/fixed_selection.csv',index=False)
full=build(n)
# baseline exact independently checked against prior records
prev=pd.read_csv(os.path.join(OUT,'../results_anchor_exit/add_trades_0.csv.gz'))
assert len(prev)==len(full)
for key in ['entry','exit','side','basket','stress_jpy','bidask_jpy','fixed_jpy']:
 assert np.allclose(prev[key],full[key],equal_nan=True,rtol=0,atol=1e-6),key
def periods(d):
 closed=d.exit<n;et=t[np.minimum(d.exit,n-1)];root=d.groupby('basket').entry.transform('min').to_numpy()
 # a test trade is from a basket originating after cut, and all closed train records complete before cut
 yield 'all',closed
 yield 'train',closed&(et<cut)
 yield 'test',closed&(t[root]>=cut)
 year=pd.to_datetime(et,unit='s',utc=True).year
 for y in range(2020,2027):yield str(y),closed&(year==y)
 for i in range(3):
  b=pd.Timestamp(f'{2020+2*i}-10-01',tz='UTC').timestamp();e=pd.Timestamp(f'{2022+2*i}-10-01',tz='UTC').timestamp()
  yield f'2y{i+1}',closed&(et>=b)&(et<e)
def risk(d):
 neg=np.zeros(n);fl=np.zeros(n);mg=np.zeros(n);lots=np.zeros(n);real=np.zeros(n);exitneg=np.zeros(n)
 for row in d.itertuples(index=False):
  a,b,side,ep=row.entry,row.exit,row.side,row.entry_price;sl=slice(a,min(b,n));p=side*((x[sl,3] if side>0 else x[sl,6])-ep)*150-45
  neg[sl]+=np.minimum(p,0);fl[sl]+=p;mg[sl]+=np.maximum(x[sl,2],x[sl,6])*150;lots[sl]+=1
  if b<n:
   real[b]+=row.stress_jpy;exitneg[b]+=min(row.stress_jpy,0);mg[b]+=max(x[b,1],x[b,5])*150
 bal=1e6+np.cumsum(real);eq=bal+fl
 mark=sum(row.side*((x[-1,4] if row.side>0 else x[-1,8])-row.entry_price)*150-45 for row in d[d.exit>=n].itertuples(index=False))
 return dict(max_negative_bound=float(-np.min(neg+exitneg)),min_equity_bound=float(eq.min()),min_free100=float(np.min(eq-mg/100)),min_free1000=float(np.min(eq-mg/1000)),max_lot=float(lots.max()*.01),end_balance=float(bal[-1]),end_equity=float(bal[-1]+mark),open_count=int((d.exit>=n).sum()))
ev=[];rr=[];orders=[]
# full-period output only for fixed choices, no full-period reselection.
for mode,start,length,label in picked:
 d=filt(full,start,length,mode).copy();cid=f'{mode}_{start:02}_{length:02}'
 if cid in orders:continue
 orders.append(cid)
 for period,mask in periods(d):
  v=d[mask]
  for cost in ['fixed_jpy','bidask_jpy','stress_jpy']:
   ev.append(dict(id=cid,period=period,cost=cost,**stats(v[cost]),basket_pf=stats(v.groupby('basket')[cost].sum(min_count=1))['pf']))
 rr.append(dict(id=cid,**risk(d)))
 d.to_csv(OUT+f'/trades_{cid}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
pd.DataFrame(ev).to_csv(OUT+'/evaluation.csv',index=False);pd.DataFrame(rr).to_csv(OUT+'/risk.csv',index=False)
# hour by initial order clock diagnostic, using root baskets, never used to select.
hs=[]
for h in range(24):
 d=filt(full,h,1,'root_only')
 for p,m in periods(d):
  if p not in ['all','train','test']:continue
  hs.append(dict(hour_JST=h,period=p,**stats(d.loc[m,'stress_jpy'])))
pd.DataFrame(hs).to_csv(OUT+'/hourly.csv',index=False)
# Prefix check of signal and trades: same closed baskets before cutoff
ss,_=signals(x[:M]);assert np.array_equal(ss,s[:M]);cols=['entry','exit','side','basket','stress_jpy']
prior=full[full.exit<M][cols].sort_values(['basket','entry']).reset_index(drop=True)
early=train[train.exit<M][cols].sort_values(['basket','entry']).reset_index(drop=True)
assert np.allclose(prior,early,rtol=0,atol=1e-6)
json.dump(dict(hash=H,rows=n,baseline_rows=len(full),baseline_ledger_parity=True,cut_prefix_entry_parity=True,cut_prefix_closed_orders=len(early),selected=picked),open(OUT+'/audit.json','w'),indent=2)
print(pd.DataFrame(ev).query("period=='all' and cost=='stress_jpy'").to_string(index=False))
print(pd.DataFrame(rr).to_string(index=False))
