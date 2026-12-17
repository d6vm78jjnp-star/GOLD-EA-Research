import pandas as pd,numpy as np,sys,glob,os
p=sys.argv[1];out=os.path.dirname(os.path.abspath(__file__));x=pd.read_csv(p,header=None).to_numpy();t=x[:,0].astype('int64');n=len(t)
assert np.all(np.diff(t)>0);assert np.all(x[:,5]>=x[:,1]) and np.all(x[:,8]>=x[:,4])
rows=[]
for path in sorted(glob.glob(out+'/*trades*.csv.gz')):
 d=pd.read_csv(path);a=d.entry.to_numpy();b=d.exit.to_numpy();side=d.side.to_numpy();u=d.units.to_numpy() if 'units'in d else np.ones(len(d),int);cl=b<n
 assert np.all(a>d.signal) and np.all(b>a)
 ep=np.where(side==1,x[a,5],x[a,1]);bb=b[cl];xp=np.where(side[cl]==1,x[bb,1],x[bb,5])
 g=side[cl]*(xp-ep[cl])*150*u[cl]
 f=(side[cl]*((x[bb,1]+x[bb,5]-x[a[cl],1]-x[a[cl],5])/2)-.3)*150*u[cl]
 st=g-45*u[cl]
 err=max(np.max(abs(g-d.loc[cl,'bidask_jpy'])),np.max(abs(f-d.loc[cl,'fixed_jpy'])),np.max(abs(st-d.loc[cl,'stress_jpy'])))
 assert err<1e-6
 # independent per-trade vector contribution to portfolio lower equity and
 # upper loss/required-margin brackets. Hold through exit OPEN only.
 # Gross required margin includes all positions closing/entering same bar.
 mgn=np.zeros(n);lots=np.zeros(n);neg=np.zeros((2,n));floatp=np.zeros((2,n));exitneg=np.zeros((2,n));balance=np.zeros((2,n));maxhold=0
 for j,(aa,bb,dd,uu,ee) in enumerate(zip(a,b,side,u,ep)):
  ee_idx=min(bb,n); sl=slice(aa,ee_idx)
  adverse=(x[sl,3]-ee if dd==1 else ee-x[sl,6])*150*uu
  mgn[sl]+=np.maximum(x[sl,2],x[sl,6])*150*uu
  lots[sl]+=uu
  for mode,cost in enumerate([0,45*uu]):
   pnl=adverse-cost;neg[mode,sl]+=np.minimum(pnl,0);floatp[mode,sl]+=pnl
   if bb<n:
    pp=dd*((x[bb,1] if dd==1 else x[bb,5])-ee)*150*uu-cost
    balance[mode,bb]+=pp;exitneg[mode,bb]+=min(pp,0)
  if bb<n:
   mgn[bb]+=max(x[bb,1],x[bb,5])*150*uu;maxhold=max(maxhold,(t[bb]-t[aa])/60)
 for mode,gg in enumerate([g,st]):
  eq=1e6+np.cumsum(balance[mode])+floatp[mode];free100=float(np.min(eq-mgn/100));free1000=float(np.min(eq-mgn/1000));pf=gg[gg>0].sum()/max(1e-12,-gg[gg<0].sum())
  rows.append(dict(file=os.path.basename(path),mode=['bidask_jpy','stress_jpy'][mode],orders=len(gg),net=gg.sum(),pf=pf,max_err=err,max_negative_bound=-np.min(neg[mode]+exitneg[mode]),min_equity_bound=eq.min(),min_free_100=free100,min_free_1000=free1000,max_total_lot=lots.max()*.01,max_order_lot=u.max()*.01,max_hold_minutes=maxhold,open_count=(~cl).sum()))
 print(os.path.basename(path),len(d),flush=True)
pd.DataFrame(rows).to_csv(out+'/independent_records_audit.csv',index=False)
