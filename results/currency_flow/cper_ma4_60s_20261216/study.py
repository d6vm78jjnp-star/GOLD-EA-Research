"""CPER trend-state MA4 pullback; M1 close confirmation, next open to next open."""
import pandas as pd,numpy as np,pathlib,hashlib
O=pathlib.Path(__file__).parent;D=pathlib.Path('alt_data');out=[];records=[];cov=[]
def metrics(v):
 n=len(v);w=(v>1e-8);t=(abs(v)<=1e-8);z=np.flatnonzero(np.r_[True,w,True]);return dict(n=n,wins=int(w.sum()),ties=int(t.sum()),losses=int(n-w.sum()-t.sum()),win_pct=100*w.mean() if n else np.nan,max_losses=int(np.diff(z).max()-1),net_per100_at1p8=100*(1.8*w.sum()-n)/n if n else np.nan)
for s in ['XAUUSD','USDJPY']:
 p=D/(s+'.parquet');d=pd.read_parquet(p).set_index('Time').sort_index();assert d.index.is_unique
 cov.append(dict(symbol=s,n=len(d),start=d.index.min(),end=d.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 g=d.index.to_series().diff().ne(pd.Timedelta(minutes=1)).cumsum();C=d.Close;H=d.High;L=d.Low;Op=d.Open
 hi=H.groupby(g).transform(lambda x:x.shift().rolling(5).max());lo=L.groupby(g).transform(lambda x:x.shift().rolling(5).min())
 raw=pd.Series(np.select([C>hi,C<lo],[1,-1],0),index=d.index);state=raw.replace(0,np.nan).groupby(g).ffill();prev=state.groupby(g).shift()
 stable=state.notna()&(state==prev);run=(state.ne(state.shift())|g.ne(g.shift())).cumsum()
 phase=np.select([d.index<pd.Timestamp('2026-02-01',tz='UTC'),d.index<pd.Timestamp('2026-04-01',tz='UTC')],['train','validation'],default='test')
 times=d.index.to_series();valid=(times.shift(-1)-times==pd.Timedelta(minutes=1))&(times.shift(-2)-times==pd.Timedelta(minutes=2));valid &= pd.Series(phase,index=d.index).shift(-2).eq(phase)
 v=(Op.shift(-2)-Op.shift(-1))*state
 def evaluate(rule,mask):
  for per in ['train','validation','test','all']:
   for side in ['both','long','short']:
    m=mask&valid&((phase==per) if per!='all' else True)&((state==1) if side=='long' else (state==-1) if side=='short' else True)
    out.append(dict(symbol=s,rule=rule,period=per,side=side,**metrics(v[m].to_numpy())))
  m=mask&valid;tmp=pd.DataFrame(dict(symbol=s,rule=rule,signal_open=d.index[m],entry=d.index[m]+pd.Timedelta(minutes=1),expiry=d.index[m]+pd.Timedelta(minutes=2),period=phase[m],direction=state[m].astype(int).to_numpy(),entry_price=Op.shift(-1)[m].to_numpy(),expiry_price=Op.shift(-2)[m].to_numpy(),result=np.where(v[m]>1e-8,'win',np.where(v[m]<-1e-8,'loss','tie'))))
  records.append(tmp)
 evaluate('state_baseline',stable)
 for kind in ['SMA','EMA']:
  ma=C.groupby(g).transform(lambda x:x.rolling(4).mean() if kind=='SMA' else x.ewm(span=4,adjust=False,min_periods=20).mean())
  ref=ma.groupby(g).shift();pc=C.groupby(g).shift()
  touch=stable&(L<=ref)&(H>=ref)&((pc-ref)*state>0)
  recover=touch&((C-ref)*state>0)
  candle=recover&((C-Op)*state>0)
  for name,mask in [('touch',touch),('recover',recover),('recover_candle',candle)]:
   evaluate(kind+'4_'+name,mask)
   first=mask & (mask.groupby(run).cumsum()==1)
   evaluate(kind+'4_'+name+'_first',first)
r=pd.DataFrame(out);r.to_csv(O/'grid.csv',index=False);pd.DataFrame(cov).to_csv(O/'coverage.csv',index=False)
# Selected by validation, minimum 400 train & validation. Keep baseline plus all selected entries only.
x=r[(r.side=='both')&r.rule.ne('state_baseline')];z=x[x.period=='train'][['symbol','rule','n']].rename(columns={'n':'n_train'});a=x[x.period=='validation'].merge(z,on=['symbol','rule']);a=a[(a.n>=400)&(a.n_train>=400)].sort_values(['win_pct','n'],ascending=False).groupby('symbol').head(1)
sel=x.merge(a[['symbol','rule']],on=['symbol','rule']);sel.to_csv(O/'selected.csv',index=False)
t=pd.concat(records);t=t.merge(a[['symbol','rule']],on=['symbol','rule']);t.to_csv(O/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
t['day']=t.expiry.dt.date;t.groupby(['symbol','rule','period','day','result']).size().rename('count').reset_index().to_csv(O/'daily.csv',index=False)
print(r[(r.period=='test')&(r.side=='both')][['symbol','rule','n','wins','win_pct','max_losses']].to_string(index=False));print('selected');print(sel.to_string(index=False))
