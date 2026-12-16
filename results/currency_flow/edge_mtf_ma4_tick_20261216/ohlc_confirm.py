"""Six-month M1 close-confirmed comparison CPER M1-only vs aligned M1/M5.
No accurate instant touch timing can be inferred from OHLC."""
import pathlib,pandas as pd,numpy as np,hashlib
O=pathlib.Path(__file__).parent
# Reuse tested state definitions without running tick loop.
exec('def mov'+(O/'study.py').read_text().split('def mov',1)[1].split("for s in ['XAUUSD','USDJPY']:",1)[0])
out=[]
for s in ['XAUUSD','USDJPY']:
 d=pd.read_parquet('alt_data/'+s+'.parquet').set_index('Time').sort_index()
 d.index=d.index.astype('int64')//60000000000
 g=d.index.to_series().diff().ne(1).cumsum();c=d.Close
 p5=d.groupby(d.index//5*5);m5=p5.agg({'Open':'first','High':'max','Low':'min','Close':'last'});m5=m5[p5.size()==5]
 s1=cper(d,1);s5=cper(m5,5);prior=s1.groupby(g).shift();prior5=pd.Series(s5.reindex(d.index//5*5-5).to_numpy(),index=d.index)
 confirmed5=pd.Series(s5.reindex((d.index+1)//5*5-5).to_numpy(),index=d.index)
 time=pd.to_datetime(d.index*60,unit='s',utc=True);cut1=pd.Timestamp('2026-02-01',tz='UTC');cut2=pd.Timestamp('2026-04-01',tz='UTC');phase=np.select([time<cut1,time<cut2],['train','validation'],default='test')
 i=d.index.to_series();valid=(i.shift(-1)-i==1)&(i.shift(-2)-i==2)&pd.Series(phase,index=d.index).shift(-2).eq(phase)
 for k in ['SMA','EMA','SMMA','LWMA']:
  ma=c.groupby(g).transform(lambda x:mov(x,k));ref=ma.groupby(g).shift();pc=c.groupby(g).shift()
  touch=prior.notna()&((pc-ref)*prior>0)&((d.Open-ref)*prior>0)&(d.Low<=ref)&(d.High>=ref)&valid
  v=(d.Open.shift(-2)-d.Open.shift(-1))*prior
  for name,mask in [('M1_only',touch&(s1==prior)),('M1_M5_aligned',touch&(s1==prior)&(prior5==prior)&(confirmed5==prior)),('M1_M5_not_aligned',touch&(s1==prior)&(prior5!=prior)&prior5.notna())]:
   for per in ['train','validation','test','all']:
    m=mask&((phase==per) if per!='all' else True);a=v[m].to_numpy();n=len(a);w=int((a>1e-8).sum());z=np.flatnonzero(np.r_[True,a>1e-8,True])
    out.append(dict(symbol=s,ma=k,mode=name,period=per,n=n,wins=w,win_pct=100*w/n if n else np.nan,max_loss_streak=int(np.diff(z).max()-1),sha256=hashlib.sha256(pathlib.Path('alt_data/'+s+'.parquet').read_bytes()).hexdigest()))
a=pd.DataFrame(out);a.to_csv(O/'ohlc_confirm.csv',index=False);print(a[a.period.eq('test')].drop(columns='sha256').to_string(index=False))
