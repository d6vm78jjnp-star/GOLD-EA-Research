"""Edge M1/M5 aligned, MA4 pullback matched tick touch and M1 close entry."""
import pathlib,struct,lzma,numpy as np,pandas as pd,hashlib
O=pathlib.Path(__file__).parent;OLD=O.parent/'cper_ma4_touch_timing_20261216'/'ticks';NEW=O/'ticks'
TYPES=['SMA','EMA','SMMA','LWMA'];records=[];cov=[]
def mov(c,kind):
 if kind=='SMA':return c.rolling(4).mean()
 if kind=='LWMA':return c.rolling(4).apply(lambda x:np.dot(x,[1,2,3,4])/10,raw=True)
 if kind=='EMA':return c.ewm(span=4,adjust=False,min_periods=20).mean()
 a=c.to_numpy();o=np.full(len(a),np.nan)
 if len(a)>=4:
  o[3]=a[:4].mean()
  for i in range(4,len(a)):o[i]=(3*o[i-1]+a[i])/4
 o[:19]=np.nan
 return pd.Series(o,index=c.index)
def edge(b,k,tf):
 c=b.Close;g=b.index.to_series().diff().ne(tf).cumsum()
 ma=c.groupby(g).transform(lambda x:mov(x,k));mu=c.groupby(g).transform(lambda x:x.rolling(20).mean());sd=c.groupby(g).transform(lambda x:x.rolling(20).std(ddof=0))
 u=ma-mu-sd;l=ma-mu+sd
 pu=u.groupby(g).shift();pl=l.groupby(g).shift()
 buy=((u>0)&(pu<=0))|((l>0)&(pl<=0))
 sell=((u<0)&(pu>=0))|((l<0)&(pl>=0))
 raw=pd.Series(np.select([buy&~sell,sell&~buy],[1,-1],0),index=b.index)
 # same direction repeated is ignored by state persistence, reset on gaps.
 state=raw.replace(0,np.nan).groupby(g).ffill()
 return ma,state
def cper(b,tf):
 c=b.Close;g=b.index.to_series().diff().ne(tf).cumsum()
 hi=b.High.groupby(g).transform(lambda x:x.shift().rolling(5).max())
 lo=b.Low.groupby(g).transform(lambda x:x.shift().rolling(5).min())
 sig=pd.Series(np.select([c>hi,c<lo],[1,-1],0),index=b.index)
 return sig.replace(0,np.nan).groupby(g).ffill()
for s in ['XAUUSD','USDJPY']:
 for day,folder in [('20260407',OLD),('20260408',NEW)]:
  chunks=[];base=pd.Timestamp(day,tz='UTC').value//10**6
  for p in sorted(folder.glob(s+'_'+day+'_*.bi5')):
   h=int(p.stem[-2:]);raw=p.read_bytes();a=np.array(list(struct.iter_unpack('>IIIff',lzma.decompress(raw))))
   if not len(a):continue
   t=base+h*3600000+a[:,0].astype('int64');ask=a[:,1]/1000;bid=a[:,2]/1000
   assert (ask>=bid).all() and (bid>50).all() and (bid<10000).all()
   chunks.append(pd.DataFrame(dict(ms=t,bid=bid,ask=ask)))
   cov.append(dict(symbol=s,day=day,hour_utc=h,n=len(a),sha256=hashlib.sha256(raw).hexdigest(),url=f'https://www.dukascopy.com/datafeed/{s}/2026/03/{day[-2:]}/{h:02}h_ticks.bi5'))
  if not chunks:continue
  q=pd.concat(chunks,ignore_index=True).sort_values('ms',kind='stable').reset_index(drop=True);q['mid']=(q.bid+q.ask)/2;q['minute']=q.ms//60000
  m=q.groupby('minute').mid.agg(['first','max','min','last']).rename(columns={'first':'Open','max':'High','min':'Low','last':'Close'})
  g=m.index.to_series().diff().ne(1).cumsum()
  p5=m.groupby(m.index//5*5);m5=p5.agg({'Open':'first','High':'max','Low':'min','Close':'last'});m5=m5[p5.size()==5]
  states={k:(edge(m,k,1),edge(m5,k,5)) for k in TYPES}
  t=q.ms.to_numpy();mid=q.mid.to_numpy();bid=q.bid.to_numpy();ask=q.ask.to_numpy()
  def at(ms):
   i=np.searchsorted(t,ms,'left');return i if i<len(t) and t[i]-ms<=5000 else None
  for mode in ['same_type','edge_ema_fixed','cper_mtf']:
   for k in TYPES:
    if mode=='edge_ema_fixed' and k=='EMA':continue # identical
    ma=states[k][0][0];(_,s1),(_,s5)=states[k if mode=='same_type' else 'EMA']
    if mode=='cper_mtf':s1,s5=cper(m,1),cper(m5,5)
    prior=s1.groupby(g).shift();p5key=m.index//5*5-5
    prior5=pd.Series(s5.reindex(p5key).to_numpy(),index=m.index)
    aligned=prior.where(prior==prior5);reg=(aligned.ne(aligned.shift())|g.ne(g.shift())).cumsum()
    ref=ma.groupby(g).shift();pc=m.Close.groupby(g).shift();seen=set()
    for minute in m.index:
     direction=aligned.loc[minute];level=ref.loc[minute]
     if not np.isfinite(direction) or not np.isfinite(level) or (pc.loc[minute]-level)*direction<=0:continue
     start=np.searchsorted(t,minute*60000);end=np.searchsorted(t,(minute+1)*60000)
     if start==end or (mid[start]-level)*direction<=0:continue
     crossing=np.flatnonzero((mid[start:end]-level)*direction<=0)
     if not len(crossing):continue
     a=start+crossing[0];first=reg.loc[minute] not in seen;seen.add(reg.loc[minute])
     c=at((minute+1)*60000);b=at(t[a]+60000)
     if c is None or b is None:continue
     e=at(t[c]+60000)
     if e is None or np.diff(t[a:max(e,b)+1]).max(initial=0)>10000:continue
     # close-confirmed signal still has both directions; M5 update only at 5-min boundary.
     survives=s1.loc[minute]==direction and s5.get((minute+1)//5*5-5,np.nan)==direction
     def ret(x,y):return (mid[y]-mid[x])*direction, (bid[y]-ask[x]) if direction>0 else (bid[x]-ask[y])
     x,xb=ret(a,b);y,yb=ret(c,e)
     # 1 second processing delay sensitivity (same signal, 60s from actual entry).
     ad=at(t[a]+1000);cd=at(t[c]+1000)
     xd=yd=np.nan
     if ad is not None and cd is not None:
      bd=at(t[ad]+60000);ed=at(t[cd]+60000)
      if bd is not None and ed is not None and np.diff(t[a:max(bd,ed)+1]).max(initial=0)<=10000:xd=ret(ad,bd)[0];yd=ret(cd,ed)[0]
     records.append(dict(symbol=s,day=day,mode=mode,ma=k,direction=int(direction),first=first,survives=survives,ma_level=level,touch_ms=t[a],touch_exp_ms=t[b],confirm_ms=t[c],confirm_exp_ms=t[e],touch_price=mid[a],touch_exp_price=mid[b],confirm_price=mid[c],confirm_exp_price=mid[e],touch_move=x,confirm_move=y,touch_bidask=xb,confirm_bidask=yb,touch_delay1s=xd,confirm_delay1s=yd))
  print(s,day,'ticks',len(q),'records so far',len(records),flush=True)
r=pd.DataFrame(records);r.to_csv(O/'events.csv.gz',index=False,compression={'method':'gzip','mtime':0});pd.DataFrame(cov).to_csv(O/'coverage.csv',index=False)
def streak(v):
 z=np.flatnonzero(np.r_[True,v>1e-8,True]);return int(np.diff(z).max()-1)
rows=[]
for (s,mode,k),p in r.groupby(['symbol','mode','ma']):
 for day in ['all','20260407','20260408']:
  for first in [False,True]:
   for side in ['both','long','short']:
    for survive in [False,True]:
     m=p[(p.day==day if day!='all' else p.day.notna())&(p['first'] if first else True)&((p.direction==1) if side=='long' else (p.direction==-1) if side=='short' else True)&(p.survives if survive else True)].sort_values('touch_ms')
     n=len(m)
     if not n:continue
     a=dict(symbol=s,mode=mode,ma=k,day=day,first_only=first,side=side,require_survives=survive,n=n)
     for v in ['touch_move','confirm_move','touch_bidask','confirm_bidask','touch_delay1s','confirm_delay1s']:
      z=m[v].dropna().to_numpy();w=int((z>1e-8).sum());a[v+'_n']=len(z);a[v+'_wins']=w;a[v+'_pct']=100*w/len(z) if len(z) else np.nan;a[v+'_streak']=streak(z)
     rows.append(a)
z=pd.DataFrame(rows);z.to_csv(O/'results.csv',index=False)
print(z[(z.day=='all')&(~z.first_only)&(z.side=='both')&(~z.require_survives)][['symbol','mode','ma','n','touch_move_pct','confirm_move_pct','touch_move_streak','confirm_move_streak','touch_delay1s_pct','confirm_delay1s_pct']].to_string(index=False))
