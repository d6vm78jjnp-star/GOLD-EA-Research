"""Actual public ticks: prior completed M1 CPER and MA4, first observed touch versus close."""
import pathlib,struct,lzma,numpy as np,pandas as pd
O=pathlib.Path(__file__).parent;D=O/'ticks';R=[]
day=pd.Timestamp('2026-04-07',tz='UTC')
for s in ['XAUUSD','USDJPY']:
 chunks=[]
 for p in sorted(D.glob(s+'_*.bi5')):
  h=int(p.stem[-2:]);a=np.array(list(struct.iter_unpack('>IIIff',lzma.decompress(p.read_bytes()))))
  # Both XAUUSD and USDJPY feed price points 0.001. Verify observed ranges.
  t=(day+pd.Timedelta(hours=h)).value//10**6+a[:,0].astype('int64');bid=a[:,2]/1000;ask=a[:,1]/1000
  assert (bid>0).all() and (ask>=bid).all() and ((bid>50)&(bid<10000)).all()
  chunks.append(pd.DataFrame(dict(ms=t,bid=bid,ask=ask)))
 if not chunks:continue
 q=pd.concat(chunks,ignore_index=True).sort_values('ms',kind='stable').reset_index(drop=True)
 q['mid']=(q.bid+q.ask)/2;q['minute']=q.ms//60000
 m=q.groupby('minute').mid.agg(['first','max','min','last']).rename(columns={'first':'Open','max':'High','min':'Low','last':'Close'})
 m['idx']=m.index;g=m.idx.diff().ne(1).cumsum();C=m.Close;H=m.High;L=m.Low
 hi=H.groupby(g).transform(lambda x:x.shift().rolling(5).max());lo=L.groupby(g).transform(lambda x:x.shift().rolling(5).min())
 raw=pd.Series(np.select([C>hi,C<lo],[1,-1],0),index=m.index);state=raw.replace(0,np.nan).groupby(g).ffill();prior=state.groupby(g).shift();reg=(prior.ne(prior.shift())|g.ne(g.shift())).cumsum()
 t=q.ms.to_numpy();mid=q.mid.to_numpy();bid=q.bid.to_numpy();ask=q.ask.to_numpy()
 def quote_after(ms,max_delay=5000):
  i=np.searchsorted(t,ms,side='left')
  return i if i<len(t) and t[i]-ms<=max_delay else None
 for kind in ['SMA','EMA']:
  ma=C.groupby(g).transform(lambda x:x.rolling(4).mean() if kind=='SMA' else x.ewm(span=4,adjust=False,min_periods=20).mean())
  ref=ma.groupby(g).shift();pc=C.groupby(g).shift();seen=set()
  for minute in m.index:
   direction=prior.loc[minute];level=ref.loc[minute]
   if not np.isfinite(direction) or not np.isfinite(level) or (pc.loc[minute]-level)*direction<=0:continue
   start=np.searchsorted(t,minute*60000);end=np.searchsorted(t,(minute+1)*60000)
   if start==end:continue
   if (mid[start]-level)*direction<=0:continue # require observed start on trend side
   crossed=np.flatnonzero((mid[start:end]-level)*direction<=0)
   if not len(crossed):continue
   touch=start+crossed[0];first=reg.loc[minute] not in seen;seen.add(reg.loc[minute])
   # Entry at crossing tick and first tick at/after each expiry. Confirmed entry first tick of next minute.
   confirm=quote_after((minute+1)*60000);touch_exp=quote_after(t[touch]+60000)
   if confirm is None or touch_exp is None:continue
   confirm_exp=quote_after(t[confirm]+60000)
   if confirm_exp is None:continue
   # No missing hour; >5s at target censored; also check quote continuity for these few minutes.
   if np.diff(t[touch:confirm_exp+1]).max(initial=0)>10000:continue
   def returns(a,b):
    return (mid[b]-mid[a])*direction, (bid[b]-ask[a]) if direction>0 else (bid[a]-ask[b])
   tm,tx=returns(touch,touch_exp);cm,cx=returns(confirm,confirm_exp)
   assert t[touch_exp]>=t[touch]+60000 and t[confirm_exp]>=t[confirm]+60000
   R.append(dict(symbol=s,ma=kind+'4',first=first,direction=int(direction),level=level,touch_ms=t[touch],touch_exp_ms=t[touch_exp],confirm_ms=t[confirm],confirm_exp_ms=t[confirm_exp],touch_entry_mid=mid[touch],touch_exp_mid=mid[touch_exp],confirm_entry_mid=mid[confirm],confirm_exp_mid=mid[confirm_exp],touch_mid_move=tm,confirm_mid_move=cm,touch_bidask_move=tx,confirm_bidask_move=cx,cper_survives=state.loc[minute]==direction))
 print(s,'ticks',len(q),'range',pd.to_datetime(t[0],unit='ms',utc=True),pd.to_datetime(t[-1],unit='ms',utc=True),'median mid',np.median(mid),flush=True)
r=pd.DataFrame(R)
if r.empty:raise RuntimeError('No matched tick events')
r.to_csv(O/'tick_events.csv',index=False)
rows=[]
for (s,ma),p in r.groupby(['symbol','ma']):
 for first in [False,True]:
  for side in ['both','long','short']:
   for survive in [False,True]:
    g=p[p.direction.notna()&(p['first'] if first else True)&((p.direction==1) if side=='long' else (p.direction==-1) if side=='short' else True)&(p.cper_survives if survive else True)]
    n=len(g)
    if not n:continue
    row=dict(symbol=s,ma=ma,first_only=first,side=side,require_survives=survive,n=n)
    for k in ['touch_mid_move','confirm_mid_move','touch_bidask_move','confirm_bidask_move']:
     w=int((g[k]>1e-8).sum());row[k+'_wins']=w;row[k+'_pct']=100*w/n
    rows.append(row)
a=pd.DataFrame(rows);a.to_csv(O/'tick_results.csv',index=False);print(a[(a.side=='long')&~a.require_survives].to_string(index=False))
# Loss streak per matched sequence, ties count losses; this is event comparison,
# not an overlapping-position portfolio.
def streak(v):
 ix=np.flatnonzero(np.r_[True,v>1e-8,True])
 return int(np.diff(ix).max()-1)
st=[]
for (s,ma),p in r.groupby(['symbol','ma']):
 for first in [False,True]:
  for side in ['both','long','short']:
   g=p[p.direction.notna()&(p['first'] if first else True)&((p.direction==1) if side=='long' else (p.direction==-1) if side=='short' else True)].sort_values('touch_ms')
   if not len(g):continue
   st.append(dict(symbol=s,ma=ma,first_only=first,side=side,n=len(g),touch_max_losses=streak(g.touch_mid_move.to_numpy()),confirm_max_losses=streak(g.confirm_mid_move.to_numpy()),median_wait_sec=np.median((g.confirm_ms-g.touch_ms)/1000)))
pd.DataFrame(st).to_csv(O/'tick_streaks.csv',index=False)
