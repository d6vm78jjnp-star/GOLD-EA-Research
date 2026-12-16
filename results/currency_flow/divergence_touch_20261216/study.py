"""Causal regular/hidden RSI divergence at observed MA4 touch, fixed RSI14 and 2+2 pivots."""
import pathlib,pandas as pd,numpy as np,struct,lzma,hashlib
O=pathlib.Path(__file__).parent;P=O.parent;records=[];audit=[]
def test(q,t,s,period):
 q=q[['ms','mid']].sort_values('ms',kind='stable');q['minute']=q.ms//60000
 m=q.groupby('minute').mid.agg(['first','max','min','last']).rename(columns={'first':'Open','max':'High','min':'Low','last':'Close'})
 g=m.index.to_series().diff().ne(1).cumsum();c=m.Close;d=c.groupby(g).diff();up=d.clip(lower=0);down=(-d).clip(lower=0)
 # simple RSI14; live RSI substitutes current touch delta for newest of 14.
 su=up.groupby(g).transform(lambda x:x.rolling(14).sum());sd=down.groupby(g).transform(lambda x:x.rolling(14).sum());rsi=100*su/(su+sd).where(su+sd>0)
 u13=up.groupby(g).transform(lambda x:x.rolling(13).sum()).groupby(g).shift();d13=down.groupby(g).transform(lambda x:x.rolling(13).sum()).groupby(g).shift();prev=c.groupby(g).shift()
 # At current minute, pivot candidate at t-3 is fully confirmed through t-1.
 # Use strict inequality to avoid ambiguous ties.
 for side,series in [(1,m.Low),(-1,m.High)]:
  p=series.groupby(g).shift(3);other=[series.groupby(g).shift(i) for i in (1,2,4,5)]
  ok=np.logical_and.reduce([(side*p<side*a).to_numpy() for a in other])&p.notna().to_numpy()
  piv_price=p.where(ok).groupby(g).ffill();piv_rsi=rsi.groupby(g).shift(3).where(ok).groupby(g).ffill()
  piv_min=pd.Series(m.index-3,index=m.index).where(ok).groupby(g).ffill()
  v=t[t.direction.eq(side)].copy();minute=v.touch_ms//60000;idx=m.index.get_indexer(minute)
  assert (idx>=0).all()
  move=v.touch_mid.to_numpy()-prev.to_numpy()[idx]
  a=u13.to_numpy()[idx]+np.maximum(move,0);b=d13.to_numpy()[idx]+np.maximum(-move,0);live=100*np.divide(a,a+b,out=np.full(len(a),np.nan),where=(a+b)>0)
  pp=piv_price.to_numpy()[idx];pr=piv_rsi.to_numpy()[idx];pm=piv_min.to_numpy()[idx];age=minute.to_numpy()-pm
  valid=(age>=3)&(age<=30)&np.isfinite(live)&np.isfinite(pp)&np.isfinite(pr)
  price_delta=(v.touch_mid.to_numpy()-pp)*side;osc_delta=(live-pr)*side
  v['divergence']=np.select([valid&(price_delta<0)&(osc_delta>0),valid&(price_delta>0)&(osc_delta<0),valid],['regular','hidden','neither'],default='unavailable')
  v['symbol']=s;v['sample']=period;v['pivot_ms']=pm*60000;v['pivot_price']=pp;v['pivot_rsi']=pr;v['touch_rsi']=live
  v['price_delta_oriented']=price_delta;v['rsi_delta_oriented']=osc_delta
  records.append(v)
# Fixed gold hypothesis from newly acquired January shard.
p=P/'edge_cper_year_2025/data/XAUUSD-2025-01-part0000.parquet'
q=pd.read_parquet(p,columns=['timestamp','bid_price','ask_price']);q['ms']=pd.to_datetime(q.timestamp,utc=True).astype('datetime64[ms, UTC]').astype('int64');q['mid']=(q.bid_price+q.ask_price)/2
t=pd.read_csv(P/'edge_cper_year_2025/events.csv.gz');t=t[t.symbol.eq('XAUUSD')]
test(q,t,'XAUUSD','2025-01-02_to_14')
audit.append(dict(symbol='XAUUSD',sample='2025-01-02_to_14',tick_rows=len(q),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
# Separate earlier single day for both symbols, fixed strategies.
for s in ['XAUUSD','USDJPY']:
 pth=P/'cper_ma4_touch_timing_20261216/ticks';chunks=[]
 for p in sorted(pth.glob(s+'_*.bi5')):
  h=int(p.stem[-2:]);a=np.array(list(struct.iter_unpack('>IIIff',lzma.decompress(p.read_bytes()))));ms=pd.Timestamp('2026-04-07',tz='UTC').value//10**6+h*3600000+a[:,0].astype('int64')
  chunks.append(pd.DataFrame(dict(ms=ms,mid=(a[:,1]+a[:,2])/2000)))
 q=pd.concat(chunks,ignore_index=True)
 t=pd.read_csv(P/'edge_mtf_ma4_tick_20261216/events.csv.gz');t=t[(t.symbol==s)&(t.ma==('SMMA' if s=='XAUUSD' else 'SMA'))&(t['mode']==('same_type' if s=='XAUUSD' else 'cper_mtf'))].copy();t['touch_mid']=t.touch_price
 test(q,t,s,'2026-04-07')
 audit.append(dict(symbol=s,sample='2026-04-07',tick_rows=len(q),source_sha256='see prior tick coverage'))
r=pd.concat(records,ignore_index=True).sort_values(['symbol','touch_ms']);r.to_csv(O/'events.csv.gz',index=False,compression={'method':'gzip','mtime':0});pd.DataFrame(audit).to_csv(O/'coverage.csv',index=False)
rows=[]
for (s,period),g in r.groupby(['symbol','sample']):
 for label,mask in [('all',g.touch_move.notna()),('available',g.divergence.ne('unavailable')),('regular',g.divergence.eq('regular')),('hidden',g.divergence.eq('hidden')),('either',g.divergence.isin(['regular','hidden'])),('neither',g.divergence.eq('neither'))]:
  v=g[mask].touch_move.to_numpy();n=len(v);w=int((v>1e-8).sum());bad=np.flatnonzero(np.r_[True,v>1e-8,True])
  rows.append(dict(symbol=s,sample=period,filter=label,n=n,wins=w,win_pct=100*w/n if n else np.nan,max_loss_streak=int(np.diff(bad).max()-1)))
a=pd.DataFrame(rows);a.to_csv(O/'results.csv',index=False);print(a.to_string(index=False))
