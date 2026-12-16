"""Fixed first-touch 2025 tick study; no live orders. Run from repository root."""
import argparse,pathlib,hashlib,urllib.request,json,sys,time
import numpy as np,pandas as pd
O=pathlib.Path(__file__).parent;D=O/'data';D.mkdir(exist_ok=True)
SRC={'XAUUSD':('CarlosSilva1/xauusd-ticks','d14fc64dc3b0452732e60662d94b500a6bb3d534'),'USDJPY':('huggingXG/forex_USDJPY','6bc8c2bdc2bac4abe9a4396b6867c864ae686066')}
# State definitions copied from previous fixed research, no parameter fitting.
def mov(c,k):
 if k=='SMA':return c.rolling(4).mean()
 a=c.to_numpy();o=np.full(len(a),np.nan)
 if len(a)>=4:
  o[3]=a[:4].mean()
  for i in range(4,len(a)):o[i]=(3*o[i-1]+a[i])/4
 o[:19]=np.nan
 return pd.Series(o,index=c.index)
def state(b,s,tf):
 c=b.Close;g=b.index.to_series().diff().ne(tf).cumsum();k='SMMA' if s=='XAUUSD' else 'SMA';ma=c.groupby(g).transform(lambda x:mov(x,k))
 if s=='XAUUSD':
  mu=c.groupby(g).transform(lambda x:x.rolling(20).mean());sd=c.groupby(g).transform(lambda x:x.rolling(20).std(ddof=0));u=ma-mu-sd;l=ma-mu+sd;pu=u.groupby(g).shift();pl=l.groupby(g).shift()
  buy=((u>0)&(pu<=0))|((l>0)&(pl<=0));sell=((u<0)&(pu>=0))|((l<0)&(pl>=0))
 else:
  hi=b.High.groupby(g).transform(lambda x:x.shift().rolling(5).max());lo=b.Low.groupby(g).transform(lambda x:x.shift().rolling(5).min());buy=c>hi;sell=c<lo
 sig=pd.Series(np.select([buy&~sell,sell&~buy],[1,-1],0),index=b.index)
 return ma,sig.replace(0,np.nan).groupby(g).ffill()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return h.hexdigest()
def manifest(s):
 repo,rev=SRC[s];url=f'https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true'
 with urllib.request.urlopen(url,timeout=60) as f:j=json.load(f)
 return [dict(symbol=s,repo=repo,rev=rev,path=x['rfilename'],size=x['size'],sha256=x['lfs']['sha256']) for x in j['siblings'] if (x['rfilename'].startswith('year=2025/') if s=='XAUUSD' else x['rfilename']=='2025.csv')]
def fetch(x):
 p=D/(pathlib.Path(x['path']).name if x['symbol']=='XAUUSD' else 'USDJPY-2025.csv')
 if p.exists() and p.stat().st_size==x['size'] and sha(p)==x['sha256']:return p
 tmp=p.with_suffix('.partial');url=f"https://huggingface.co/datasets/{x['repo']}/resolve/{x['rev']}/{x['path']}"
 try:
  with urllib.request.urlopen(url,timeout=90) as r,tmp.open('wb') as f:
   for z in iter(lambda:r.read(2**20),b''):f.write(z)
  assert tmp.stat().st_size==x['size'] and sha(tmp)==x['sha256'];tmp.replace(p)
 except Exception:
  tmp.unlink(missing_ok=True);raise
 return p
def normalize(q,s):
 q=q.rename(columns={'bid_price':'bid','ask_price':'ask'})
 q['ms']=pd.to_datetime(q.timestamp,utc=True,format='mixed').astype('datetime64[ms, UTC]').astype('int64')
 q=q[['ms','bid','ask']].sort_values('ms',kind='stable').reset_index(drop=True)
 assert (q.ask>=q.bid).all() and (q.bid>0).all()
 return q
def evaluate(q,s,part):
 q=q[(q.ms>=1735689600000)&(q.ms<1767225600000)].copy()
 q['mid']=(q.bid+q.ask)/2;q['minute']=q.ms//60000
 m=q.groupby('minute').mid.agg(['first','max','min','last']).rename(columns={'first':'Open','max':'High','min':'Low','last':'Close'})
 p5=m.groupby(m.index//5*5);m5=p5.agg({'Open':'first','High':'max','Low':'min','Close':'last'});m5=m5[p5.size()==5]
 ma,s1=state(m,s,1);_,s5=state(m5,s,5);g=m.index.to_series().diff().ne(1).cumsum();prior=s1.groupby(g).shift();p5key=m.index//5*5-5;prior5=pd.Series(s5.reindex(p5key).to_numpy(),index=m.index)
 aligned=prior.where(prior==prior5);reg=(aligned.ne(aligned.shift())|g.ne(g.shift())).cumsum();ref=ma.groupby(g).shift();pc=m.Close.groupby(g).shift()
 t=q.ms.to_numpy();mid=q.mid.to_numpy();bid=q.bid.to_numpy();ask=q.ask.to_numpy()
 def at(ms):
  i=np.searchsorted(t,ms,'left');return i if i<len(t) and t[i]-ms<=5000 else None
 candidates=aligned.notna()&((pc-ref)*aligned>0)&(((m.Low-ref)*aligned<=0)&(aligned>0)|((m.High-ref)*aligned<=0)&(aligned<0))
 out=[];seen=set();gap_seen=set()
 for minute in m.index[candidates]:
  d=aligned.loc[minute];level=ref.loc[minute];start=np.searchsorted(t,minute*60000);end=np.searchsorted(t,(minute+1)*60000)
  cross=np.flatnonzero((mid[start:end]-level)*d<=0)
  if not len(cross):continue
  episode=int(reg.loc[minute]);first=episode not in seen;seen.add(episode)
  if (mid[start]-level)*d<=0:
   # First crossing may have happened in quote gap; consume episode, do not execute.
   gap_seen.add(episode);continue
  a=start+cross[0];b=at(t[a]+60000);c=at((minute+1)*60000)
  if b is None or c is None:continue
  e=at(t[c]+60000)
  if e is None or np.diff(t[a:max(e,b)+1]).max(initial=0)>10000:continue
  ad=at(t[a]+1000);cd=at(t[c]+1000);bd=at(t[ad]+60000) if ad is not None else None;ed=at(t[cd]+60000) if cd is not None else None
  def ret(x,y):return (mid[y]-mid[x])*d if x is not None and y is not None else np.nan
  tx=(bid[b]-ask[a]) if d>0 else (bid[a]-ask[b]);cx=(bid[e]-ask[c]) if d>0 else (bid[c]-ask[e])
  xd=yd=np.nan
  if bd is not None and ed is not None and np.diff(t[a:max(bd,ed)+1]).max(initial=0)<=10000:xd=ret(ad,bd);yd=ret(cd,ed)
  extra={}
  for lag in [3,5]:
   aa=at(t[a]+lag*1000);bb=at(t[aa]+60000) if aa is not None else None
   extra[f'touch_delay{lag}s']=ret(aa,bb) if bb is not None and np.diff(t[a:bb+1]).max(initial=0)<=10000 else np.nan
  out.append(dict(symbol=s,part=part,direction=int(d),first_touch=first,episode=episode,prior_gap_touch=episode in gap_seen,**extra,touch_ms=t[a],touch_exp_ms=t[b],confirm_ms=t[c],confirm_exp_ms=t[e],touch_mid=mid[a],touch_exp_mid=mid[b],confirm_mid=mid[c],confirm_exp_mid=mid[e],touch_move=ret(a,b),confirm_move=ret(c,e),touch_bidask=tx,confirm_bidask=cx,touch_delay1s=xd,confirm_delay1s=yd,confirm_aligned=bool(s1.loc[minute]==d and s5.get((minute+1)//5*5-5,np.nan)==d)))
 print(s,part,'ticks',len(q),'events',len(out),'first',pd.to_datetime(t[0],unit='ms',utc=True),'last',pd.to_datetime(t[-1],unit='ms',utc=True),flush=True)
 return pd.DataFrame(out),dict(symbol=s,part=part,ticks=len(q),first_ms=t[0],last_ms=t[-1])
def summarize(r):
 rows=[]
 for (s,),p in r.groupby(['symbol']):
  for mode in ['paired_all','first_touch','repeat_touch']:
   z=p if mode=='paired_all' else p[p.first_touch if mode=='first_touch' else ~p.first_touch]
   for period,g in [('all',z)]+list(z.groupby('month')):
    for k in ['touch_move','confirm_move','touch_bidask','confirm_bidask','touch_delay1s','confirm_delay1s','touch_delay3s','touch_delay5s']:
     x=g[k].dropna().to_numpy();n=len(x);w=int((x>1e-8).sum());bad=np.flatnonzero(np.r_[True,x>1e-8,True])
     rows.append(dict(symbol=s,mode=mode,period=period,entry=k,n=n,wins=w,win_pct=100*w/n if n else np.nan,max_loss_streak=int(np.diff(bad).max()-1),net_per100_at1p8=100*(1.8*w-n)/n if n else np.nan))
 return pd.DataFrame(rows)
def main():
 a=argparse.ArgumentParser();a.add_argument('--symbol',choices=['XAUUSD','USDJPY','both'],default='both');a.add_argument('--local-only',action='store_true');a.add_argument('--max-files',type=int,default=0);args=a.parse_args()
 L=[];coverage=[];files=[]
 for s in SRC:
  if args.symbol not in ['both',s]:continue
  mf=manifest(s)
  if args.max_files:mf=mf[:args.max_files]
  for x in mf:
   p=D/(pathlib.Path(x['path']).name if s=='XAUUSD' else 'USDJPY-2025.csv')
   if args.local_only and not p.exists():continue
   p=fetch(x);files.append(dict(**x,local=p.name));print('verified',p.name,flush=True)
  paths=[D/x['local'] for x in files if x['symbol']==s]
  if s=='XAUUSD':
   for mo in range(1,13):
    pp=[p for p in paths if f'2025-{mo:02}-' in p.name]
    if not pp:continue
    q=normalize(pd.concat([pd.read_parquet(p,columns=['timestamp','bid_price','ask_price']) for p in pp],ignore_index=True),s)
    r,c=evaluate(q,s,f'2025-{mo:02}');L.append(r);coverage.append(c)
  elif paths:
   # Year CSV processed in chunks, month boundaries only reset. Assumes chronological source; audit.
   pending=None;last=-1
   for chunk in pd.read_csv(paths[0],usecols=['timestamp','bid','ask'],chunksize=1000000):
    q=normalize(chunk,s);assert q.ms.iloc[0]>=last;last=q.ms.iloc[-1]
    if pending is not None:q=pd.concat([pending,q],ignore_index=True)
    mo=pd.to_datetime(q.ms,unit='ms',utc=True).dt.strftime('%Y-%m');tail=mo.iloc[-1]
    for label in mo.unique():
     if label==tail:continue
     r,c=evaluate(q[mo.eq(label)].copy(),s,label);L.append(r);coverage.append(c)
    pending=q[mo.eq(tail)].copy()
   if pending is not None and len(pending):
    r,c=evaluate(pending,s,tail);L.append(r);coverage.append(c)
 pd.DataFrame(files).to_csv(O/'file_manifest.csv',index=False);pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False)
 if not L:raise RuntimeError('No verified inputs')
 r=pd.concat(L).sort_values(['symbol','touch_ms']);r['month']=pd.to_datetime(r.touch_ms,unit='ms',utc=True).dt.strftime('%Y-%m');r['day']=pd.to_datetime(r.touch_ms,unit='ms',utc=True).dt.strftime('%Y-%m-%d')
 r.to_csv(O/'events.csv.gz',index=False,compression={'method':'gzip','mtime':0});g=summarize(r);g.to_csv(O/'results.csv',index=False)
 r.assign(touch_win=r.touch_move>1e-8,confirm_win=r.confirm_move>1e-8).groupby(['symbol','day','first_touch']).agg(n=('touch_move','size'),touch_wins=('touch_win','sum'),confirm_wins=('confirm_win','sum')).reset_index().to_csv(O/'daily.csv',index=False)
 print(g[(g.period=='all')].to_string(index=False))
if __name__=='__main__':main()
