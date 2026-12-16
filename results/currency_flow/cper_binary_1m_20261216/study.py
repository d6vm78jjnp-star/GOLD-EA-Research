"""Original 5-bar CPER fixed expiry direction study, OHLC proxy, no live trading."""
import pathlib,hashlib,itertools,numpy as np,pandas as pd
O=pathlib.Path(__file__).parent;D=pathlib.Path('alt_data')
S=['USDJPY','XAUUSD'];TF=[1,5,15,30,60,240,1440];H=[1];phase=['train','validation','test']
cut1=pd.Timestamp('2026-02-01',tz='UTC');cut2=pd.Timestamp('2026-04-01',tz='UTC')
rows=[];recs=[];audits=[]
def met(v):
 n=len(v);w=int((v>1e-8).sum());l=int((v< -1e-8).sum());t=n-w-l
 return dict(n=n,wins=w,losses=l,ties=t,win_pct=100*w/n if n else np.nan,win_pct_no_ties=100*w/(w+l) if w+l else np.nan,net_per_100_stakes_p18=(1.8*w-n)*100/n if n else np.nan,net_per_100_stakes_p19=(1.9*w-n)*100/n if n else np.nan)
for symbol in S:
 p=D/(symbol+'.parquet');d=pd.read_parquet(p).set_index('Time').sort_index()
 assert d.index.is_unique and d.index.tz is not None and (d.index.second==0).all()
 assert (d.Low<=d[['Open','Close']].min(axis=1)).all() and (d.High>=d[['Open','Close']].max(axis=1)).all() and (d.Low>0).all()
 audits.append(dict(symbol=symbol,rows=len(d),first=d.index.min(),last=d.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 ix=pd.date_range(d.index.min(),d.index.max(),freq='min',tz='UTC');q=d.reindex(ix);n=len(ix)
 split=np.select([ix<cut1,ix<cut2],[0,1],2)
 op=q.Open.to_numpy();present=q.Close.notna().astype(int)
 for tf in TF:
  g=d.resample(f'{tf}min',label='left',closed='left')
  bars=g.agg({'Open':'first','High':'max','Low':'min','Close':'last'})
  complete=g.size()==tf
  bars=bars[complete] # no partially observed bars
  run=bars.index.to_series().diff().ne(pd.Timedelta(minutes=tf)).cumsum()
  hi=bars.High.groupby(run).transform(lambda x:x.shift().rolling(5).max())
  lo=bars.Low.groupby(run).transform(lambda x:x.shift().rolling(5).min())
  raw=pd.Series(np.select([bars.Close.to_numpy()>hi.to_numpy(),bars.Close.to_numpy()<lo.to_numpy()],[1,-1],0),index=bars.index)
  dirs=raw[raw!=0];groups=run.reindex(dirs.index)
  dirs=dirs[dirs.ne(dirs.groupby(groups).shift())]
  timing=dirs.index+pd.Timedelta(minutes=tf)
  entryidx=ix.get_indexer(timing);sig=dirs.to_numpy()
  for h in H:
   # Count signal decisions without using future availability to open later
   # overlapping positions. Expiry missing -> censored; split crossings excluded.
   nxt=-1;choose=[];censored=0
   # entry + h expiry, all underlying M1 observations required within window.
   avail=present.rolling(h+1).sum().shift(-h).to_numpy()==h+1
   for e,s in zip(entryidx,sig):
    if e<0 or e<nxt or not np.isfinite(op[e]):continue
    j=e+h;nxt=j
    if j>=n or not avail[e] or split[e]!=split[j]:
     censored+=1;continue
    choose.append((e,j,int(s)))
   a=np.array(choose,dtype=int).reshape(-1,3);moves=(op[a[:,1]]-op[a[:,0]])*a[:,2]
   for orient in [1,-1]:
    label='follow' if orient==1 else 'fade';model=f'{symbol}_M{tf}_H{h}_{label}'
    for i,ph in enumerate(phase):
     z=split[a[:,0]]==i
     rows.append(dict(symbol=symbol,timeframe=tf,expiry=h,model=model,orientation=label,period=ph,signals=len(dirs),censored_all=censored,**met(moves[z]*orient)))
    recs.append(pd.DataFrame(dict(model=model,symbol=symbol,timeframe=tf,expiry_min=h,orientation=label,signal_bar_open=ix[a[:,0]]-pd.Timedelta(minutes=tf),signal_available=ix[a[:,0]],entry=ix[a[:,0]],expiry=ix[a[:,1]],direction=a[:,2]*orient,entry_price=op[a[:,0]],expiry_price=op[a[:,1]],period=np.array(phase)[split[a[:,0]]],result=np.where(moves*orient>1e-8,'win',np.where(moves*orient< -1e-8,'loss','tie')))))
r=pd.DataFrame(rows);r.to_csv(O/'grid.csv',index=False);pd.DataFrame(audits).to_csv(O/'coverage.csv',index=False)
# Choose within each symbol/expiry by VALIDATION, minimum 200 train and validation.
t=r[r.period=='train'][['model','n']].rename(columns={'n':'train_n'})
v=r[r.period=='validation'].merge(t,on='model')
v=v[(v.n>=200)&(v.train_n>=200)].sort_values(['win_pct','n'],ascending=False)
sel=v.groupby(['symbol','expiry'],sort=True).head(1)
chosen=r[r.model.isin(sel.model)].sort_values(['symbol','expiry','period'])
chosen.to_csv(O/'selected.csv',index=False)
# Retain chosen expiry records rather than every variant.
archive=pd.concat([x for x in recs if len(x)])
for symbol,part in archive.groupby('symbol'):
 part.to_csv(O/f'trades_{symbol}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
archive['day']=archive.expiry.dt.date
daily=archive.groupby(['model','period','day']).result.value_counts().unstack(fill_value=0).reset_index()
for c in ['win','loss','tie']:
 if c not in daily:daily[c]=0
daily['n']=daily.win+daily.loss+daily.tie;daily['win_pct']=100*daily.win/daily.n;daily.to_csv(O/'daily.csv',index=False)
print('grid combinations',r.model.nunique(),'trade records',len(archive))
print('M1 test',r[(r.timeframe==1)&(r.period=='test')][['symbol','expiry','orientation','n','wins','ties','win_pct']].to_string(index=False))
print('selected test',chosen[chosen.period=='test'][['symbol','timeframe','expiry','orientation','n','wins','ties','win_pct']].to_string(index=False))

streaks=[]
for (symbol,tf,orient),g in archive.groupby(['symbol','timeframe','orientation']):
 for phase,z in [('all',g),('train',g[g.period=='train']),('validation',g[g.period=='validation']),('test',g[g.period=='test'])]:
  z=z.sort_values('entry');run=peak=0;largest=1;net=0.;min_liq=0.
  for result in z.result:
   bet=2**run;largest=max(largest,bet);min_liq=max(min_liq,bet-net)
   if result=='win':net+=.8*bet;run=0
   else:net-=bet;run+=1;peak=max(peak,run)
  streaks.append(dict(symbol=symbol,timeframe=tf,orientation=orient,period=phase,n=len(z),wins=int((z.result=='win').sum()),ties=int((z.result=='tie').sum()),win_pct=100*(z.result=='win').mean() if len(z) else np.nan,max_consecutive_losses=peak,max_bet_units=largest,losing_run_loss_units=2**peak-1,next_bet_after_max_units=2**peak,hypothetical_net_units_1p8=net,min_initial_units_for_all_observed_bets=min_liq))
t=pd.DataFrame(streaks);t.to_csv(O/'streaks.csv',index=False)
print(t[(t.orientation=='fade')&(t.period=='all')].to_string(index=False))
print(t[(t.orientation=='fade')&(t.period=='test')].to_string(index=False))
