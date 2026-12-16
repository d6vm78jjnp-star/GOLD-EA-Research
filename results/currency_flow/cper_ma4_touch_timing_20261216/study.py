"""OHLC-only partial identification of intrabar touch at known prior MA, not a tick backtest."""
import pandas as pd,numpy as np,pathlib,hashlib
O=pathlib.Path(__file__).parent;D=pathlib.Path('alt_data');rows=[];rec=[];cov=[]
for s in ['XAUUSD','USDJPY']:
 p=D/(s+'.parquet');d=pd.read_parquet(p).set_index('Time').sort_index()
 cov.append(dict(symbol=s,n=len(d),start=d.index.min(),end=d.index.max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 g=d.index.to_series().diff().ne(pd.Timedelta(minutes=1)).cumsum();C=d.Close;H=d.High;L=d.Low;Op=d.Open
 hi=H.groupby(g).transform(lambda x:x.shift().rolling(5).max());lo=L.groupby(g).transform(lambda x:x.shift().rolling(5).min())
 raw=pd.Series(np.select([C>hi,C<lo],[1,-1],0),index=d.index);state=raw.replace(0,np.nan).groupby(g).ffill()
 prior=state.groupby(g).shift();run=(prior.ne(prior.shift())|g.ne(g.shift())).cumsum()
 phase=np.select([d.index<pd.Timestamp('2026-02-01',tz='UTC'),d.index<pd.Timestamp('2026-04-01',tz='UTC')],['train','validation'],default='test')
 ts=d.index.to_series();valid=(ts.shift(-1)-ts==pd.Timedelta(minutes=1))&(ts.shift(-2)-ts==pd.Timedelta(minutes=2));valid &= pd.Series(phase,index=d.index).shift(-2).eq(phase)
 for kind in ['SMA','EMA']:
  ma=C.groupby(g).transform(lambda x:x.rolling(4).mean() if kind=='SMA' else x.ewm(span=4,adjust=False,min_periods=20).mean())
  ref=ma.groupby(g).shift();pc=C.groupby(g).shift()
  # Known prior state. Start the minute strictly on trend side of MA to remove opening-beyond-MA ambiguity.
  touch=prior.notna()&((pc-ref)*prior>0)&((Op-ref)*prior>0)&(L<=ref)&(H>=ref)
  first=touch&(touch.groupby(run).cumsum()==1)
  # Offset of first crossing unknown. Next minute's high/low bound quote at +60s.
  # Hypothetical EXACT fill at fixed MA; not guaranteed from OHLC. No fabricated timestamps.
  lower=np.where(prior>0,L.shift(-1)-ref,ref-H.shift(-1))
  upper=np.where(prior>0,H.shift(-1)-ref,ref-L.shift(-1))
  # Conservative unknown fill within observed candle on crossed side, conditional on no latency.
  # Price can skip MA; entry on cross-side price could be more favorable for trend-follow.
  optimistic=np.where(prior>0,H.shift(-1)-L,H-L.shift(-1))
  close_ret=(Op.shift(-2)-Op.shift(-1))*prior
  for label,base in [('all',touch),('first',first)]:
   for side in ['both','long','short']:
    sub=base&valid&((prior==1) if side=='long' else (prior==-1) if side=='short' else True)
    for per in ['train','validation','test','all']:
     m=sub&((phase==per) if per!='all' else True);n=m.sum()
     definite_win=(lower[m]>1e-8).sum();possible_win=(upper[m]>1e-8).sum();close_win=(close_ret[m]>1e-8).sum();survive=m&(state==prior)
     rows.append(dict(symbol=s,ma=kind+'4',touch=label,side=side,period=per,n=n,exact_ma_guaranteed_wins=int(definite_win),exact_ma_possible_wins=int(possible_win),exact_ma_win_bound_lo=100*definite_win/n if n else np.nan,exact_ma_win_bound_hi=100*possible_win/n if n else np.nan,cross_quote_unknown_fill_possible_win_hi=100*(optimistic[m]>1e-8).sum()/n if n else np.nan,close_wins_same_events=int(close_win),close_win_pct_same_events=100*close_win/n if n else np.nan,close_still_cper_n=int(survive.sum()),close_still_cper_win_pct=100*(close_ret[survive]>1e-8).mean() if survive.sum() else np.nan))
   m=base&valid
   rec.append(pd.DataFrame(dict(symbol=s,ma=kind+'4',touch=label,period=phase[m],bar_open=d.index[m],prior_cper=prior[m].astype(int),fixed_ma=ref[m],entry_minute_low=L[m],entry_minute_high=H[m],expiry_minute_low=L.shift(-1)[m],expiry_minute_high=H.shift(-1)[m],exact_ma_bound_lo=lower[m],exact_ma_bound_hi=upper[m],confirmed_entry=Op.shift(-1)[m],confirmed_expiry=Op.shift(-2)[m],confirmed_pnl_directional=close_ret[m],confirmed_cper_survives=(state[m]==prior[m]))).reset_index(drop=True))
r=pd.DataFrame(rows);r.to_csv(O/'bounds.csv',index=False);pd.DataFrame(cov).to_csv(O/'coverage.csv',index=False)
# Keep first-touch event records; all-touch counts reproducible from code.
t=pd.concat(rec);t[t.touch.eq('first')].to_csv(O/'first_touch_events.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print(r[(r.period=='test')&(r.side=='long')][['symbol','ma','touch','n','exact_ma_win_bound_lo','exact_ma_win_bound_hi','close_win_pct_same_events','close_still_cper_win_pct']].to_string(index=False))
