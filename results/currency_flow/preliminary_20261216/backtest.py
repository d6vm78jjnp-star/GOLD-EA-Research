"""Preliminary Bid-only study of pinned repo snapshot. Run from repo root.
Python 3.11+, pandas, numpy. No trades live. Assumed costs are NOT observed Ask.
Uses USD-only proxy, not True USDJPY. All times UTC, bar timestamps are opens.
"""
from pathlib import Path
import hashlib
import itertools
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
DATA=Path('data')
SIGNS={'EURUSD':-1,'GBPUSD':-1,'AUDUSD':-1,'NZDUSD':-1,'USDCHF':1,'USDCAD':1}
# Fixed subsets selected before looking at outcomes; maximizes overlap on second day.
SETS={3:['EURUSD','GBPUSD','AUDUSD'],4:['EURUSD','GBPUSD','AUDUSD','USDCHF'],5:['EURUSD','GBPUSD','AUDUSD','USDCHF','USDCAD'],6:list(SIGNS)}
COSTS=[('bid_only',0.,0.),('assumed_low',.002,.10),('assumed_base',.008,.10),('assumed_stress',.015,.10)]
# 0.01 standard lot=1000 USD. Fee in USD converted at exit bid.
audits=[]
def read(s):
    frames=[]
    for p in sorted((DATA/s).glob('*.csv')):
        raw=p.read_bytes()
        d=pd.read_csv(p,parse_dates=['datetime']).set_index('datetime').sort_index()
        pdate=pd.Timestamp(p.stem,tz='UTC')
        valid=(d.low<=d[['open','close']].min(axis=1)) & (d.high>=d[['open','close']].max(axis=1)) & (d.low>0) & (d.volume>=0)
        if not valid.all() or not d.index.is_unique or not (d.index.normalize()==pdate).all() or not np.isfinite(d.to_numpy()).all(): raise ValueError(p)
        audits.append(dict(symbol=s,file=str(p),sha256=hashlib.sha256(raw).hexdigest(),git_blob_sha1=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest(),rows=len(d),active=int((d.volume>0).sum()),flat=int((d.high==d.low).sum()),weekend=int(pdate.dayofweek>=5),missing_minutes=1440-len(d),from_utc=d.index.min(),to_utc=d.index.max()))
        if pdate.dayofweek>=5: continue
        frames.append(d)
    if not frames:return pd.DataFrame()
    d=pd.concat(frames).sort_index()
    if not d.index.is_unique:raise ValueError(s+' duplicate')
    return d

prices={s:read(s) for s in ['USDJPY',*SIGNS]}
pd.DataFrame(audits).to_csv(OUT/'data_audit.csv',index=False)
usd=prices['USDJPY']
def segments(d):
    return [x for _,x in d.groupby(d.index.to_series().diff().ne(pd.Timedelta(minutes=1)).cumsum())]

def cper(seg,minutes):
    # only complete UTC-aligned bars, never partial aggregate at boundary
    g=seg.resample(f'{minutes}min',label='left',closed='left')
    bars=g.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'})
    bars=bars[g.size()==minutes]
    raw=pd.Series(np.select([bars.close>bars.high.shift().rolling(5).max(),bars.close<bars.low.shift().rolling(5).min()],[1,-1],0),index=bars.index)
    raw=raw.where(bars.volume>0,0)
    raw=raw[raw!=0]
    raw=raw[raw.ne(raw.shift())] # suppress same direction until opposite
    raw.index=raw.index+pd.Timedelta(minutes=minutes) # available only after close
    return raw

def fill(seg,t,delay=0):
    earliest=t+pd.Timedelta(minutes=delay)
    i=seg.index.searchsorted(earliest)
    while i<len(seg) and seg.volume.iloc[i]<=0:
        i+=1
    if i>=len(seg) or seg.index[i]>earliest+pd.Timedelta(minutes=5):return None
    return i

def trade(seg,i,j,d,signal,model):
    if j<=i:return None
    entry=float(seg.open.iloc[i]);exit=float(seg.open.iloc[j])
    excursion=seg.iloc[i:j]
    fav=(excursion.high.max()-entry if d==1 else entry-excursion.low.min())
    adv=(excursion.low.min()-entry if d==1 else entry-excursion.high.max())
    gross=1000*d*(exit-entry)
    obj=dict(model=model,signal_utc=signal,entry_utc=seg.index[i],exit_utc=seg.index[j],direction=d,entry_bid=entry,exit_bid=exit,gross_jpy=gross,mfe_bid_pips=max(0,fav,d*(exit-entry))/.01,mae_bid_pips=min(0,adv,d*(exit-entry))/.01)
    for name,spread,fee in COSTS:obj[name+'_jpy']=gross-1000*spread-fee*exit
    return obj

trades=[];meta=[]
for tf in [1,5,15,30,60,240,1440]:
    for delay in [0,1]:
        name=f'CPER_M{tf}_delay{delay}'
        unfinished=signals=unfilled=0
        for seg in segments(usd):
            p=None
            for t,d in cper(seg,tf).items():
                signals+=1
                i=fill(seg,t,delay)
                if i is None:unfilled+=1;continue
                if p is not None and p[1]==d:continue
                if p is not None:
                    rec=trade(seg,p[0],i,p[1],p[2],name)
                    if rec:trades.append(rec)
                p=(i,d,t)
            if p is not None:unfinished+=1 # censor at discontinuity, do not invent fill
        meta.append(dict(model=name,signals=signals,unfilled_or_unmeasurable=unfilled,censored_open=unfinished))

events=[]
primary={(3,5,.67,False),(4,5,.67,False),(5,5,.67,False),(6,5,.67,False),(5,5,.67,True),(5,15,1.,False),(5,1,1.,False),(6,5,1.,True)}
# Compare explicit fixed USD-only subsets (not true JPY strength), sign threshold
# .67 is defined as 2/3 exact, 0.83 as 5/6 exact, not decimal rounded.
for k,ss in SETS.items():
    joined=usd.copy()
    for s in ss:
        joined=joined.join(prices[s][['close','volume']].rename(columns={'close':s,'volume':s+'_v'}),how='inner')
    # each segment is contiguous common history, no cross-cut rolling windows
    for window,threshold,gated in itertools.product([1,3,5,10,15,30,60],[.5,.67,.83,1.],[False,True]):
        ratio={.5:.5,.67:2/3,.83:5/6,1.:1.}[threshold]
        model=f'USDproxy_{k}ccy_W{window}_agree{threshold}_CPER{int(gated)}'
        n_sig=n_cut=n_used=n_censored=0
        for seg in segments(joined):
            signed=pd.DataFrame({s:SIGNS[s]*np.log(seg[s]).diff(window) for s in ss})
            valid=signed.notna().all(axis=1)&(seg[[s+'_v' for s in ss]]>0).all(axis=1)&(seg[[s+'_v' for s in ss]].shift(window)>0).all(axis=1)&(seg.volume>0)
            up=(signed>0).sum(axis=1);down=(signed<0).sum(axis=1)
            raw=pd.Series(np.select([(up>=ratio*k)&(up>down),(down>=ratio*k)&(down>up)],[1,-1],0),index=seg.index).where(valid,0)
            if gated:
                # state indexed by availability, queried at each M1 close
                c=cper(seg,1)
                z=c.reindex(seg.index+pd.Timedelta(minutes=1),method='ffill').fillna(0).to_numpy() if len(c) else np.zeros(len(seg))
                raw=raw.where(raw.to_numpy()==z,0)
            event=raw[(raw!=0)&raw.ne(raw.shift())]
            next_i=0
            opens=seg.open.to_numpy(); highs=seg.high.to_numpy(); lows=seg.low.to_numpy(); vol=seg.volume.to_numpy()
            for stamp,d0 in event.items():
                d=int(d0);t=stamp+pd.Timedelta(minutes=1);n_sig+=1
                # fixed-next-minute open only (no zero volume pseudo execution)
                i=seg.index.searchsorted(t)
                if i>=len(seg) or seg.index[i]!=t or vol[i]<=0:n_cut+=1;continue
                n_used+=1
                # For executable-proxy strategy, send a 5-minute exit order;
                # wait at most 5 additional minutes, then censor unavailable exit.
                if (k,window,threshold,gated) in primary and i>=next_i:
                    j=fill(seg,t+pd.Timedelta(minutes=5))
                    if j is None:
                        n_censored+=1;next_i=len(seg)
                    else:
                        rec=trade(seg,i,j,d,t,model)
                        if rec:trades.append(rec)
                        next_i=j
                for horizon in [1,3,5,10,15,30]:
                    j=i+horizon
                    if j>=len(seg) or vol[j]<=0:continue
                    entry=opens[i];exit=opens[j]
                    move=d*(exit-entry);gross=1000*move
                    fav=(highs[i:j].max()-entry) if d==1 else (entry-lows[i:j].min())
                    adv=(lows[i:j].min()-entry) if d==1 else (entry-highs[i:j].max())
                    # event study overlaps by design, not tradable portfolio
                    events.append((model,horizon,t,gross,gross-8-.10*exit,max(0,fav,move)/.01,min(0,adv,move)/.01))
        if (k,window,threshold,gated) in primary:meta.append(dict(model=model,signals=n_sig,unfilled_or_unmeasurable=n_cut,censored_open=n_censored))

cols=['model','horizon_min','signal_utc','gross_jpy','assumed_base_jpy','mfe_bid_pips','mae_bid_pips']
ev=pd.DataFrame(events,columns=cols)
ev['date']=pd.to_datetime(ev.signal_utc,utc=True).dt.strftime('%Y-%m-%d')
def summarize(x,c):
    win=x[x>0].sum();loss=-x[x<0].sum()
    return dict(trades=len(x),win_rate_pct=100*(x>0).mean() if len(x) else np.nan,pf=win/loss if loss else np.nan,net_jpy=x.sum())
es=[]
for (model,h),g in ev.groupby(['model','horizon_min']):
    for date,p in [('all',g),*list(g.groupby('date'))]:
        es.append(dict(model=model,horizon_min=h,date=date,**summarize(p.assumed_base_jpy,'assumed_base'),gross_mean_jpy=p.gross_jpy.mean(),mfe_mean_pips=p.mfe_bid_pips.mean(),mae_mean_pips=p.mae_bid_pips.mean()))
pd.DataFrame(es).to_csv(OUT/'event_study.csv',index=False)
tr=pd.DataFrame(trades)
tr=tr.sort_values(['model','entry_utc','exit_utc'])
tr.to_csv(OUT/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
rows=[];daily=[]
for m in meta:
    g=tr[tr.model==m['model']]
    for cost,_,_ in COSTS:
        x=g[cost+'_jpy'];eq=np.r_[0,x.cumsum().values];dd=(np.maximum.accumulate(eq)-eq).max()
        rows.append(dict(**m,cost=cost,**summarize(x,cost),closed_equity_dd_jpy=dd,mean_gross_jpy=g.gross_jpy.mean(),max_single_bid_mae_jpy=1000*.01*min(0,g.mae_bid_pips.min()) if len(g) else np.nan))
        for date,p in g.groupby(pd.to_datetime(g.exit_utc,utc=True).dt.date):
            daily.append(dict(model=m['model'],date=date,cost=cost,**summarize(p[cost+'_jpy'],cost)))
pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
pd.DataFrame(daily).to_csv(OUT/'daily.csv',index=False)
print(pd.DataFrame(rows).query("cost=='assumed_base'").to_string(index=False))
print('trade records',len(tr),'event observations (overlapping, not trades)',len(ev))
