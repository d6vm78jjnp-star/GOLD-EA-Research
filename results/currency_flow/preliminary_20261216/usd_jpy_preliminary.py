"""Preliminary USDJPY study on repository BID candles (not a 6-year verification).
Usage: python usd_jpy_preliminary.py --data prices --out output
All timestamps UTC; signal at candle close, entry subsequent minute open.
Costs are assumed all-inclusive round-trip pips. No actual ask quote available.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

P=argparse.ArgumentParser()
P.add_argument('--data',default='prices');P.add_argument('--out',default='output')
P.add_argument('--split',default='2026-04-02')
a=P.parse_args(); root=Path(a.data); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
split=pd.Timestamp(a.split,tz='UTC')
symbols=['USDJPY','EURUSD','XAUUSD','XAGUSD']
def load(s):
    f=sorted((root/s).glob('*.csv'))
    if not f: raise RuntimeError('missing '+s)
    d=pd.concat([pd.read_csv(x) for x in f],ignore_index=True)
    d['datetime']=pd.to_datetime(d.datetime,utc=True)
    d=d.set_index('datetime').sort_index()
    assert not d.index.has_duplicates
    assert ((d.low<=d[['open','close']].min(axis=1))&(d.high>=d[['open','close']].max(axis=1))&(d.low>0)).all()
    return d
D={s:load(s) for s in symbols}
coverage=[]
for s,d in D.items():
    coverage.append(dict(symbol=s,first=d.index.min(),last=d.index.max(),rows=len(d),active_rows=int((d.volume>0).sum()),zero_volume=int((d.volume<=0).sum())))
pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
idx=D['USDJPY'].index
open_=D['USDJPY'].open.reindex(idx)
active=pd.DataFrame({s:D[s].volume.reindex(idx).gt(0) for s in symbols})
close=pd.DataFrame({s:D[s].close.reindex(idx) for s in symbols}).where(active)
log=np.log(close)
# Require uninterrupted active minutes throughout the return window
def ret(w):
    return log.diff(w).where(active.rolling(w+1).sum().eq(w+1))
# close-to-close same-window & after signal open-to-open future
cor=[]
for w in [1,3,5,10,15,30,60]:
    r=ret(w)
    for s in symbols[1:]:
        for h in [0,1,3,5,10,15,30,60]:
            y=r.USDJPY if h==0 else np.log(open_.shift(-1-h)/open_.shift(-1)).where(active.USDJPY.rolling(h+1).sum().shift(-1-h).eq(h+1))
            for label,cond in [('all',pd.Series(True,index=idx)),('train',idx+pd.Timedelta(minutes=h+1 if h else 0)<split),('test',idx>=split)]:
                z=pd.concat([(-r[s]).rename('driver'),y.rename('target')],axis=1).loc[cond].dropna()
                if len(z)>4:
                    cor.append(dict(source=s,lookback=w,horizon=h,period=label,n=len(z),corr=z.driver.corr(z.target),sign_agree=float((np.sign(z.driver)==np.sign(z.target)).mean())))
pd.DataFrame(cor).to_csv(out/'lead_lag.csv',index=False)

def cper(b):
    up=b.close>b.high.shift(1).rolling(5).max()
    dn=b.close<b.low.shift(1).rolling(5).min()
    state=pd.Series(np.select([up,dn],[1.,-1.],default=np.nan),index=b.index).ffill().fillna(0)
    return state
# UTC bucket, only completed buckets with actual source activity (partial boundary omitted)
d=D['USDJPY'].loc[active.USDJPY]
signals={}
base_rows=[]; base_trades=[]
def metrics(q):
    q=np.asarray(q,float)
    pos=q[q>0].sum();neg=-q[q<0].sum()
    e=np.r_[0,np.cumsum(q)]
    return dict(n=len(q),pf=pos/neg if neg>0 else (np.inf if pos>0 else np.nan),win=(q>0).mean() if len(q) else np.nan,net_pips=q.sum(),max_closed_dd_pips=(np.maximum.accumulate(e)-e).max())
# next active price at or after end of bucket; no spread quote, fixed fee scenario
for tf in [1,5,15,30,60,240,1440]:
    rule=f'{tf}min'
    b=d.resample(rule,label='left',closed='left').agg(dict(open='first',high='max',low='min',close='last')).dropna()
    b=b.loc[(b.index>=idx[0])&(b.index+pd.Timedelta(minutes=tf)<=idx[-1]+pd.Timedelta(minutes=1))]
    st=cper(b);ev=st[(st!=st.shift(fill_value=0))&(st!=0)]
    signal_time=ev.index+pd.Timedelta(minutes=tf)
    entry=d.index.searchsorted(signal_time)
    valid=entry<len(d)
    e=entry[valid];direc=ev.to_numpy()[valid]
    if tf==1: signals['cper']=st.reindex(idx).fillna(0)
    gross=d.open.to_numpy()[e[1:]]-d.open.to_numpy()[e[:-1]]
    gross=gross*direc[:-1]/.01
    for cost in [0,1,2]:
        q=gross-cost
        base_rows.append(dict(tf_min=tf,cost_pips=cost,**metrics(q)))
        if cost==1:
            for en,ex,s,p in zip(e[:-1],e[1:],direc[:-1],q):
                base_trades.append(dict(tf_min=tf,entry=d.index[en],exit=d.index[ex],side=int(s),net_pips=p))
pd.DataFrame(base_rows).to_csv(out/'cper_baseline.csv',index=False)
pd.DataFrame(base_trades).to_csv(out/'cper_trades_cost1.csv',index=False)
# Entrant events only. No overlapping positions. Order valid for next minute only; exit at first available open at or after planned hold.
# Source direction is USD proxy only; metals not independent JPY information.
def backtest(sig,h,period,filter_cper=False):
    sig=sig.where(sig.ne(sig.shift(fill_value=0)),0)
    if filter_cper:
        sig=sig.where(sig==signals['cper'],0)
    v=sig.to_numpy()
    cand=np.flatnonzero(v)
    o=open_.to_numpy()
    tradable=np.flatnonzero(active.USDJPY.to_numpy())
    orders=[];last=-1
    for t in cand:
        e=t+1
        if e>=len(o) or e<last or not active.USDJPY.iloc[e]:continue
        xx=tradable.searchsorted(e+h)
        if xx>=len(tradable):continue
        x=tradable[xx]
        if period=='train' and idx[x]>=split:continue
        if period=='test' and idx[t]<split:continue
        gross=v[t]*(o[x]-o[e])/.01
        orders.append((t,e,x,int(v[t]),gross));last=x
    return orders
rows=[]; trades=[]
for w in [1,3,5,10,15,30,60]:
    r=ret(w)
    signs=np.sign(-r[symbols[1:]])
    cfg={s:signs[s] for s in symbols[1:]}
    cfg['EUR+GOLD']=signs.EURUSD.where(signs.EURUSD==signs.XAUUSD,0)
    cfg['all3']=signs.EURUSD.where((signs.EURUSD==signs.XAUUSD)&(signs.EURUSD==signs.XAGUSD),0)
    for name,ss in cfg.items():
        ss=ss.fillna(0)
        for h in [1,3,5,10,15,30,60]:
            for cp in [False,True]:
                for period in ['train','test','all']:
                    o=backtest(ss,h,period,cp)
                    gross=np.array([x[-1] for x in o])
                    for cost in [0,1,2]:
                        q=gross-cost
                        rows.append(dict(source=name,lookback=w,hold=h,cper=cp,period=period,cost_pips=cost,**metrics(q)))
                    if w==15 and h==15 and not cp and period=='all':
                        trades.extend(dict(source=name,signal=idx[t],entry=idx[e],exit=idx[x],side=s,gross_pips=g,net_pips=g-1) for t,e,x,s,g in o)
pd.DataFrame(rows).to_csv(out/'proxy_results.csv',index=False)
pd.DataFrame(trades).to_csv(out/'proxy_trades_15m.csv',index=False)
print(pd.DataFrame(coverage).to_string(index=False))
print(pd.DataFrame(base_rows).query('cost_pips==1').to_string(index=False))
