"""CPER True USDJPY state-exit research. Real historical OHLC, not actual Bid/Ask.
Run: python backtest.py --data /path/to/alt_data --out /path/to/out
Requires pandas/numpy/pyarrow. Source and hashes in source_coverage.csv.
CSV results are computed from the specified data, never fabricated.
"""
import argparse, hashlib, pathlib, math
import numpy as np
import pandas as pd

PAIRS=[('EURUSD','EURJPY',-1),('GBPUSD','GBPJPY',-1),('AUDUSD','AUDJPY',-1),
       ('NZDUSD','NZDJPY',-1),('USDCHF','CHFJPY',1),('USDCAD','CADJPY',1)]
SYMBOLS=['USDJPY']+[s for u,j,_ in PAIRS for s in (u,j)]
SPLIT=pd.Timestamp('2026-03-01',tz='UTC')
COSTS=(0,1,2.4)
# Match the original indicator's exact time endpoint comparison; no fill of missing prices.
def load_data(directory):
    raw={}; coverage=[]
    for symbol in SYMBOLS:
        f=directory/(symbol+'.parquet')
        d=pd.read_parquet(f).set_index('Time').sort_index()
        assert d.index.is_unique and d.index.tz is not None
        d.index=d.index.tz_convert('UTC')
        assert (d.index.asi8%60_000_000_000==0).all()
        v=d[['Open','High','Low','Close']].to_numpy()
        assert np.isfinite(v).all() and (v>0).all()
        assert (d.High>=d[['Open','Close']].max(axis=1)).all()
        assert (d.Low<=d[['Open','Close']].min(axis=1)).all()
        coverage.append(dict(symbol=symbol,rows=len(d),first=d.index.min(),last=d.index.max(),
            gap_events=int((d.index.to_series().diff()>pd.Timedelta(minutes=1)).sum()),
            sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        raw[symbol]=d
    # Keep every actual USDJPY bar in common date coverage (no lookahead when computing signal).
    start=max(d.index.min() for d in raw.values()); end=min(d.index.max() for d in raw.values())
    q=raw['USDJPY'].loc[start:end]
    return raw,q,pd.DataFrame(coverage)

def signals(raw,ix,w,agreement,min_common=5):
    prev=ix-pd.Timedelta(minutes=w)
    U=[];J=[]
    for u,j,sgn in PAIRS:
        a=raw[u].Close; b=raw[j].Close
        ur=sgn*np.log(a.reindex(ix).to_numpy()/a.reindex(prev).to_numpy())
        jr=-np.log(b.reindex(ix).to_numpy()/b.reindex(prev).to_numpy())
        good=np.isfinite(ur)&np.isfinite(jr)
        U.append(np.where(good,ur,np.nan));J.append(np.where(good,jr,np.nan))
    U=np.array(U).T; J=np.array(J).T
    n=np.isfinite(U).sum(1);valid=n>=min_common
    need=np.ceil(n*agreement-1e-12)
    ub=valid&((U>0).sum(1)>=need);us=valid&((U<0).sum(1)>=need)
    jb=valid&((J>0).sum(1)>=need);js=valid&((J<0).sum(1)>=need)
    state=np.select([ub&js,us&jb],[1,-1],0).astype('int8')
    diff=np.divide(np.nansum(U-J,axis=1),n,out=np.zeros(len(n)),where=n>0)
    return state,valid,ub,us,jb,js,diff,n

def simulate(q,flow,mode):
    state,valid,ub,us,jb,js,diff,n=flow
    ts=q.index.asi8//60_000_000_000
    o=q.Open.to_numpy();cl=q.Close.to_numpy()
    # A close-time condition becomes tradable on the next observed M1 open.
    # Missing target minute: no stale new entry; existing position exits on first actual open.
    # At the scheduled split/end, close remaining exposure at final observable close.
    split=int(np.searchsorted(q.index,SPLIT))
    trades=[]
    for name,l,r in [('train',0,split),('test',split,len(q))]:
        if r-l<2:continue
        entry=-1; side=0; strength=0.; open_signal=-1
        for i in range(l+1,r):
            k=i-1
            contiguous=ts[i]==ts[k]+1
            s=int(state[k])
            prev=int(state[k-1]) if k>0 and ts[k]==ts[k-1]+1 else 0
            event=s!=0 and s!=prev
            if not valid[k]:event=False
            if side:
                one=(ub[k] if side==1 else us[k])
                two=(js[k] if side==1 else jb[k])
                reason=''
                if not contiguous: reason='quote_gap'
                elif not valid[k]:reason='missing_cross'
                elif s==-side:reason='opposite'
                elif mode=='either' and not(one and two):reason='either_failed'
                elif mode=='both' and not(one or two):reason='both_failed'
                elif mode=='half_diff' and side*diff[k]<=0.5*strength:reason='half_diff'
                if reason:
                    trades.append((name,open_signal,entry,k,i,side,o[entry],o[i],reason))
                    side=0
            if side==0 and contiguous and event:
                side=s;entry=i;open_signal=k;strength=side*diff[k]
        if side:
            i=r-1
            trades.append((name,open_signal,entry,i,i,side,o[entry],cl[i],'split_or_end_close'))
    cols=['period','signal_idx','entry_idx','exit_signal_idx','exit_idx','direction','entry_price','exit_price','exit_reason']
    t=pd.DataFrame(trades,columns=cols)
    if len(t):
        for c in ['signal','entry','exit_signal','exit']:
            t[c]=q.index.take(t[c+'_idx'].to_numpy())
        t['exit']=t['exit']+pd.to_timedelta((t.exit_reason=='split_or_end_close').astype(int),unit='min')
        t['signal']=t['signal']+pd.Timedelta(minutes=1)
        t['exit_signal']=t['exit_signal']+pd.Timedelta(minutes=1)
        t['gross_pips']=(t.exit_price-t.entry_price)*t.direction*100
        t['hold_min']=(t.exit-t.entry).dt.total_seconds()/60.
        assert (t.entry>=t.signal).all()
        assert (t.exit>=t.entry).all()
        assert (t.entry.iloc[1:].reset_index(drop=True)>=t.exit.iloc[:-1].reset_index(drop=True)).all()
    return t

def stats(t,cost):
    if not len(t):return dict(trades=0,pf=np.nan,win_pct=np.nan,net_jpy=0,closed_dd_jpy=0,avg_hold_min=np.nan,buy_trades=0,sell_trades=0,avg_net_pips=np.nan)
    p=t.gross_pips.to_numpy()-cost
    gross_win=p[p>1e-9].sum();gross_loss=-p[p<-1e-9].sum()
    eq=np.r_[0,np.cumsum(p*10)]
    return dict(trades=len(p),pf=gross_win/gross_loss if gross_loss else np.nan,
       win_pct=100*np.mean(p>1e-9),net_jpy=10*p.sum(),
       closed_dd_jpy=(np.maximum.accumulate(eq)-eq).max(),avg_hold_min=t.hold_min.mean(),
       buy_trades=int((t.direction==1).sum()),sell_trades=int((t.direction==-1).sum()),avg_net_pips=p.mean())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    raw,q,cov=load_data(a.data);cov.to_csv(a.out/'source_coverage.csv',index=False)
    print('USDJPY bars',len(q),'from',q.index[0],'through',q.index[-1],flush=True)
    rows=[];base_trades=[]; cache={};flow_info=[]
    for w in (3,5,10,15,30,60):
        for ag in (2/3,.8,1.):
            flow=signals(raw,q.index,w,ag);state,valid,*_=flow
            flow_info.append(dict(lookback=w,agreement=ag,valid_bars=int(valid.sum()),invalid_bars=int((~valid).sum()),buy_bars=int((state==1).sum()),sell_bars=int((state==-1).sum())))
            for mode in ('either','both','half_diff'):
                t=simulate(q,flow,mode)
                key=(w,ag,mode)
                cache[key]=t
                for period in ('train','test','all'):
                    d=t if period=='all' else t[t.period==period]
                    for cost in COSTS:
                        rows.append(dict(lookback=w,agreement=ag,exit_mode=mode,period=period,cost_pips=cost,**stats(d,cost)))
                if w==15 and ag==.8:
                    t=t.copy();t.insert(0,'exit_mode',mode);t['net_jpy_cost1']=(t.gross_pips-1)*10;t['net_jpy_cost2_4']=(t.gross_pips-2.4)*10
                    base_trades.append(t)
    r=pd.DataFrame(rows);r.to_csv(a.out/'grid.csv',index=False)
    pd.DataFrame(flow_info).to_csv(a.out/'signal_coverage.csv',index=False)
    base=r[(r.lookback==15)&(r.agreement==.8)];base.to_csv(a.out/'base_results.csv',index=False)
    pd.concat(base_trades).to_csv(a.out/'base_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    # Rank only train at 2.4 pips, min 100 closed trades, then expose chronological test.
    rank=r[(r.period=='train')&(r.cost_pips==2.4)&(r.trades>=100)].sort_values(['pf','trades'],ascending=False)
    selected=[]
    for mode in ('either','both','half_diff'):
        z=rank[rank.exit_mode==mode]
        if len(z):
            b=z.iloc[0];key=(int(b.lookback),float(b.agreement),mode)
            selected.append(r[(r.lookback==key[0])&(r.agreement==key[1])&(r.exit_mode==mode)])
    pd.concat(selected).to_csv(a.out/'train_selected.csv',index=False)
    print(base[(base.period=='test')&(base.cost_pips!=0)].to_string(index=False),flush=True)
    print('training-selected TEST @2.4:',pd.concat(selected).query("period=='test' and cost_pips==2.4").to_string(index=False),flush=True)
    print('baseline all:',base.query("period=='all' and cost_pips==2.4").to_string(index=False),flush=True)
if __name__=='__main__':main()
