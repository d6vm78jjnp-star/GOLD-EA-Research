"""Independent close-return lead/lag audit. No imputation; common UTC M1 grid.
GetData published OHLC sample: open may be stitched, quote side not verified.
HistData: fixed EST (-05), Bid-only. Does not simulate execution.
"""
import argparse,calendar,hashlib,io,json,pathlib,zipfile
import numpy as np,pandas as pd
S=['XAUUSD','XAGUSD','EURUSD','USDJPY']
TARGET_START=pd.Timestamp('2026-03-26',tz='UTC');TARGET_END=pd.Timestamp('2026-09-26',tz='UTC')
BASE=pathlib.Path(__file__).resolve().parent
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate(d,s):
    d=d.sort_index()
    assert isinstance(d.index,pd.DatetimeIndex) and d.index.tz is not None
    assert (d.index.asi8%60_000_000_000==0).all(),s
    assert d.index.is_unique,s
    assert np.isfinite(d[['open','high','low','close']].values).all(),s
    assert (d[['open','high','low','close']]>0).all().all(),s
    assert (d.high>=d[['open','close','low']].max(axis=1)).all(),s
    assert (d.low<=d[['open','close','high']].min(axis=1)).all(),s
    return d
def load_getdata(root):
    out={};manifest=[]
    for s in S:
        p=root/f'{s}.csv'; d=pd.read_csv(p)
        d.index=pd.to_datetime(d.pop('datetime'),utc=True)
        out[s]=validate(d,s)
        manifest.append(dict(symbol=s,file=p.name,sha256=hashfile(p),bytes=p.stat().st_size))
    return out,manifest
def load_histdata(root,months=False,keys=None):
    out={};manifest=[]
    for s in S:
        files=sorted(root.glob(f'DAT_ASCII_{s}_M1_*.zip'))
        files=[f for f in files if (len(f.stem.split('_')[-1])==6)==months and (keys is None or f.stem.split('_')[-1] in keys)]
        assert files,s
        all=[]
        for p in files:
            with zipfile.ZipFile(p) as z:
                n=[n for n in z.namelist() if n.lower().endswith('.csv')]
                assert len(n)==1,(p,n)
                d=pd.read_csv(z.open(n[0]),sep=';',header=None,names=['datetime','open','high','low','close','volume'])
            local=pd.to_datetime(d.pop('datetime'),format='%Y%m%d %H%M%S')
            key=p.stem.split('_')[-1]
            assert (local.dt.year==int(key[:4])).all(),f'Wrong archive year: {p}'
            if len(key)==6:assert (local.dt.month==int(key[4:])).all(),f'Wrong archive month: {p}'
            d.index=local.dt.tz_localize('Etc/GMT+5').dt.tz_convert('UTC')
            raw_rows=len(d);dup=d.index.duplicated(keep=False);duplicate_rows=int(dup.sum())
            # Ambiguous repeated minute: exclude every row at that timestamp, not choose one.
            d=d.loc[~dup]
            all.append(validate(d,s));manifest.append(dict(symbol=s,file=p.name,sha256=hashfile(p),bytes=p.stat().st_size,raw_rows=raw_rows,duplicate_rows_excluded=duplicate_rows,rows=len(d)))
        combined=pd.concat(all)
        assert not combined.index.duplicated().any(),f'Cross-archive duplicate: {s}'
        out[s]=validate(combined,s)
    return out,manifest
def load_hf(root):
    out={};manifest=[]
    for s in S:
        p=root/f'{s}.parquet'
        d=pd.read_parquet(p).set_index('Time').rename(columns=str.lower)
        d.index=d.index.tz_convert('UTC')
        out[s]=validate(d,s)
        manifest.append(dict(symbol=s,file=p.name,sha256=hashfile(p),bytes=p.stat().st_size))
    return out,manifest
def require_histdata_files(root,period):
    if period=='histdata_month': keys=[f'2026{m:02}' for m in range(3,10)]
    elif period=='histdata_pilot': keys=['202603','202604']
    else:keys=list(map(str,range(2020,2026)))
    missing=[f'{s}:{k}' for s in S for k in keys if not (root/f'DAT_ASCII_{s}_M1_{k}.zip').is_file()]
    if missing:raise RuntimeError('INCOMPLETE: '+','.join(missing))
def audit(out,manifest,destination,start,end):
    destination.mkdir(parents=True,exist_ok=True)
    provenance=pd.DataFrame(manifest)
    provenance.to_csv(destination/'manifest.csv',index=False)
    out={s:d[(d.index>=start)&(d.index<end)].copy() for s,d in out.items()}
    assert all(len(d)>0 for d in out.values())
    ix=out[S[0]].index
    union=ix
    for d in out.values():ix=ix.intersection(d.index);union=union.union(d.index)
    rows=[]
    for s,d in out.items():
        gaps=d.index.to_series().diff().dt.total_seconds().div(60)
        # same weekday UTC date interior holes, including market pauses (not automatically errors)
        same=d.index.to_series().dt.date==d.index.to_series().shift().dt.date
        wd=d.index.weekday<5
        inside=gaps[same&wd].dropna()
        counts=d.groupby(d.index.date).size()
        weekday_all=pd.date_range(start.normalize(),end.normalize()-pd.Timedelta(days=1),freq='B',tz='UTC')
        missing_dates=sorted(set(weekday_all.date)-set(counts.index))
        rows.append(dict(symbol=s,rows=len(d),first=d.index[0],last=d.index[-1],dates=len(counts),
                         weekday_dates_without_any_data=len(missing_dates),missing_weekday_dates=';'.join(map(str,missing_dates)),
                         duplicate_timestamps=int(d.index.duplicated().sum()),source_duplicate_rows_excluded=int(provenance.loc[provenance.symbol==s,'duplicate_rows_excluded'].sum()) if 'duplicate_rows_excluded' in provenance else 0,bad_ohlc=0,
                         gap_events=int((gaps>1).sum()),weekday_same_date_gap_minutes=int((inside-1).clip(lower=0).sum()),
                         missing_vs_union=len(union)-len(d),shared_all4=len(ix),
                         open_equals_prev_close_pct=100*float((d.open.iloc[1:].to_numpy()==d.close.iloc[:-1].to_numpy()).mean()),
                         zero_volume_pct=100*float((d.volume==0).mean()),weekend_bars=int((d.index.weekday>=5).sum())))
    pd.DataFrame(rows).to_csv(destination/'coverage.csv',index=False)
    # Align all four, before computing interval returns; no bridging any missing minute.
    ix=ix.sort_values()
    log=np.log(pd.DataFrame({s:out[s].close.reindex(ix) for s in S}))
    ts=ix.asi8//60_000_000_000
    n=len(ix)
    def contiguous_backward(k):
        a=np.zeros(n,bool);a[k:]=ts[k:]-ts[:-k]==k;return a
    def contiguous_forward(k):
        a=np.zeros(n,bool);a[:-k]=ts[k:]-ts[:-k]==k;return a
    # fixed chronological thirds by date, require forward target remain in same split
    a=start+(end-start)/3;b=start+2*(end-start)/3
    bounds=[start,a,b,end]
    seg=np.searchsorted([a.value,b.value],ix.asi8,side='right')+1
    rows=[]
    for w in [1,3,5,15,30,60]:
        past=log.diff(w)
        for other in S[1:]:
            x=past[other].to_numpy()
            for h in [1,3,5,15,30]:
                y=(log.XAUUSD.shift(-h)-log.XAUUSD).to_numpy()
                same=past.XAUUSD.to_numpy()
                cont=contiguous_backward(w)&contiguous_forward(h)
                for k in (1,2,3):
                    future_seg=np.r_[seg[h:],np.zeros(h,int)]
                    take=cont&(seg==k)&(future_seg==k)&np.isfinite(x)&np.isfinite(y)
                    xx=x[take];yy=y[take];zz=same[take]
                    r=np.corrcoef(xx,yy)[0,1] if len(xx)>1 else np.nan
                    cr=np.corrcoef(xx,zz)[0,1] if len(xx)>1 else np.nan
                    nonzero=(xx!=0)&(yy!=0)
                    rows.append(dict(symbol=other,lookback=w,horizon=h,segment=k,count=len(xx),correlation=r,
                                     same_time_correlation=cr,sign_agreement=np.mean(np.sign(xx[nonzero])==np.sign(yy[nonzero])) if nonzero.any() else np.nan))
    r=pd.DataFrame(rows);r.to_csv(destination/'lead_lag.csv',index=False)
    # Select highest absolute forward correlation on segment 1, never by evaluation segment.
    chosen=r[r.segment==1].assign(abs_corr=lambda d:d.correlation.abs()).sort_values('abs_corr',ascending=False).groupby('symbol').head(1)
    selected=r.merge(chosen[['symbol','lookback','horizon']],on=['symbol','lookback','horizon'])
    selected.to_csv(destination/'train_selected.csv',index=False)
    # Fixed 1/5/15-minute simultaneous close return correlation, separately from predictive correlation.
    corr=[]
    for w in [1,5,15,60]:
        p=log.diff(w);p=p[contiguous_backward(w)]
        for s in S[1:]:corr.append(dict(symbol=s,lookback=w,rows=len(p),correlation=p.XAUUSD.corr(p[s])))
    pd.DataFrame(corr).to_csv(destination/'same_time.csv',index=False)
    print('window',start,end,'union',len(union),'common',len(ix),flush=True)
    print(pd.DataFrame(rows).shape,flush=True)
    print(selected.to_string(index=False),flush=True)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--provider',choices=['getdata','hf','histdata_month','histdata_year','histdata_pilot'],required=True);p.add_argument('--root',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path);a=p.parse_args()
    if a.provider=='getdata': d,m=load_getdata(a.root or BASE/'raw_getdata');start,end=TARGET_START,TARGET_END
    elif a.provider=='hf':
        d,m=load_hf(a.root or BASE/'raw_hf')
        start=max(x.index.min() for x in d.values());end=min(x.index.max() for x in d.values())+pd.Timedelta(minutes=1)
    else:
        root=a.root or BASE/'raw_histdata'
        require_histdata_files(root,a.provider)
        keys={'histdata_pilot':['202603','202604'],'histdata_month':[f'2026{m:02}' for m in range(3,10)],'histdata_year':list(map(str,range(2020,2026)))}[a.provider]
        d,m=load_histdata(root,a.provider!='histdata_year',keys=keys)
        if a.provider=='histdata_month': start,end=TARGET_START,TARGET_END
        elif a.provider=='histdata_pilot': start,end=TARGET_START,pd.Timestamp('2026-05-01',tz='UTC')
        else:start,end=pd.Timestamp('2020-01-01',tz='UTC'),pd.Timestamp('2026-01-01',tz='UTC')
    audit(d,m,a.out or BASE/'results'/a.provider,start,end)
if __name__=='__main__':main()
