from pathlib import Path
import hashlib,json
import pandas as pd

root=Path(__file__).resolve().parent
base=root.parent
parts={}
for side in ('bid','ask'):
    paths=sorted(list((base/'six_year_work/extra_data').glob(side+'_*.csv'))+
                 list((base/'backtest_work/data').glob(side+'_*.csv')),key=lambda p:p.name)
    if len(paths)!=72:raise ValueError((side,len(paths)))
    frames=[]
    for file in paths:
        frame=pd.read_csv(file)
        if not frame.timestamp.is_unique or not frame.timestamp.is_monotonic_increasing:
            raise ValueError(file)
        frames.append(frame)
    parts[side]=pd.concat(frames,ignore_index=True)
prices=parts['bid'].merge(parts['ask'],on='timestamp',suffixes=('_bid','_ask'),validate='one_to_one')
dates=pd.to_datetime(prices.timestamp,unit='ms',utc=True)
ny=dates.dt.tz_convert('America/New_York')
week,hour=ny.dt.dayofweek,ny.dt.hour
closed=(week==5)|((week==6)&(hour<18))|((week==4)&(hour>=17))|((week<4)&(hour==17))
inverted=prices.open_ask<prices.open_bid
# Keep all in-session flat candles. No run-length labels depend on later bars.
keep=prices.loc[~(closed|inverted)].copy()
keep.timestamp=keep.timestamp//1000
assert keep.timestamp.is_unique and keep.timestamp.is_monotonic_increasing
columns=['timestamp','open_bid','high_bid','low_bid','close_bid','open_ask','high_ask','low_ask','close_ask']
output=root/'prices.csv'
keep[columns].to_csv(output,index=False,header=False,float_format='%.3f')
manifest={
 'first_utc':str(pd.to_datetime(keep.timestamp.iloc[0],unit='s',utc=True)),
 'last_utc':str(pd.to_datetime(keep.timestamp.iloc[-1],unit='s',utc=True)),
 'rows':len(keep),'paired_raw_rows':len(prices),
 'removed_scheduled_closed':int(closed.sum()),'removed_inverted':int((inverted&~closed).sum()),
 'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
 'source':'Existing 72 monthly Dukascopy BID/ASK candles files per side.',
 'cleaning':'NY calendar closures and inverted opening spreads only. In-session flat runs retained.',
 'limitation':'Quote OHLC has no independent per-minute tick-presence flag. Fill simulation is an approximation.',
}
(root/'data_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(manifest,ensure_ascii=False))
