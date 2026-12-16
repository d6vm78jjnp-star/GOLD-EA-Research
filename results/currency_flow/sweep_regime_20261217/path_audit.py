"""Descriptive 1/3/5/10/15/30m post-entry MFE/MAE; no selection.
Audit chronology and PnL. Exclude nonconsecutive bars and split-crossing paths."""
import argparse,zipfile
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--hist',required=True);p.add_argument('--parquet',required=True);p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out)
t=pd.read_csv(o/'trades.csv.gz')
for c in ['signal_bar_open','entry','exit']:t[c]=pd.to_datetime(t[c],utc=True)
assert (t.entry>t.signal_bar_open).all() and (t.exit>t.entry).all()
assert ((t.entry-t.signal_bar_open).dt.total_seconds()/60==1+t.latency_min).all()
assert np.allclose((t.exit_quote-t.entry_quote)*t.side*100,t.gross_pips)
assert np.allclose((t.gross_pips-2.4)*10,t.net_jpy)
for _,g in t.groupby(['source','model','latency_min']):
 g=g.sort_values('entry');assert (g.entry.iloc[1:].array>=g.exit.iloc[:-1].array).all()
rows=[]
for src in [0,1]:
 if src==0:
  with zipfile.ZipFile(Path(a.hist)/'DAT_ASCII_USDJPY_M1_2025.zip') as z:
   c=[n for n in z.namelist() if n.upper().endswith('.CSV')]
   q=pd.concat([pd.read_csv(z.open(n),sep=';',header=None,names=['Time','Open','High','Low','Close','Volume']) for n in c],ignore_index=True)
  q.Time=pd.to_datetime(q.Time,format='%Y%m%d %H%M%S',utc=True)+pd.Timedelta(hours=5)
 else:q=pd.read_parquet(Path(a.parquet)/'USDJPY.parquet')
 q=q.set_index('Time').sort_index();q=q[~q.index.duplicated(keep=False)]
 ix=pd.date_range(q.index.min(),q.index.max(),freq='min');b=q.reindex(ix);op,hi,lo=[b[c].to_numpy() for c in ['Open','High','Low']]
 for (model,phase),g in t[(t.source==src)&(t.latency_min==0)].groupby(['model','phase']):
  e=ix.get_indexer(g.entry);assert np.all(e>=0);sd=g.side.to_numpy()
  for h in [1,3,5,10,15,30]:
   ok=e+h<len(ix);ee=e[ok];s=sd[ok]
   good=np.isfinite(np.column_stack([op[ee+i] for i in range(h+1)])).all(axis=1)
   end=['2025-07-01','2025-10-01','2026-01-01','2026-06-01'][phase]
   good&=ix[ee+h]<pd.Timestamp(end,tz='UTC');ee=ee[good];s=s[good]
   p0=op[ee];p1=op[ee+h]
   high=np.maximum(np.max(np.column_stack([hi[ee+i] for i in range(h)]),axis=1),p1)
   low=np.minimum(np.min(np.column_stack([lo[ee+i] for i in range(h)]),axis=1),p1)
   gross=(p1-p0)*s*100
   mfe=np.maximum(0,np.where(s>0,high-p0,p0-low)*100);mae=np.maximum(0,np.where(s>0,p0-low,high-p0)*100)
   rows.append(dict(model=model,phase=phase,source=src,horizon=h,n=len(ee),cohort=len(g),mean_gross_pips=np.mean(gross),net_win_pct=100*(gross>2.4).mean(),mean_mfe_pips=np.mean(mfe),mean_mae_pips=np.mean(mae)))
pd.DataFrame(rows).to_csv(o/'event_paths.csv',index=False)
print('audit PASS',len(t),'records,',len(rows),'path aggregate rows')
