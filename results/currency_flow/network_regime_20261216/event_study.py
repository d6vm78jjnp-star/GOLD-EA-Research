"""Measure future M1 path of selected *executed-proxy* signal cohort, descriptive only.
No event horizon results are used in selection. Gap-free event study for comparability.
"""
import argparse
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args()
o=Path(a.out);q=pd.read_parquet(Path(a.data)/'USDJPY.parquet').set_index('Time')
ix=pd.date_range(q.index.min(),q.index.max(),freq='min',tz='UTC');b=q.reindex(ix)
op=b.Open.to_numpy();hi=b.High.to_numpy();lo=b.Low.to_numpy();n=len(ix)
t=pd.read_csv(o/'selected_trades.csv.gz');t=t[t.latency_min==0].copy()
rows=[]
for (model,phase),g in t.groupby(['model','phase']):
 e=ix.get_indexer(pd.to_datetime(g.entry,utc=True));s=g.side.to_numpy()
 for h in [1,3,5,10,15,30]:
  m=e+h<n;es=e[m];ss=s[m];valid=np.isfinite(np.column_stack([op[es+i] for i in range(h+1)])).all(axis=1)
  # don't measure across phase boundary
  phase_end={'train':'2026-02-01','validation':'2026-04-01','test':'2026-05-29'}[phase]
  valid&=ix[es+h]<pd.Timestamp(phase_end,tz='UTC')
  es=es[valid];ss=ss[valid]
  p0=op[es];p1=op[es+h]
  highs=np.maximum(np.max(np.column_stack([hi[es+i] for i in range(h)]),axis=1),p1)
  lows=np.minimum(np.min(np.column_stack([lo[es+i] for i in range(h)]),axis=1),p1)
  mfe=np.maximum(0,np.where(ss>0,highs-p0,p0-lows)*100)
  mae=np.maximum(0,np.where(ss>0,p0-lows,highs-p0)*100)
  gross=(p1-p0)*ss*100
  rows.append(dict(model=model,phase=phase,horizon_min=h,n=len(es),cohort=len(g),gross_win_pct=100*np.mean(gross>0),net_win_pct_2_4=100*np.mean(gross>2.4),mean_gross_pips=np.mean(gross),mean_net_pips_2_4=np.mean(gross-2.4),mean_mfe_pips=np.mean(mfe),mean_mae_pips=np.mean(mae),median_mfe_pips=np.median(mfe),median_mae_pips=np.median(mae)))
pd.DataFrame(rows).to_csv(o/'event_paths.csv',index=False)
