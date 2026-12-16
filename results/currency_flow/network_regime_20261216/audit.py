import argparse
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out)
t=pd.read_csv(o/'selected_trades.csv.gz')
for col in ['signal_bar_open','entry','exit']:t[col]=pd.to_datetime(t[col],utc=True)
assert (t.entry>t.signal_bar_open).all() and (t.exit>t.entry).all()
assert ((t.entry-t.signal_bar_open).dt.total_seconds()/60==1+t.latency_min).all()
assert np.allclose((t.exit_quote-t.entry_quote)*t.side*100,t.gross_pips)
assert np.allclose((t.gross_pips-2.4)*10,t.net_2_4pip_jpy)
for _,g in t.groupby(['model','latency_min']):
 g=g.sort_values('entry')
 assert (g.entry.iloc[1:].array>=g.exit.iloc[:-1].array).all()
assert (t.elapsed_minutes>=t.hold).all()
t['late_exit']=t.elapsed_minutes>t.hold
t['worst_mark_jpy']=(t.min_observed_adverse_pips-2.4)*10
t.groupby(['model','phase','latency_min'],as_index=False).agg(n=('side','size'),late_exit_count=('late_exit','sum'),max_elapsed_min=('elapsed_minutes','max'),worst_observed_mark_jpy=('worst_mark_jpy','min')).to_csv(o/'execution_audit.csv',index=False)
b=pd.read_csv(o/'cper_trades.csv.gz')
assert (pd.to_datetime(b.exit,utc=True)>pd.to_datetime(b.entry,utc=True)).all()
assert np.allclose((b.exit_quote-b.entry_quote)*b.side*100,b.gross_pips)
assert np.allclose((b.gross_pips-2.4)*10,b.net_2_4pip_jpy)
print('PASS: selected',len(t),'baseline',len(b),'trades; chronology, prices, costs, nonoverlap; observed risk only')
