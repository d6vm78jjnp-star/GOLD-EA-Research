"""Limited cross-feed actual USDJPY bid/ask execution replay for selected signals.
Prior publicly acquired Dukascopy ticks, 2026-04-07, no new raw data or real orders.
Only matched entry/exit <=5s; continuity reported separately, not required for endpoint PnL. Distinct OHLC source signals."""
import argparse,struct,lzma,hashlib
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--ticks',required=True);p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out)
files=sorted(Path(a.ticks).glob('USDJPY_20260407_*.bi5'));day=pd.Timestamp('2026-04-07',tz='UTC');rows=[];audit=[]
for f in files:
 h=int(f.stem[-2:]);v=np.array(list(struct.iter_unpack('>IIIff',lzma.decompress(f.read_bytes()))))
 t=(day+pd.Timedelta(hours=h)).value//10**6+v[:,0].astype('int64');bid=v[:,2]/1000;ask=v[:,1]/1000
 assert (bid>50).all() and (ask>=bid).all() and (t>=day.value//10**6+h*3600000).all()
 rows.append(pd.DataFrame(dict(ms=t,bid=bid,ask=ask)))
 audit.append(dict(file=f.name,n=len(v),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),first=pd.to_datetime(t.min(),utc=True,unit='ms'),last=pd.to_datetime(t.max(),utc=True,unit='ms')))
pd.DataFrame(audit).to_csv(o/'tick_coverage.csv',index=False)
q=pd.concat(rows,ignore_index=True).sort_values('ms',kind='stable');ts=q.ms.to_numpy();bid=q.bid.to_numpy();ask=q.ask.to_numpy()
g=pd.read_csv(o/'trades.csv.gz');g=g[(g.source==1)&(g.latency_min==0)].copy()
g.entry=pd.to_datetime(g.entry,utc=True);g.exit=pd.to_datetime(g.exit,utc=True)
g=g[(g.entry>=pd.to_datetime(ts[0],unit='ms',utc=True).floor('min'))&(g.exit<=pd.to_datetime(ts[-1],unit='ms',utc=True))]
result=[]
for _,r in g.iterrows():
 e=r.entry.value//10**6;x=r.exit.value//10**6;i=np.searchsorted(ts,e);j=np.searchsorted(ts,x)
 if j>=len(ts) or i>=j or ts[i]-e>5000 or ts[j]-x>5000:continue
 max_gap_ms=int(np.diff(ts[i:j+1]).max(initial=0))
 en=ask[i] if r.side==1 else bid[i];ex=bid[j] if r.side==1 else ask[j]
 gross=(ex-en)*r.side*100
 result.append(dict(model=r.model,entry=r.entry,exit=r.exit,side=r.side,entry_ms=ts[i],exit_ms=ts[j],max_intertick_gap_ms=max_gap_ms,entry_bid=bid[i],entry_ask=ask[i],exit_bid=bid[j],exit_ask=ask[j],actual_spread_pnl_pips=gross,net_1pip_commission_jpy=(gross-1)*10,bar_proxy_gross=r.gross_pips))
t=pd.DataFrame(result,columns=['model','entry','exit','side','entry_ms','exit_ms','max_intertick_gap_ms','entry_bid','entry_ask','exit_bid','exit_ask','actual_spread_pnl_pips','net_1pip_commission_jpy','bar_proxy_gross']);t.to_csv(o/'tick_matched.csv',index=False)
summary=[]
for model,m in t.groupby('model'):
 for fee in [0,1]:
  v=m.actual_spread_pnl_pips-fee;win=v[v>0].sum();loss=-v[v<0].sum()
  summary.append(dict(model=model,commission_pips=fee,n=len(m),continuous_n=int((m.max_intertick_gap_ms<=10000).sum()),pf=win/loss if loss else np.nan,net_jpy=v.sum()*10,win_pct=100*(v>0).mean()))
pd.DataFrame(summary,columns=['model','commission_pips','n','continuous_n','pf','net_jpy','win_pct']).to_csv(o/'tick_summary.csv',index=False)
print('tick records',len(q),'eligible bar trades',len(g),'matched',len(t),'spread median pips',float(np.median((ask-bid)*100)))
print(pd.DataFrame(summary).to_string(index=False))
