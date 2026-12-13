from pathlib import Path
import json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent/'pf_candidate'
results=pd.read_csv(root/'evaluation.csv')
checked=0;orders=0
for _,row in results.iterrows():
    name=f"trades_m{row.multiplier:.6f}_c{int(row.cost)}_l{int(row.leverage)}_s{row.carry_per_oz_day:.6f}.csv"
    trades=pd.read_csv(root/name)
    assert len(trades)==row.orders
    pnl=(trades.exit_price-trades.entry_price)*trades.side*trades.lots*100*150-trades.carry_jpy
    assert np.max(np.abs(pnl-trades.pnl_jpy))<.0011
    assert abs(trades.pnl_jpy.sum()-row.net_jpy)<.001
    profit=trades.loc[trades.pnl_jpy>0,'pnl_jpy'].sum()
    loss=-trades.loc[trades.pnl_jpy<0,'pnl_jpy'].sum()
    assert abs(profit/loss-row.order_pf)<1e-8
    baskets=trades.groupby('exit').pnl_jpy.sum()
    assert len(baskets)==row.cycles
    win=baskets[baskets>0].sum()
    loss=-baskets[baskets<0].sum()
    assert abs(win/loss-row.basket_pf)<1e-8
    assert trades['entry'].le(trades.exit).all()
    assert trades.lots.ge(.01).all()
    assert trades.groupby('exit').side.nunique().max()==1
    assert row.forced_end==(trades[trades.reason==3].exit.nunique())
    if row.carry_per_oz_day==0:
        assert trades.carry_jpy.sum()==0
    else:
        expected=(trades.exit-trades['entry'])/86400*row.carry_per_oz_day*trades.lots*100*150
        assert np.allclose(expected,trades.carry_jpy,rtol=0,atol=.0001)
    checked+=1;orders+=len(trades)
result={'scenarios':checked,'order_records':orders,'pnl_and_two_pf_measures_match':True,
        'carry_accrual_matches_elapsed_time':True,'scope':'Independent aggregation of every saved scenario. Not an independent event-engine replay.'}
(root/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
