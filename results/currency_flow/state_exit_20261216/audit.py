"""Independent sanity checks: frozen data hashes, prefix stability, trade arithmetic, rule fixture."""
import pathlib, sys
import pandas as pd, numpy as np
from backtest import load_data, signals, simulate
p=pathlib.Path(__file__).parent
data=pathlib.Path(sys.argv[1])
raw,q,cov=load_data(data)
expected=pd.read_csv(p/'expected_source_hashes.csv')
assert expected.set_index('symbol').sha256.sort_index().equals(cov.set_index('symbol').sha256.sort_index())
# Use a genuinely truncated dataset, including each lookback series.
full=signals(raw,q.index,15,.8)
for cut in (1000,10000,90000,150000):
    ix=q.index[:cut]
    reduced={s:d.loc[:ix[-1]] for s,d in raw.items()}
    earlier=signals(reduced,ix,15,.8)
    for a,b in zip(full,earlier):
        assert np.array_equal(a[:cut],b,equal_nan=True)
# Synthetic 7 bar unit test: BUY at close of first and second bar, then USD leg fails.
ix=pd.date_range('2026-01-01',periods=7,freq='min',tz='UTC')
fixture=pd.DataFrame({'Open':[150,150.01,150.02,150.03,150.04,150.05,150.06],
                      'Close':[150,150.01,150.02,150.03,150.04,150.05,150.06]},index=ix)
states=np.array([1,1,0,0,-1,-1,0])
valid=np.ones(7,bool)
ub=np.array([1,1,0,0,0,0,0],bool);js=np.array([1,1,1,0,0,0,0],bool)
us=np.array([0,0,0,0,1,1,0],bool);jb=us.copy()
f=(states,valid,ub,us,jb,js,np.array([.004,.003,.001,0,-.004,-.003,0]),np.full(7,6))
a=simulate(fixture,f,'either');b=simulate(fixture,f,'both')
assert a.iloc[0].entry==ix[1] and a.iloc[0].exit==ix[3]
assert b.iloc[0].entry==ix[1] and b.iloc[0].exit==ix[4]
assert len(a)==2 and a.iloc[1].direction==-1
# Audit saved trades, chronological, round-trip cost and summary.
files=[p/'results/base_trades.csv.gz'] if (p/'results/base_trades.csv.gz').exists() else sorted((p/'results').glob('base_trades_*.csv.gz'))
t=pd.concat([pd.read_csv(f,parse_dates=['signal','entry','exit_signal','exit']) for f in files],ignore_index=True)
r=pd.read_csv(p/'results/base_results.csv')
for mode,z in t.groupby('exit_mode'):
    assert (z.entry>=z.signal).all() and (z.exit>=z.entry).all()
    assert (z.entry.iloc[1:].reset_index(drop=True)>=z.exit.iloc[:-1].reset_index(drop=True)).all()
    np.testing.assert_allclose(z.gross_pips,(z.exit_price-z.entry_price)*z.direction*100,atol=1e-9)
    for cost in [0,1,2.4]:
        a=r.query("exit_mode==@mode and period=='all' and cost_pips==@cost").iloc[0]
        v=z.gross_pips-cost
        assert a.trades==len(z)
        np.testing.assert_allclose(a.net_jpy,10*v.sum(),atol=1e-6)
        np.testing.assert_allclose(a.pf,v[v>1e-9].sum()/-v[v<-1e-9].sum(),atol=1e-9)
print(f'PASS: 13 file checksums, 4 prefix checks for all signal fields, exact entry/exit fixture, {len(t):,} trade checks and aggregate arithmetic.')
