from pathlib import Path
import json,sys

import numpy as np
import pandas as pd
from features import build_features

root=Path(__file__).resolve().parent
prices=pd.read_csv(Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'ea_completion_work/prices.csv',header=None,
    names=['time','open','high','low','close','ask','askHigh','askLow','askClose'])
full,atr=build_features(prices)
cuts=[25000,350000,1100000,1850000]
for count in cuts:
    prefix,_=build_features(prices.iloc[:count])
    assert np.allclose(prefix.iloc[-30:].to_numpy(),full.iloc[count-30:count].to_numpy(),
                       rtol=0,atol=1e-9,equal_nan=True),count
results=pd.read_csv(root/'results.csv')
folds=results[results.fold.notna()]
assert len(folds)==32
for _,fold in folds.iterrows():
    train_end=pd.Timestamp(fold.calibration_start).timestamp()
    test_start=pd.Timestamp(fold.test_start).timestamp()
    assert fold.training_last_label<train_end
    assert fold.calibration_last_label<test_start
predictions=pd.read_csv(root/'predictions.csv')
for policy in results.policy.unique():
    pred=predictions[predictions.policy==policy]
    indices=pred.entry_index.to_numpy(dtype=int)
    assert (prices.time.to_numpy()[indices]==pred.decision_time.to_numpy()).all()
    fired=pred[pred.threshold.notna()&(pred.prediction_atr.abs()>=pred.threshold)]
    signal=pd.read_csv(root/f'signals_{policy}.csv')
    assert len(signal)==len(fired)
    assert np.array_equal(signal.minute,fired.entry_index)
    assert np.array_equal(signal.side,np.where(fired.prediction_atr>0,1,-1))
    assert np.allclose(signal.atr,atr.to_numpy()[signal.minute.to_numpy(dtype=int)-1],rtol=0,atol=1e-8)
trades=pd.read_csv(root/'trades.csv')
for (policy,cost),g in trades.groupby(['policy','cost']):
    row=results[(results.policy==policy)&(results.cost==cost)&(results.period=='all')].iloc[0]
    pnl=(g.exit_price-g.entry_price)*g.side*150
    assert np.allclose(pnl,g.pnl_jpy,rtol=0,atol=.0011)
    assert abs(g.pnl_jpy.sum()-row.net_jpy)<.001
    win=g.loc[g.pnl_jpy>0,'pnl_jpy'].sum()
    loss=-g.loc[g.pnl_jpy<0,'pnl_jpy'].sum()
    assert abs(win/loss-row.pf)<1e-8
    assert len(g)==row.trades
    assert (g['entry'].to_numpy()[1:]>g.exit.to_numpy()[:-1]).all()
out={'folds':len(folds),'feature_prefix_checks':cuts,'label_horizons_purged':True,
     'prediction_to_signal_matches':True,'trade_records_reaggregated':len(trades),
     'limitations':'Does not independently retrain the models or replay the entire execution engine.'}
(root/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
