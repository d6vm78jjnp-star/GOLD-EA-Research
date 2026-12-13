from pathlib import Path
import json,sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parent
threadpool_limits(1)
p=pd.read_csv(Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'ea_completion_work/prices.csv',header=None,
              names=['time','open','high','low','close','ask','askHigh','askLow','askClose'])
ts=p.time.to_numpy()
bid=p[['open','high','low','close']].to_numpy()
ask=p[['ask','askHigh','askLow','askClose']].to_numpy()
from features import build_features
feature_frame,atr=build_features(p)
features=list(feature_frame.columns)
x=feature_frame.to_numpy(dtype=np.float64)
entry=np.arange(len(p)-1)+1
# Decisions use the final closed M1 candle of each UTC M5 interval.
eligible=(ts[:-1]%300==240)&(ts[1:]==ts[:-1]+60)&np.isfinite(x[:-1]).all(axis=1)
positions=np.flatnonzero(eligible)
entry=positions+1
x=x[positions]
a=atr.to_numpy()[positions]
decision_time=ts[positions]+60
horizons=[30,120]
thresholds=[.05,.1,.2,.4]
records=[]
trade_logs=[]
prediction_logs=[]
signal_rows={}
calibration=[]
policy_names=[]
started=time.time()

def replay(indices,values,threshold,horizon,cost,begin,end):
    trades=[]
    balance=1000000.
    free_at=begin
    slip=.15 if cost==1 else 0.
    for n,value in zip(indices,values):
        if abs(value)<threshold:
            continue
        i=int(entry[n])
        if i<free_at or i<begin or i>=end-1:
            continue
        side=1 if value>0 else -1
        spread=.30 if cost==2 else ask[i,0]-bid[i,0]
        distance=3*a[n]
        if spread<0 or spread>.25*distance or distance*150>500000:
            continue
        if balance<ask[i,0]*150/1000+15000:
            continue
        price=(bid[i,0]+spread if side==1 else bid[i,0])+side*slip
        stop=price-side*distance
        target=price+side*distance*1.5
        deadline=ts[i]+horizon*60
        worst=0.
        reason=4
        for j in range(i,end):
            opening=bid[j,0] if side==1 else (bid[j,0]+.30 if cost==2 else ask[j,0])
            adverse=bid[j,2] if side==1 else (bid[j,1]+.30 if cost==2 else ask[j,1])
            favorable=bid[j,1] if side==1 else (bid[j,2]+.30 if cost==2 else ask[j,2])
            if side*(opening-stop)<=0:
                exit_price=opening;reason=1;break
            if side*(opening-target)>=0:
                exit_price=target;reason=2;break
            if ts[j]>=deadline:
                exit_price=opening;reason=3;break
            if side*(adverse-stop)<=0:
                exit_price=stop;reason=1;break
            worst=max(worst,-side*(adverse-price)*150+slip*150)
            if side*(favorable-target)>=0:
                exit_price=target;reason=2;break
            if j==end-1:
                exit_price=bid[j,3] if side==1 else (bid[j,3]+.30 if cost==2 else ask[j,3])
                break
        exit_price-=side*slip
        pnl=round(side*(exit_price-price)*150,3)
        worst=max(worst,-pnl)
        balance+=pnl
        trades.append((i,j,side,price,exit_price,pnl,worst,reason))
        free_at=j+1
    return trades

def summary(trades):
    if not trades:
        return dict(trades=0,wins=0,pf=0.,net_jpy=0.,max_negative_jpy=0.,dd_jpy=0.)
    pnl=np.asarray([t[5] for t in trades])
    gain=pnl[pnl>0].sum()
    loss=-pnl[pnl<0].sum()
    balance=1000000.
    peak=balance
    dd=0.
    for trade in trades:
        dd=max(dd,peak-(balance-trade[6]))
        balance+=trade[5]
        peak=max(peak,balance)
        dd=max(dd,peak-balance)
    return dict(trades=len(trades),wins=int((pnl>0).sum()),pf=float(gain/loss) if loss else 0.,
                net_jpy=float(pnl.sum()),max_negative_jpy=max(t[6] for t in trades),dd_jpy=dd)

edges=pd.date_range('2022-10-01','2026-10-01',freq='6MS',tz='UTC')
for model_name in ['ridge','boost']:
    for horizon in horizons:
        name=f'{model_name}_{horizon}'
        policy_names.append(name)
        signal_rows[name]=[]
        target_time=decision_time+horizon*60
        future=np.searchsorted(ts,target_time)
        valid=future<len(ts)
        valid[valid]=ts[future[valid]]==target_time[valid]
        y=np.zeros(len(x))
        y[valid]=((bid[future[valid],0]+ask[future[valid],0])-
                  (bid[entry[valid],0]+ask[entry[valid],0]))/(2*a[valid])
        # The target is clipped only within the already-observed training sample.
        for fold in range(len(edges)-1):
            test_start=edges[fold]
            test_end=edges[fold+1]
            calibration_start=test_start-pd.DateOffset(months=6)
            train_start=calibration_start-pd.DateOffset(months=18)
            train=(decision_time>=train_start.timestamp())&(target_time<calibration_start.timestamp())&valid
            tune=(decision_time>=calibration_start.timestamp())&(target_time<test_start.timestamp())&valid
            test=(decision_time>=test_start.timestamp())&(decision_time<test_end.timestamp())
            if model_name=='ridge':
                model=make_pipeline(StandardScaler(),Ridge(alpha=100.))
            else:
                model=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,max_depth=3,
                          min_samples_leaf=500,l2_regularization=10,learning_rate=.05,
                          early_stopping=False,random_state=7,max_bins=31)
            model.fit(x[train],np.clip(y[train],-10,10))
            tune_indices=np.flatnonzero(tune)
            tune_prediction=model.predict(x[tune])
            begin=int(np.searchsorted(ts,calibration_start.timestamp()))
            end=int(np.searchsorted(ts,test_start.timestamp()))
            best=None
            for threshold in thresholds:
                trades=replay(tune_indices,tune_prediction,threshold,horizon,2,begin,end)
                stat=summary(trades)
                calibration.append(dict(policy=name,fold=fold,threshold=threshold,**stat))
                score=stat['net_jpy'] if stat['trades']>=100 else -np.inf
                if best is None or score>best[0]:
                    best=(score,threshold,stat)
            # A negative or insufficient calibration result means abstain in this fold.
            chosen=best[1] if best[0]>0 else None
            test_indices=np.flatnonzero(test)
            pred=model.predict(x[test])
            for n,value in zip(test_indices,pred):
                prediction_logs.append((name,fold,int(entry[n]),int(decision_time[n]),float(value),chosen))
                if chosen is not None and abs(value)>=chosen:
                    signal_rows[name].append((int(entry[n]),1 if value>0 else -1,float(a[n])))
            records.append(dict(policy=name,fold=fold,train_start=str(train_start),
                training_last_label=int(target_time[train].max()),
                calibration_start=str(calibration_start),calibration_last_label=int(target_time[tune].max()),
                test_start=str(test_start),test_end=str(test_end),train_rows=int(train.sum()),
                calibration_rows=int(tune.sum()),test_rows=int(test.sum()),threshold=chosen,
                calibration_net_jpy=best[2]['net_jpy'],abstained=chosen is None))
            assert target_time[train].max()<calibration_start.timestamp()
            assert target_time[tune].max()<test_start.timestamp()
            print(name,fold,'threshold',chosen,'elapsed',round(time.time()-started),flush=True)
        # One sequential account per policy and cost; fold boundaries do not reset capital.
        for cost in [2,0,1]:
            use=[]
            value=[]
            for row in prediction_logs:
                if row[0]!=name or row[5] is None:
                    continue
                if abs(row[4])>=row[5]:
                    # entry indices are monotonic, so recover the sample position exactly.
                    n=int(np.searchsorted(entry,row[2]))
                    use.append(n);value.append(row[4])
            trades=replay(use,value,0,horizon,cost,0,len(p))
            for t in trades:
                trade_logs.append((name,cost,int(ts[t[0]]),int(ts[t[1]]),*t[2:]))
            stat=summary(trades)
            records.append(dict(policy=name,cost=cost,period='all',**stat))
            for year in range(2022,2027):
                first=pd.Timestamp(year=year,month=1,day=1,tz='UTC').timestamp()
                last=pd.Timestamp(year=year+1,month=1,day=1,tz='UTC').timestamp()
                rows=[t for t in trades if first<=ts[t[0]]<last]
                records.append(dict(policy=name,cost=cost,period=str(year),**summary(rows)))
        pd.DataFrame(signal_rows[name],columns=['minute','side','atr']).to_csv(root/f'signals_{name}.csv',index=False)
pd.DataFrame(records).to_csv(root/'results.csv',index=False)
pd.DataFrame(calibration).to_csv(root/'calibration.csv',index=False)
pd.DataFrame(prediction_logs,columns=['policy','fold','entry_index','decision_time','prediction_atr','threshold']).to_csv(root/'predictions.csv',index=False)
pd.DataFrame(trade_logs,columns=['policy','cost','entry','exit','side','entry_price','exit_price','pnl_jpy','worst_jpy','reason']).to_csv(root/'trades.csv',index=False)
(root/'feature_names.json').write_text(json.dumps(list(features),indent=2)+'\n')
print('Finished',len(policy_names),'policies',len(trade_logs),'order records',flush=True)
