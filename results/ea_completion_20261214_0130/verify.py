from pathlib import Path
import json,sys
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
out=root/(sys.argv[1] if len(sys.argv)>1 else 'revised')
params=pd.read_csv(out/'selected.csv').iloc[0]
p=pd.read_csv(root/'prices.csv',header=None,names=['time','open','high','low','close','ask','askHigh','askLow','askClose'])
tf,period,family,trend_filter=map(int,[params.tf,params.period,params.family,params['filter']])
p['position']=np.arange(len(p))
def candles(span):
    frame=p.groupby(p.time//span*span,sort=True).agg(
        first=('position','first'),last=('position','last'),
        open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'))
    last=frame.close.shift().fillna(frame.open)
    tr=pd.concat([frame.high-frame.low,(frame.high-last).abs(),(frame.low-last).abs()],axis=1).max(axis=1)
    frame['atr']=tr.rolling(14).mean()
    frame['ema']=frame.close.ewm(span=20,adjust=False).mean()
    return frame
c=candles(tf*60);h=candles(3600)
ct=c.index.to_numpy();ht=h.index.to_numpy()
diff=c.close.diff()
gain=diff.clip(lower=0).rolling(period).sum().to_numpy()
loss=(-diff.clip(upper=0)).rolling(period).sum().to_numpy()
rsi=np.divide(100*gain,gain+loss,out=np.full(len(c),50.0),where=(gain+loss)>0)
average=c.close.rolling(20).mean().to_numpy()
# C++ uses E[x*x] - E[x]^2, so repeat that arithmetic for threshold comparisons.
sd=np.sqrt(np.maximum(0,(c.close*c.close).rolling(20).mean().to_numpy()-average*average))
values=c.to_dict('list');hv=h.to_dict('list');times=p.time.to_numpy()
signal=[]
for i in range(220,len(c)-1):
    close=ct[i]+tf*60
    hi=np.searchsorted(ht,close-3600,side='right')-1
    first=int(values['first'][i+1])
    if (ct[i+1]!=close or times[first]!=close or
        values['last'][i]-values['first'][i]+1<max(1,tf*8//10) or
        values['atr'][i]<=0 or hi<30 or ht[hi]+3600>close or close-ht[hi]>=7200):
        continue
    side=0;price=values['close'][i]
    if family==0:
        if rsi[i]<20:side=1
        if rsi[i]>80:side=-1
    if family==1 and sd[i]>0:
        k={2:1.5,5:2.0,14:2.5}[period]
        if price<average[i]-k*sd[i]:side=1
        if price>average[i]+k*sd[i]:side=-1
    if family==2:
        move=(price-values['close'][i-period])/values['atr'][i]
        width=values['high'][i]-values['low'][i]
        if width>0 and move<-1.5 and price>values['low'][i]+.6*width:side=1
        if width>0 and move>1.5 and price<values['high'][i]-.4*width:side=-1
    if trend_filter:
        if side==1 and not (hv['close'][hi]>hv['ema'][hi] and hv['ema'][hi]>hv['ema'][hi-3]):side=0
        if side==-1 and not (hv['close'][hi]<hv['ema'][hi] and hv['ema'][hi]<hv['ema'][hi-3]):side=0
    if side:signal.append((first,side,values['atr'][i]))
expected=pd.read_csv(out/'signals.csv')
actual=np.asarray(signal)
assert len(actual)==len(expected),(len(actual),len(expected))
assert np.array_equal(actual[:,:2],expected[['minute','side']].to_numpy())
assert np.allclose(actual[:,2],expected.atr,rtol=0,atol=1e-7)
trades=pd.read_csv(out/'trades.csv')
evaluation=pd.read_csv(out/'evaluation.csv')
for cost in [0,1,2]:
    logs=trades[trades.cost==cost]
    row=evaluation[(evaluation.cost==cost)&(evaluation.period=='all')].iloc[0]
    pnl=(logs.exit_price-logs.entry_price)*logs.side*150
    assert np.max(np.abs(pnl-logs.pnl_jpy))<.0011
    wins=pnl[pnl>0].sum(); losses=-pnl[pnl<0].sum()
    assert len(logs)==row.trades
    assert abs(wins/losses-row.pf)<1e-7
    assert abs(logs.pnl_jpy.sum()-row.net_jpy)<.0001
    assert abs(pnl.sum()-row.net_jpy)<.00051*len(logs)
    assert (logs.entry<=logs.exit).all()
    assert (logs.entry.to_numpy()[1:]>logs.exit.to_numpy()[:-1]).all()

# Independently replay every fixed-cost order from independently generated signals.
b=p[['open','high','low','close','ask','askHigh','askLow','askClose']].to_numpy()
balance=1000000.;free_at=0;rep=[]
for index,side,atr in signal:
    index=int(index)
    if index<free_at or index>=len(b)-1:continue
    entry_open=b[index,0];distance=atr*params.stop
    if .30>.25*distance or balance<b[index,4]*150/1000+15000 or distance*150>100000:continue
    entry=entry_open+(.30 if side==1 else 0)
    stop=entry-side*distance;target=entry+side*distance*params.reward
    deadline=times[index]+int(params.hold)*tf*60
    for j in range(index,len(b)):
        opening=b[j,0]+(.30 if side==-1 else 0)
        adverse=b[j,2] if side==1 else b[j,1]+.30
        favorable=b[j,1] if side==1 else b[j,2]+.30
        if side*(opening-stop)<=0:exit_price=opening;break
        if side*(opening-target)>=0:exit_price=target;break
        if times[j]>=deadline:exit_price=opening;break
        if side*(adverse-stop)<=0:exit_price=stop;break
        if side*(favorable-target)>=0:exit_price=target;break
        if j==len(b)-1:exit_price=b[j,3]+(.30 if side==-1 else 0);break
    pnl=round(side*(exit_price-entry)*150,3)
    balance+=pnl;free_at=j+1
    rep.append((times[index],times[j],side,pnl))
logs=trades[trades.cost==2]
assert len(rep)==len(logs),(len(rep),len(logs))
rep=np.asarray(rep)
assert np.array_equal(rep[:,:3],logs[['entry','exit','side']].to_numpy())
assert np.max(np.abs(rep[:,3]-logs.pnl_jpy.to_numpy()))<.0011
result={'signal_count':len(signal),'signal_times_and_sides_match':True,
        'independent_fixed_cost_orders_match':len(rep),
        'all_costs_pnl_and_pf_reaggregated':True}
(out/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
