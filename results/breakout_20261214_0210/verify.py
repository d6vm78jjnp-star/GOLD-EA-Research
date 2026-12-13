from pathlib import Path
import json,sys
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
p=pd.read_csv(Path(sys.argv[1]) if len(sys.argv)>1 else root/'prices.csv',header=None,
              names=['time','open','high','low','close','ask','askHigh','askLow','askClose'],
              float_precision='round_trip')
p['position']=np.arange(len(p))
cache={}
def candles(tf):
    if tf in cache:
        return cache[tf]
    frame=p.groupby(p.time//(tf*60)*(tf*60),sort=True).agg(
        first=('position','first'),last=('position','last'),open=('open','first'),
        high=('high','max'),low=('low','min'),close=('close','last'))
    previous=frame.close.shift().fillna(frame.open)
    tr=np.max(np.stack([frame.high-frame.low,(frame.high-previous).abs(),
                        (frame.low-previous).abs()]),axis=0)
    sums=np.concatenate([[0],np.cumsum(tr)])
    atr=np.zeros(len(frame))
    atr[13:]=(sums[14:]-sums[:-14])/14
    close=frame.close.to_numpy()
    ema=np.zeros(len(frame));ema[0]=close[0]
    for i in range(1,len(frame)):
        ema[i]=ema[i-1]+(close[i]-ema[i-1])*2/21
    frame['atr']=atr;frame['ema']=ema
    cache[tf]=(frame.to_dict('list'),frame.index.to_numpy(),sums)
    return cache[tf]
hour,ht,_=candles(60)
times=p.time.to_numpy()
checks=[]
for _,row in pd.read_csv(root/'selected.csv').iterrows():
    bars,t,rs=candles(int(row.tf))
    width=int(row.tf)*60
    lookback=int(row.lookback)
    expected=pd.read_csv(root/f'signals_{row.label}.csv')
    actual=[]
    pending=0;level=0;pending_at=0;h=0
    for i in range(60,len(t)-1):
        asof=t[i]+width
        while h+1<len(ht) and ht[h+1]+3600<=asof:
            h+=1
        first=int(bars['first'][i+1])
        atr=bars['atr'][i]
        if (t[i+1]!=asof or times[first]!=asof or
            bars['last'][i]-bars['first'][i]+1<max(1,int(row.tf)*8//10) or
            atr<=0 or t[i-lookback]!=t[i]-lookback*width):
            pending=0
            continue
        up=down=True
        if row['filter']:
            if h<30 or ht[h]+3600>asof or asof-ht[h]>=7200:
                pending=0
                continue
            up=hour['close'][h]>hour['ema'][h] and hour['ema'][h]>hour['ema'][h-3]
            down=hour['close'][h]<hour['ema'][h] and hour['ema'][h]<hour['ema'][h-3]
        if pending and i-pending_at>6:
            pending=0
        close=bars['close'][i];opening=bars['open'][i]
        low=bars['low'][i];high=bars['high'][i]
        if row.family==1 and pending:
            failed=close<level-atr if pending==1 else close>level+atr
            retest=(up and low<=level+.15*atr and close>level+.1*atr and close>opening
                    if pending==1 else
                    down and high>=level-.15*atr and close<level-.1*atr and close<opening)
            if failed:
                pending=0
            elif retest:
                actual.append((first,pending,atr))
                pending=0
            continue
        recent=(rs[i]-rs[i-5])/5
        typical=(rs[i]-rs[i-50])/50
        if typical<=0 or recent/typical>row.compression:
            continue
        highest=max(bars['high'][i-lookback:i])
        lowest=min(bars['low'][i-lookback:i])
        side=0
        if row.family==2:
            if up and low<lowest-.1*atr and close>lowest+.1*atr and close>opening:
                side=1
            if down and high>highest+.1*atr and close<highest-.1*atr and close<opening:
                side=-1
        else:
            if abs(close-opening)<.5*atr:
                continue
            if up and close>highest+.1*atr:
                side=1
            if down and close<lowest-.1*atr:
                side=-1
        if not side:
            continue
        if row.family==1:
            pending=side
            pending_at=i
            level=highest if side==1 else lowest
        else:
            actual.append((first,side,atr))
    actual=np.asarray(actual)
    assert len(actual)==len(expected),(row.label,len(actual),len(expected))
    assert np.array_equal(actual[:,:2],expected[['minute','side']].to_numpy()),row.label
    assert np.allclose(actual[:,2],expected.atr,atol=1e-7,rtol=0)
    checks.append({'label':row.label,'signals':len(actual),'match':True})
trades=pd.read_csv(root/'trades.csv')
metrics=pd.read_csv(root/'evaluation.csv')
for (label,cost),g in trades.groupby(['label','cost']):
    row=metrics[(metrics.label==label)&(metrics.cost==cost)&(metrics.period=='all')].iloc[0]
    raw=(g.exit_price-g.entry_price)*g.side*150
    assert np.allclose(raw,g.pnl_jpy,rtol=0,atol=.0011)
    assert abs(g.pnl_jpy.sum()-row.net_jpy)<.001
    pf=g.loc[g.pnl_jpy>0,'pnl_jpy'].sum()/-g.loc[g.pnl_jpy<0,'pnl_jpy'].sum()
    assert abs(pf-row.pf)<1e-8
    assert len(g)==row.trades
    assert (g['entry'].to_numpy()[1:]>g.exit.to_numpy()[:-1]).all()
result={'signal_implementations':checks,'single_position_records':len(trades),
        'pnl_and_pf_match':True,'scope':'Independent signals and record aggregation; not an independent execution-engine replay.'}
(root/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
