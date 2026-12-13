import numpy as np
import pandas as pd

def build_features(p):
    ts=p.time.to_numpy()
    close=p.close
    prior=close.shift().fillna(p.open)
    tr=pd.concat([p.high-p.low,(p.high-prior).abs(),(p.low-prior).abs()],axis=1).max(axis=1)
    atr=tr.rolling(14).mean().clip(lower=.01)
    features={}
    for lag in [1,3,5,15,30,60,120,240]:
        features[f'return_{lag}']=(close-close.shift(lag))/atr
    for length in [5,15,60]:
        features[f'range_{length}']=tr.rolling(length).mean()/atr
    for length in [20,60,240]:
        ema=close.ewm(span=length,adjust=False).mean()
        features[f'ema_gap_{length}']=(close-ema)/atr
        features[f'ema_change_{length}']=(ema-ema.shift(5))/atr
        path=close.diff().abs().rolling(length).sum()
        features[f'efficiency_{length}']=(close-close.shift(length))/path.clip(lower=.001)
        features[f'high_gap_{length}']=(p.high.rolling(length).max()-close)/atr
        features[f'low_gap_{length}']=(close-p.low.rolling(length).min())/atr
    features['body']=(close-p.open)/atr
    features['close_location']=(close-p.low)/(p.high-p.low).clip(lower=.001)
    features['spread']=(p.ask-p.open)/atr
    date=pd.to_datetime(ts,unit='s',utc=True)
    minute=date.hour.to_numpy()*60+date.minute.to_numpy()
    features['clock_sin']=np.sin(minute*2*np.pi/1440)
    features['clock_cos']=np.cos(minute*2*np.pi/1440)
    features['weekday_sin']=np.sin(date.dayofweek.to_numpy()*2*np.pi/7)
    features['weekday_cos']=np.cos(date.dayofweek.to_numpy()*2*np.pi/7)
    features['gap_minutes']=p.time.diff()/60
    return pd.DataFrame(features),atr
