import pathlib
import pandas as pd
ROOT=pathlib.Path("data")
def load(s):
    files=sorted((ROOT/s).glob("*.csv"))
    if not files: raise RuntimeError("Missing data: "+s)
    d=pd.concat([pd.read_csv(f) for f in files])
    d["datetime"]=pd.to_datetime(d.datetime,utc=True)
    return d.drop_duplicates("datetime").set_index("datetime").sort_index().close
gold=load("XAUUSD")
rows=[]
for s in ["XAGUSD","EURUSD","USDJPY"]:
    other=load(s)
    for n in [1,3,5,15,30,60]:
        # Exact time offsets avoid treating weekend gaps as adjacent minutes.
        x=other/other.shift(n,freq="min")-1
        for h in [1,3,5,15,30]:
            y=gold.shift(-h,freq="min")/gold-1
            d=pd.concat([x.rename("x"),y.rename("y")],axis=1).dropna()
            for k,part in enumerate([d.iloc[:len(d)//3],d.iloc[len(d)//3:2*len(d)//3],d.iloc[2*len(d)//3:]]):
                rows.append(dict(symbol=s,lookback=n,horizon=h,segment=k+1,count=len(part),correlation=part.x.corr(part.y)))
pathlib.Path("results").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("results/lead_lag.csv",index=False)
