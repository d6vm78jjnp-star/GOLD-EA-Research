"""Download actual Dukascopy M1 candles, separately by side. No synthetic fills."""
import datetime as dt
import pathlib, struct, lzma, urllib.request, urllib.error, time, csv, os
from itertools import combinations
CURRENCIES="EUR GBP AUD NZD USD CAD CHF JPY".split()
SYMBOLS=["".join(p) for p in combinations(CURRENCIES,2)]+["XAUUSD"]
# Market convention: USD precedes CAD/CHF/JPY; CAD precedes CHF/JPY.
ROOT=pathlib.Path("data_bidask")
START=dt.date.fromisoformat(os.getenv("START","2020-12-01"))
END=dt.date.fromisoformat(os.getenv("END","2026-11-30"))
LIMIT=int(os.getenv("MAX_REQUESTS","40"))
INTERVAL=float(os.getenv("REQUEST_INTERVAL","15"))
def download(symbol,day,side):
    path=ROOT/symbol/side/(day.isoformat()+".csv")
    if path.exists(): return
    url=f"https://datafeed.dukascopy.com/datafeed/{symbol}/{day.year}/{day.month-1:02}/{day.day:02}/{side}_candles_min_1.bi5"
    time.sleep(INTERVAL)
    try:
        with urllib.request.urlopen(url,timeout=60) as response: raw=response.read()
    except urllib.error.HTTPError as e:
        if e.code==404:
            print("missing",symbol,day,side,flush=True); return
        raise
    if not raw: return
    data=lzma.decompress(raw)
    scale=1000 if symbol.endswith("JPY") or symbol=="XAUUSD" else 100000
    rows=[]; prev=-1
    for sec,o,c,l,h,v in struct.iter_unpack(">5If",data):
        if not (prev<sec<86400 and sec%60==0 and 0<l<=min(o,c)<=max(o,c)<=h): raise ValueError("invalid candle")
        prev=sec
        stamp=dt.datetime.combine(day,dt.time(),dt.timezone.utc)+dt.timedelta(seconds=sec)
        rows.append([stamp.isoformat(),o/scale,h/scale,l/scale,c/scale,v])
    if not rows: return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w=csv.writer(f); w.writerow(["datetime","open","high","low","close","dukascopy_quote_volume"]); w.writerows(rows)
    tmp.replace(path)
    print("saved",path,len(rows),flush=True)
def main():
    n=0
    priority="USDJPY EURUSD EURJPY GBPUSD GBPJPY AUDUSD AUDJPY NZDUSD NZDJPY USDCHF CHFJPY USDCAD CADJPY".split()
    symbols=os.getenv("SYMBOLS",",".join(dict.fromkeys(priority+SYMBOLS))).split(",")
    for i in range((END-START).days+1):
        day=START+dt.timedelta(days=i)
        if day.weekday()==5: continue
        for symbol in symbols:
            for side in ("BID","ASK"):
                if (ROOT/symbol/side/(day.isoformat()+".csv")).exists(): continue
                if n>=LIMIT: return
                n+=1
                download(symbol,day,side)
if __name__=="__main__": main()
