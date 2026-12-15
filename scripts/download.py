import datetime as dt
import pathlib, struct, lzma, urllib.request, urllib.error, time, csv
import concurrent.futures
import os
ROOT=pathlib.Path("data")
SYMBOLS={"XAUUSD":1000,"XAGUSD":1000,"EURUSD":100000,"USDJPY":1000,"USDCHF":100000,"GBPUSD":100000,"AUDUSD":100000,"USDCAD":100000,"NZDUSD":100000,"USDSEK":100000}
def download(symbol,day):
    path=ROOT/symbol/(day.isoformat()+".csv")
    if path.exists(): return
    url=f"https://datafeed.dukascopy.com/datafeed/{symbol}/{day.year}/{day.month-1:02}/{day.day:02}/BID_candles_min_1.bi5"
    for attempt in range(5):
        time.sleep(3)
        try:
            with urllib.request.urlopen(url,timeout=30) as r: raw=r.read()
            if not raw: return
            data=lzma.decompress(raw)
            if len(data)%24: raise ValueError("Invalid record length")
            rows=[]
            for sec,o,c,l,h,v in struct.iter_unpack(">5If",data):
                if not (0<=sec<86400 and l<=min(o,c)<=max(o,c)<=h): raise ValueError("Invalid candle")
                stamp=dt.datetime.combine(day,dt.time(),dt.timezone.utc)+dt.timedelta(seconds=sec)
                rows.append([stamp.isoformat(),o/SYMBOLS[symbol],h/SYMBOLS[symbol],l/SYMBOLS[symbol],c/SYMBOLS[symbol],v])
            if not rows: return
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp")
            with tmp.open("w") as f:
                w=csv.writer(f); w.writerow(["datetime","open","high","low","close","volume"]); w.writerows(rows)
            tmp.replace(path)
            return
        except urllib.error.HTTPError as e:
            if e.code==404: print("missing",symbol,day); return
            if e.code==429:
                delay=e.headers.get('Retry-After','')
                time.sleep(max(60, int(delay) if delay.isdigit() else 60*2**attempt))
                if attempt==4: raise
                continue
            if attempt==4: raise
        except Exception:
            if attempt==4: raise
        time.sleep(2**attempt)
start=dt.date.fromisoformat(os.getenv("START","2026-03-26"))
end=dt.date.fromisoformat(os.getenv("END","2026-09-25"))
jobs=[(s,start+dt.timedelta(days=i)) for i in range((end-start).days+1) for s in SYMBOLS if (start+dt.timedelta(days=i)).weekday()<5]
# Prioritize missing recent cross-market data; extend dates with START and END.
jobs.sort(key=lambda x: (x[1], x[0] in {"XAUUSD","XAGUSD","EURUSD","USDJPY"}))
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
    list(pool.map(lambda x:download(*x),jobs))
