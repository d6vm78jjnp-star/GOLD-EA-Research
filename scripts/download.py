import datetime as dt
import pathlib, struct, lzma, urllib.request, urllib.error, time, csv
import concurrent.futures
import os
import sys
ROOT=pathlib.Path("data")
SYMBOLS={"XAUUSD":1000,"XAGUSD":1000,"EURUSD":100000,"USDJPY":1000,"USDCHF":100000,"GBPUSD":100000,"AUDUSD":100000,"USDCAD":100000,"NZDUSD":100000,"USDSEK":100000}
def download(symbol,day):
    path=ROOT/symbol/(day.isoformat()+".csv")
    if path.exists(): return
    url=f"https://datafeed.dukascopy.com/datafeed/{symbol}/{day.year}/{day.month-1:02}/{day.day:02}/BID_candles_min_1.bi5"
    for attempt in range(5):
        time.sleep(max(15, int(os.getenv('REQUEST_INTERVAL','30'))))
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
                if attempt==4: raise
                delay=e.headers.get('Retry-After','')
                time.sleep(max(120*2**attempt, int(delay) if delay.isdigit() else 0))
                continue
            if attempt==4: raise
        except Exception:
            if attempt==4: raise
        time.sleep(2**attempt)
start=dt.date.fromisoformat(os.getenv("START","2026-03-26"))
end=dt.date.fromisoformat(os.getenv("END","2026-09-25"))
primary=["XAUUSD","XAGUSD","EURUSD","USDJPY"]
symbols=os.getenv("SYMBOLS",",".join(primary)).split(",")
limit=int(os.getenv("MAX_REQUESTS","40"))
jobs=[(s,start+dt.timedelta(days=i)) for i in range((end-start).days+1) for s in symbols if (start+dt.timedelta(days=i)).weekday()<5]
attempted=0
for s,day in jobs:
    if (ROOT/s/(day.isoformat()+".csv")).exists(): continue
    if attempted>=limit: break
    attempted+=1
    try:
        download(s,day)
    except urllib.error.HTTPError as e:
        print(f"Download failed: {s} {day} HTTP {e.code}",flush=True)
        if e.code==429: sys.exit(75)
        raise
print(f"Batch attempted: {attempted}",flush=True)
