"""Run from repository root. Explicit date range, bounded requests, no synthetic data."""
import argparse, datetime as dt, pathlib, struct, lzma, urllib.request, urllib.error, time, csv, os
PAIRS="EURUSD GBPUSD AUDUSD NZDUSD USDCHF USDCAD USDJPY EURGBP EURAUD EURNZD EURCHF EURCAD EURJPY GBPAUD GBPNZD GBPCHF GBPCAD GBPJPY AUDNZD AUDCHF AUDCAD AUDJPY NZDCHF NZDCAD NZDJPY CADCHF CADJPY CHFJPY XAUUSD".split()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start",required=True,type=dt.date.fromisoformat)
    p.add_argument("--end",required=True,type=dt.date.fromisoformat)
    p.add_argument("--budget",type=int,default=100)
    a=p.parse_args()
    count=0
    for i in range((a.end-a.start).days+1):
        d=a.start+dt.timedelta(days=i)
        for s in sorted(PAIRS,key=lambda s: (not s.endswith("JPY"),s)):
            for side in ("BID","ASK"):
                path=pathlib.Path("data/bid_ask")/s/side/(str(d)+".csv")
                if path.exists(): continue
                if count>=a.budget: return
                count+=1
                time.sleep(3)
                url=f"https://datafeed.dukascopy.com/datafeed/{s}/{d.year}/{d.month-1:02}/{d.day:02}/{side}_candles_min_1.bi5"
                try:
                    with urllib.request.urlopen(url,timeout=30) as f: raw=f.read()
                except urllib.error.HTTPError as e:
                    if e.code==404: print("missing",s,side,d); continue
                    if e.code==429: print("rate limited; stopping batch"); return
                    print("HTTP error",s,side,d,e.code); return
                except OSError as e: print("connection error",e); return
                if not raw: continue
                data=lzma.decompress(raw)
                scale=1000 if s.endswith("JPY") or s=="XAUUSD" else 100000
                rows=[]
                for sec,o,c,l,h,v in struct.iter_unpack(">5If",data):
                    if not (0<=sec<86400 and sec%60==0 and 0<l<=min(o,c)<=max(o,c)<=h): raise ValueError((s,side,d,sec))
                    stamp=dt.datetime.combine(d,dt.time(),dt.timezone.utc)+dt.timedelta(seconds=sec)
                    rows.append([stamp.isoformat(),o/scale,h/scale,l/scale,c/scale,v])
                if not rows: continue
                if len({r[0] for r in rows})!=len(rows): raise ValueError("duplicate timestamps")
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(".tmp")
                with tmp.open("w",newline="") as f:
                    w=csv.writer(f); w.writerow(["datetime","open","high","low","close","volume"]); w.writerows(rows)
                os.replace(tmp,path)
                print(s,side,d,len(rows),flush=True)
if __name__=="__main__": main()
