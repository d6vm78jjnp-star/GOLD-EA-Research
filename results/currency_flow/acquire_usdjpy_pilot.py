"""Acquire the 12 cross pairs common to USD and JPY plus executable USDJPY bid/ask.
Small, resumable, bounded request batch. Run from repository root.
Existing legacy Bid files in data/<symbol> are reused if populated.
"""
import argparse, csv, datetime as dt, lzma, os, pathlib, struct, sys, time, urllib.request, urllib.error

P=argparse.ArgumentParser()
P.add_argument('--start',type=dt.date.fromisoformat,required=True)
P.add_argument('--end',type=dt.date.fromisoformat,required=True)
P.add_argument('--budget',type=int,default=28)
a=P.parse_args()
if a.end<a.start or not 1<=a.budget<=60:
    P.error('invalid date range or request budget (1..60)')
pairs=['EURUSD','EURJPY','GBPUSD','GBPJPY','AUDUSD','AUDJPY','NZDUSD','NZDJPY','USDCHF','CHFJPY','USDCAD','CADJPY','USDJPY']
count=0
for days in range((a.end-a.start).days+1):
    d=a.start+dt.timedelta(days=days)
    # Leave weekend bars out of this initial pilot; Sunday open is not covered.
    if d.weekday()>=5: continue
    for symbol, side in [('USDJPY','ASK')]+[(x,'BID') for x in pairs]:
        target=pathlib.Path('data/bid_ask')/symbol/side/(str(d)+'.csv')
        legacy=pathlib.Path('data')/symbol/(str(d)+'.csv')
        if target.is_file() or (side=='BID' and legacy.is_file()): continue
        if count>=a.budget:
            print('Batch budget exhausted:',count,flush=True);sys.exit(0)
        count+=1;time.sleep(3)
        url=f'https://datafeed.dukascopy.com/datafeed/{symbol}/{d.year}/{d.month-1:02}/{d.day:02}/{side}_candles_min_1.bi5'
        try:
            with urllib.request.urlopen(url,timeout=30) as f: raw=f.read()
        except urllib.error.HTTPError as e:
            print('HTTP',e.code,symbol,side,d,flush=True)
            if e.code==404:continue
            sys.exit(2) # stop on rate limits or other failures
        except OSError as e:
            print('Connection failed:',e,flush=True);sys.exit(2)
        if not raw:continue
        decoded=lzma.decompress(raw)
        scale=1000 if symbol.endswith('JPY') else 100000
        rows=[];seen=set()
        for sec,o,c,l,h,v in struct.iter_unpack('>5If',decoded):
            if not (0<=sec<86400 and sec%60==0 and 0<l<=min(o,c)<=max(o,c)<=h and v>=0 and sec not in seen):
                raise ValueError((symbol,side,d,sec))
            seen.add(sec)
            # No fabricated candles; filter inactive bars at analysis time.
            stamp=dt.datetime.combine(d,dt.time(),dt.timezone.utc)+dt.timedelta(seconds=sec)
            rows.append([stamp.isoformat(),o/scale,h/scale,l/scale,c/scale,v])
        if not rows or not any(r[-1]>0 for r in rows):continue
        rows.sort()
        target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix('.tmp')
        with temp.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['datetime','open','high','low','close','volume']);w.writerows(rows)
        os.replace(temp,target)
        print('saved',symbol,side,d,len(rows),flush=True)
print('Batch finished:',count,flush=True)
