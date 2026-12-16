import urllib.request,pathlib,hashlib,json
from concurrent.futures import ThreadPoolExecutor
ROOT=pathlib.Path(__file__).resolve().parent/'raw_getdata'
ROOT.mkdir(exist_ok=True)
def get(s):
 kind='metals' if s in {'XAUUSD','XAGUSD'} else 'forex'
 repo=f'https://raw.githubusercontent.com/getdata-finance/{s.lower()}-1m-ohlcv-{kind}-historical-data/main/{s}_1m.csv'
 p=ROOT/f'{s}.csv'
 try:
  with urllib.request.urlopen(repo,timeout=75) as r: b=r.read()
  assert b.startswith(b'datetime,') and len(b)>100000
  p.write_bytes(b)
  print(json.dumps(dict(symbol=s,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),url=repo)),flush=True)
 except Exception as e:print(json.dumps(dict(symbol=s,error=str(e),url=repo)),flush=True)
with ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(get,['XAUUSD','XAGUSD','EURUSD','USDJPY']))
