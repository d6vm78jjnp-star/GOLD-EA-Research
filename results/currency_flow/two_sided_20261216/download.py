import urllib.request, pathlib, concurrent.futures, hashlib, time
base='https://huggingface.co/datasets/Yllvar/fx-historical-data/resolve/4e694887c7f63d7e2c15a66aeebc4f45450cb381'
symbols='USDJPY EURUSD EURJPY GBPUSD GBPJPY AUDUSD AUDJPY NZDUSD NZDJPY USDCHF CHFJPY USDCAD CADJPY'.split()
def fetch(s):
 p=pathlib.Path('alt_data')/(s+'.parquet')
 if p.exists():return s,'exists'
 url=f'{base}/{s}/{s}_M1.parquet'
 try:
  with urllib.request.urlopen(url,timeout=60) as r: b=r.read()
  if b[:4]!=b'PAR1' or b[-4:]!=b'PAR1':raise ValueError('not parquet')
  p.write_bytes(b)
  return s,len(b),hashlib.sha256(b).hexdigest()
 except Exception as e:return s, str(e)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as e:
 for r in e.map(fetch,symbols):print(r,flush=True)
