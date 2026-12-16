import urllib.request, pathlib, concurrent.futures, hashlib
rev='4e694887c7f63d7e2c15a66aeebc4f45450cb381'
base=f'https://huggingface.co/datasets/Yllvar/fx-historical-data/resolve/{rev}'
symbols='EURGBP EURAUD EURNZD EURCHF EURCAD GBPAUD GBPNZD GBPCHF GBPCAD AUDNZD AUDCHF AUDCAD NZDCHF NZDCAD CADCHF XAUUSD XAGUSD'.split()
def fetch(s):
 p=pathlib.Path('alt_data')/(s+'.parquet')
 if p.exists():return s,'exists'
 try:
  with urllib.request.urlopen(f'{base}/{s}/{s}_M1.parquet',timeout=60) as r: b=r.read()
  if b[:4]!=b'PAR1' or b[-4:]!=b'PAR1':raise ValueError('not parquet')
  p.write_bytes(b);return s,len(b),hashlib.sha256(b).hexdigest()
 except Exception as e:return s,str(e)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
 for result in ex.map(fetch,symbols):print(result,flush=True)
