"""Limited public Dukascopy tick sample, UTC, raw hourly files."""
import pathlib,urllib.request,datetime,concurrent.futures,lzma,struct,hashlib,csv
O=pathlib.Path(__file__).parent;D=O/'ticks';D.mkdir(exist_ok=True)
def get(pair):
 s,h=pair;p=D/f'{s}_20260407_{h:02}.bi5'
 url=f'https://www.dukascopy.com/datafeed/{s}/2026/03/07/{h:02}h_ticks.bi5'
 try:
  if p.exists(): raw=p.read_bytes()
  else:
   with urllib.request.urlopen(url,timeout=18) as r:raw=r.read()
  data=lzma.decompress(raw);assert len(data)%20==0 and len(data)>0
  ticks=list(struct.iter_unpack('>IIIff',data));assert all(0<=x[0]<3600000 and x[1]>=x[2]>0 for x in ticks)
  p.write_bytes(raw);res=(s,h,len(ticks),hashlib.sha256(raw).hexdigest(),url,'ok')
 except Exception as e:res=(s,h,0,'',url,str(e))
 print(res[:4],res[-1],flush=True);return res
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:r=list(e.map(get,[(s,h) for s in ['XAUUSD','USDJPY'] for h in range(6,19)]))
with open(O/'tick_coverage.csv','w') as f:w=csv.writer(f);w.writerow(['symbol','hour_utc','ticks','sha256','url','status']);w.writerows(r)
