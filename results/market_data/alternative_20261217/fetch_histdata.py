"""Public HistData form; one serial request pair per archive. Stop on any rate limit/block."""
import argparse,pathlib,hashlib,html.parser,urllib.request,urllib.parse,http.cookiejar,time,zipfile,io,json,sys
class Form(html.parser.HTMLParser):
 def __init__(self):super().__init__();self.active=False;self.inputs={};self.action=None
 def handle_starttag(self,tag,attrs):
  d=dict(attrs)
  if tag=='form' and d.get('id')=='file_down':self.active=True;self.action=d['action']
  elif tag=='input' and self.active and d.get('type')=='hidden' and d.get('name'):self.inputs[d['name']]=d.get('value','')
 def handle_endtag(self,tag):
  if tag=='form':self.active=False
def fetch(s,y,m,root):
 key=f'{y}{m:02}' if m is not None else str(y); p=root/f'DAT_ASCII_{s}_M1_{key}.zip'
 if p.exists():
  with zipfile.ZipFile(p) as z:assert z.testzip() is None
  return p
 page=f'https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{s.lower()}/{y}'+(f'/{m}' if m is not None else '')
 op=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
 with op.open(urllib.request.Request(page,headers={'User-Agent':'Mozilla/5.0'}),timeout=40) as r:h=r.read().decode('utf8','replace')
 f=Form();f.feed(h)
 assert f.action=='/get.php' and f.inputs.get('fxpair','').upper()==s and f.inputs.get('date')==str(y) and f.inputs.get('platform')=='ASCII' and f.inputs.get('timeframe')=='M1' and f.inputs.get('tk')
 if m is not None:assert f.inputs.get('datemonth')==key
 time.sleep(2)
 with op.open(urllib.request.Request(urllib.parse.urljoin(page,f.action),data=urllib.parse.urlencode(f.inputs).encode(),headers={'User-Agent':'Mozilla/5.0','Referer':page,'Origin':'https://www.histdata.com','Content-Type':'application/x-www-form-urlencoded'}),timeout=120) as r:b=r.read()
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  assert z.testzip() is None and any(x.upper().endswith('.CSV') and s in x.upper() for x in z.namelist())
 p.with_suffix('.tmp').write_bytes(b);p.with_suffix('.tmp').replace(p)
 return p
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent/'raw_histdata');p.add_argument('--years',nargs='+',type=int,default=[2026]);p.add_argument('--months',nargs='+',type=int,default=list(range(3,10)));p.add_argument('--symbols',nargs='+',default=['XAUUSD','XAGUSD','EURUSD','USDJPY']);p.add_argument('--delay',type=float,default=3);a=p.parse_args()
 a.root.mkdir(exist_ok=True,parents=True)
 for y in a.years:
  for m in a.months if y==2026 else [None]:
   for s in a.symbols:
    try:
     f=fetch(s,y,m,a.root)
     print(json.dumps(dict(symbol=s,year=y,month=m,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())),flush=True)
     time.sleep(max(a.delay,2))
    except Exception as e:
     print(json.dumps(dict(symbol=s,year=y,month=m,error=str(e))),flush=True)
     raise SystemExit(2)
if __name__=='__main__':main()
