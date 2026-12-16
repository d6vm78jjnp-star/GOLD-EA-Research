"""Download publicly offered HistData Generic ASCII M1 yearly archives via normal form.
No bypass of rate limits. Local use, raw data not committed. Fixed EST (UTC−5) timestamps.
"""
import argparse, pathlib, hashlib, html.parser, urllib.request, urllib.parse, urllib.error, http.cookiejar, time, zipfile, io, json
class DownloadForm(html.parser.HTMLParser):
 def __init__(self):super().__init__();self.active=False;self.inputs={};self.action=None
 def handle_starttag(self,tag,attrs):
  d=dict(attrs)
  if tag=='form' and d.get('id')=='file_down':self.active=True;self.action=d['action']
  elif tag=='input' and self.active and d.get('type')=='hidden' and d.get('name'):self.inputs[d['name']]=d.get('value','')
 def handle_endtag(self,tag):
  if tag=='form':self.active=False
def get(s,y,root):
 p=root/f'DAT_ASCII_{s}_M1_{y}.zip'
 if p.exists():
  with zipfile.ZipFile(p) as z: assert z.testzip() is None
  return p
 page=f'https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{s.lower()}/{y}'
 jar=http.cookiejar.CookieJar();opener=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
 with opener.open(urllib.request.Request(page,headers={'User-Agent':'Mozilla/5.0'}),timeout=35) as r: h=r.read().decode('utf-8','replace')
 form=DownloadForm();form.feed(h)
 assert form.action=='/get.php' and form.inputs.get('fxpair','').upper()==s and form.inputs.get('date')==str(y) and form.inputs.get('platform')=='ASCII' and form.inputs.get('timeframe')=='M1' and form.inputs.get('tk'), 'Expected public download form unavailable'
 time.sleep(1)
 q=urllib.request.Request(urllib.parse.urljoin(page,form.action),data=urllib.parse.urlencode(form.inputs).encode(),headers={'User-Agent':'Mozilla/5.0','Referer':page,'Origin':'https://www.histdata.com','Content-Type':'application/x-www-form-urlencoded'})
 with opener.open(q,timeout=120) as r: b=r.read()
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  assert z.testzip() is None
  assert any(x.upper().endswith('.CSV') and s in x.upper() for x in z.namelist()),z.namelist()
 tmp=p.with_suffix('.tmp');tmp.write_bytes(b);tmp.replace(p)
 return p
def main():
 P=argparse.ArgumentParser();P.add_argument('--root',default='histdata_raw');P.add_argument('--symbols',default='USDJPY EURUSD EURJPY GBPUSD GBPJPY AUDUSD AUDJPY NZDUSD NZDJPY USDCHF CHFJPY USDCAD CADJPY');P.add_argument('--years',default='2020 2021 2022 2023 2024 2025');P.add_argument('--budget',type=int,default=78);P.add_argument('--delay',type=float,default=3);a=P.parse_args()
 root=pathlib.Path(a.root);root.mkdir(parents=True,exist_ok=True);cnt=0
 # Year blocks allow one full cross-currency year before proceeding.
 for y in a.years.split():
  for s in a.symbols.split():
   try:
    p=root/f'DAT_ASCII_{s}_M1_{y}.zip'
    if not p.exists():
     if cnt>=a.budget: return
     time.sleep(max(a.delay,2));cnt+=1
    p=get(s,y,root)
    print(json.dumps({'symbol':s,'year':y,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}),flush=True)
   except Exception as e:
    print(json.dumps({'symbol':s,'year':y,'error':str(e)}),flush=True)
    raise SystemExit(2)
if __name__=='__main__':main()
