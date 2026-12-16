"""Package normalized HistData M1 bid CSVs for private research only."""
import pathlib,zipfile,io,hashlib,pandas as pd
from audit_market import load_histdata,require_histdata_files,TARGET_START,TARGET_END,S
root=pathlib.Path(__file__).resolve().parent
r=root/'raw_histdata';require_histdata_files(r,'histdata_month')
data,manifest=load_histdata(r,True,keys=[f'2026{m:02}' for m in range(3,10)])
out=root/'HistData_20260326_20260925_M1_4symbols.zip'
coverage=pd.read_csv(root/'results'/'full_target'/'coverage.csv').set_index('symbol')
norm=[]
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for s,d in data.items():
        d=d[(d.index>=TARGET_START)&(d.index<TARGET_END)].copy()
        assert len(d)==coverage.loc[s,'rows']
        d.index.name='datetime'
        raw=d[['open','high','low','close','volume']].to_csv(date_format='%Y-%m-%dT%H:%M:%SZ').encode()
        name=f'data/histdata/{s}.csv'
        z.writestr(name,raw);norm.append(dict(symbol=s,filename=name,rows=len(d),sha256=hashlib.sha256(raw).hexdigest()))
    z.writestr('normalized_manifest.csv',pd.DataFrame(norm).to_csv(index=False))
    for f in ('manifest.csv','coverage.csv','same_time.csv','lead_lag.csv','train_selected.csv','duplicate_audit.csv'):
        z.write(root/'results'/'full_target'/f,'results/'+f)
    z.writestr('README.txt','HistData public generic ASCII M1 BID bars, https://www.histdata.com/ ; for private research. Converted fixed EST UTC-05 to UTC; filtered 2026-03-26 through 2026-09-25 (UTC). No synthetic fill. Volume is zero per source. No Ask. Raw archive source checksums and counts in results/manifest.csv; normalized CSV checksums in normalized_manifest.csv. Gaps include trading closures. Different quote feed from XM or Dukascopy; no identical execution guarantee.')
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    for m in norm:
        assert hashlib.sha256(z.read(m['filename'])).hexdigest()==m['sha256']
print(out, out.stat().st_size)
