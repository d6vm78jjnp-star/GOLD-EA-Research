"""List source duplicate rows in monthly archives and the target window."""
import zipfile,pathlib,pandas as pd
from audit_market import TARGET_START,TARGET_END
ROOT=pathlib.Path(__file__).resolve().parent
r=[]
for f in sorted((ROOT/'raw_histdata').glob('*_2026??.zip')):
    with zipfile.ZipFile(f) as z:
        n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]
        a=pd.read_csv(z.open(n),sep=';',header=None,usecols=[0])[0]
    t=pd.to_datetime(a,format='%Y%m%d %H%M%S').dt.tz_localize('Etc/GMT+5').dt.tz_convert('UTC')
    dup=t.duplicated(keep=False)
    selected=dup&(t>=TARGET_START)&(t<TARGET_END)
    if dup.any():
        r.append(dict(symbol=f.name.split('_')[2],file=f.name,raw_duplicate_rows=int(dup.sum()),target_duplicate_rows=int(selected.sum()),first_duplicate=t[dup].min(),last_duplicate=t[dup].max()))
pd.DataFrame(r).to_csv(ROOT/'results/full_target/duplicate_audit.csv',index=False)
