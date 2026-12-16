"""Same-UTC-time close comparison across three published datasets.
Run with --dukascopy pointing to previously acquired daily CSVs, --hf to earlier parquet.
Archives in raw_histdata may include more months; comparison deliberately fixed to 26-31 March.
"""
import argparse,pathlib,numpy as np,pandas as pd
from audit_market import load_getdata,load_histdata,S
ROOT=pathlib.Path(__file__).resolve().parent
def compare(a,b,s,label):
    d=pd.concat([a.rename('a'),b.rename('b')],axis=1,join='inner').dropna().sort_index()
    d=d.loc['2026-03-26':'2026-03-31']
    diff=(d.a-d.b)/d.b*10000
    r=np.log(d).diff().loc[d.index.to_series().diff()==pd.Timedelta(minutes=1)].dropna()
    return dict(symbol=s,comparison=label,rows=len(d),first=d.index[0],last=d.index[-1],median_a=d.a.median(),median_b=d.b.median(),median_signed_diff_bps=diff.median(),median_abs_diff_bps=diff.abs().median(),p95_abs_diff_bps=diff.abs().quantile(.95),return_corr=r.a.corr(r.b))
def main():
    p=argparse.ArgumentParser();p.add_argument('--dukascopy',type=pathlib.Path,required=True);p.add_argument('--hf',type=pathlib.Path,required=True);a=p.parse_args()
    gd,_=load_getdata(ROOT/'raw_getdata');hd,_=load_histdata(ROOT/'raw_histdata',True)
    rows=[]
    for s in S:
        q=pd.read_parquet(a.hf/f'{s}.parquet').set_index('Time').sort_index().Close
        d=pd.concat([pd.read_csv(f) for f in sorted((a.dukascopy/s).glob('*.csv'))])
        d=d[d.volume>0].copy();d.index=pd.to_datetime(d.datetime,utc=True)
        dk=d.close.sort_index();assert dk.index.is_unique
        for label,x,y in [('GetData_vs_Dukascopy',gd[s].close,dk),('HistData_vs_Dukascopy',hd[s].close,dk),('HF_vs_Dukascopy',q,dk),('GetData_vs_HistData',gd[s].close,hd[s].close)]:
            rows.append(compare(x,y,s,label))
    r=pd.DataFrame(rows);r.to_csv(ROOT/'results'/'crosscheck_sources.csv',index=False)
    print(r[['symbol','comparison','rows','median_a','median_b','median_abs_diff_bps','return_corr']].to_string(index=False))
if __name__=='__main__':main()
