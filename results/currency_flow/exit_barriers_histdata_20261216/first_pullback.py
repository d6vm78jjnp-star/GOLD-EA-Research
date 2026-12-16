"""First-pullback research: real M1 Bid OHLC, no tick execution claims.
Reuse audited HistData loader, gap-aware CPER, and execution utilities.
Standing order uses previous-close MA and previous-close flow, never current OHLC
to choose direction. Require >=0.5 pip penetration, ignore entry-bar TP, stop first.
"""
from pathlib import Path
# Execute only loader/features/helpers; no prior grid execution.
source=Path(__file__).with_name('flow_exit_barriers.py').read_text()
exec(compile(source.split('exits=[',1)[0], 'flow_exit_barriers.py', 'exec'))
from collections import defaultdict

@njit
def touches(st,level,op,hi,lo,cl,atr,minimum_atr):
    n=len(st)
    signal=np.zeros(n,np.int8);first=np.zeros(n,np.int8)
    used=False;laststate=0;prior_touch=False
    for t in range(1,n):
        s=st[t-1]
        if s!=laststate:
            used=False;prior_touch=False
        laststate=s
        if s==0 or not np.isfinite(level[t-1]) or not np.isfinite(op[t]) or not np.isfinite(cl[t-1]):
            used=False;prior_touch=False;laststate=0;continue
        lv=level[t-1]
        # Order was eligible before this minute; wait until price was outside MA.
        ready=s*(cl[t-1]-lv)>=0.005
        hit=ready and ((lo[t]<=lv-0.005) if s==1 else (hi[t]>=lv+0.005))
        if hit and not prior_touch:
            if np.isfinite(atr[t-1]) and atr[t-1]>=minimum_atr:
                signal[t]=s
                if not used:first[t]=s
            # First touch is consumed even if rejected by ATR filter.
            used=True
        prior_touch=hit
    return signal,first

@njit
def sim_touch(cands,sig,lv,op,hi,lo,cl,phase,endidx,nextobs,hold,sl,tp,mode):
    # mode 0 standing limit, mode 1 confirmed bounce next open.
    N=len(cands);out=np.empty((N,8));nn=0;last=-1
    for t in cands:
        s=sig[t];end=endidx[phase[t]];en=t if mode==0 else t+1
        if en>=end or en<last or en+hold>=end or not np.isfinite(op[en]):continue
        if mode==1 and s*(cl[t]-lv[t-1])<=0:continue
        p=lv[t-1] if mode==0 else op[en]
        x=-1;xp=0.;reason=0
        for i in range(en,en+hold+1):
            if not np.isfinite(op[i]):
                j=nextobs[i]
                if j<end:x=j;xp=op[j];reason=4
                break
            if i==en+hold:x=i;xp=op[i];reason=3;break
            g=s*(op[i]-p)*100
            top=(hi[i]-p)*100 if s==1 else (p-lo[i])*100
            bot=(lo[i]-p)*100 if s==1 else (p-hi[i])*100
            if sl>0 and g<=-sl:
                x=i;xp=op[i];reason=-1;break
            if sl>0 and bot<=-sl:
                x=i;xp=p-s*sl/100;reason=-1;break
            # Cannot know whether an entry-bar high/low was before the limit fill.
            # No favorable barrier on entry minute for standing orders.
            if (mode==1 or i>en) and tp>0 and (g>=tp or top>=tp):
                x=i;xp=p+s*tp/100;reason=1;break
        if x<0:continue
        out[nn]=np.array([t,en,x,s,p,xp,s*(xp-p)*100,reason]);nn+=1;last=x+1
    return out[:nn]

def metrics(v,c):
    z=v[:,6]-c; pos=z[z>0].sum(); neg=-z[z<0].sum()
    eq=np.r_[0,np.cumsum(z)*10]
    return dict(trades=len(z),pf=pos/neg if neg>0 else np.nan,win_pct=(z>0).mean()*100 if len(z) else np.nan,net_jpy=z.sum()*10,closed_dd_jpy=(np.maximum.accumulate(eq)-eq).max())
@njit
def ema_reset(values,period):
    out=np.full(len(values),np.nan); prev=np.nan; count=0; alpha=2./(period+1)
    for i in range(len(values)):
        v=values[i]
        if not np.isfinite(v):
            prev=np.nan;count=0;continue
        prev=v if count==0 else alpha*v+(1-alpha)*prev
        count+=1
        if count>=period:out[i]=prev
    return out
ma={}
for period in [4,20]:
    ma[f'SMA{period}']=bar.Close.rolling(period,min_periods=period).mean().to_numpy()
    # reset EMA at gaps; require period bars before qualifying
    ma[f'EMA{period}']=ema_reset(cl,period)
states={'CPER_only':align.astype(np.int8)}
for w in [15,30,60]:
    r={s:ret(s,w) for s in pairs[1:]}
    u=np.column_stack([-r['EURUSD'],-r['GBPUSD'],-r['AUDUSD'],-r['NZDUSD'],r['USDCHF'],r['USDCAD']])
    j=np.column_stack([-r['EURJPY'],-r['GBPJPY'],-r['AUDJPY'],-r['NZDJPY'],-r['CHFJPY'],-r['CADJPY']])
    valid=np.isfinite(u).all(1)&np.isfinite(j).all(1)
    for k in [5,6]:
        fl=np.select([valid&((u>0).sum(1)>=k)&((j<0).sum(1)>=k),valid&((u<0).sum(1)>=k)&((j>0).sum(1)>=k)],[1,-1],0).astype(np.int8)
        states[f'flow{w}_{k}']=np.where(fl==align,fl,0).astype(np.int8)
exits=[('fixed30',30,0.,0.),('fixed60',60,0.,0.),('SL12_TP24',120,12.,24.),('SL20_TP40',120,20.,40.)]
rows=[];selected={};counts=0;logs=[]
for state,st in states.items():
    for name,lv in ma.items():
        for amin in [0.,1.5,3.]:
            allsig,fsig=touches(st,lv,op,hi,lo,cl,atr,amin)
            for freq,sig in [('all_touch',allsig),('first_touch',fsig)]:
                cands=np.flatnonzero(sig)
                for mode in [0,1]:
                    entry=['limit','confirmed_next_open'][mode]
                    for ex,h,sl,tp in exits:
                        trades=sim_touch(cands,sig,lv,op,hi,lo,cl,phase,endidx,nextobs,h,sl,tp,mode)
                        assert np.all(trades[:,1]>=trades[:,0]) and np.all(trades[:,2]>=trades[:,1]) and np.all(trades[1:,1]>trades[:-1,2])
                        p=phase[trades[:,0].astype(int)]
                        key=dict(state=state,ma=name,minimum_atr=amin,frequency=freq,entry=entry,exit=ex)
                        counts+=1
                        vals={}
                        for ph,pn in enumerate(phase_names):
                            for cost in [0.,1.,2.4]:
                                z=metrics(trades[p==ph],cost);rows.append(dict(**key,phase=pn,cost_pips=cost,**z));vals[ph,cost]=z
                        tr,va=vals[0,2.4],vals[1,2.4]
                        group=('CPER_only' if state=='CPER_only' else 'true_flow',freq,entry)
                        if min(tr['trades'],va['trades'])>=(100 if len(a.years)>1 else 50) and np.isfinite(va['pf']) and (group not in selected or va['pf']>selected[group][0]):
                            selected[group]=(va['pf'],key,trades.copy())
    print(state,'complete',flush=True)
df=pd.DataFrame(rows);df.to_csv(O/'grid.csv',index=False)
sel=[]
for group,(_,key,trades) in selected.items():
    p=phase[trades[:,0].astype(int)]
    for ph,pn in enumerate(phase_names):
        for cost in [0.,1.,2.4]:
            sel.append(dict(**key,phase=pn,cost_pips=cost,**metrics(trades[p==ph],cost)))
    td,ed,xd=[trades[:,i].astype(int) for i in range(3)]
    logs.append(pd.DataFrame(dict(**key,phase=np.array(phase_names)[p],touch_minute=ix[td],entry_minute=ix[ed],exit_minute=ix[xd],side=trades[:,3],entry_price=trades[:,4],exit_price=trades[:,5],gross_pips=trades[:,6],net_2_4pips_jpy=(trades[:,6]-2.4)*10,exit_reason=trades[:,7])))
pd.DataFrame(sel).to_csv(O/'selected.csv',index=False)
pd.concat(logs).to_csv(O/'selected_trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('CONFIGS',counts,'OBSERVED USDJPY',len(q),'TRADE_LOG',sum(len(x) for x in logs))
print(pd.DataFrame(sel).query('cost_pips==2.4').to_string(index=False))
