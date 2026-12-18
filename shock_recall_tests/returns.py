"""Cash/account checks, annualized absolute and incremental P&L and cost sensitivity."""
from core import *

def stats(r):
    nav=(1+r).cumprod()
    return dict(total=nav.iloc[-1]-1,annual=nav.iloc[-1]**(252/len(nav))-1,
        drawdown=(nav/nav.cummax().clip(lower=1.)-1).min(),
        sharpe=r.mean()/r.std(ddof=1)*np.sqrt(252))

def paired_annual(x,y):
    # Each bootstrap draw uses the same session blocks across paired portfolios.
    n=x.shape[0]
    rng=np.random.default_rng(721)
    logs=[np.log1p(arr) for arr in [x,y]]
    samples=[]
    for _ in range(50):
        starts=rng.integers(0,n,(100,(n+19)//20))
        indices=((starts[:,:,None]+np.arange(20))%n).reshape(100,-1)[:,:n]
        a,b=[np.expm1(z[indices].mean(axis=1)*252).mean(axis=1) for z in logs]
        samples.append(np.column_stack([a,b,a-b]))
    draws=np.vstack(samples)
    return np.quantile(draws,[.025,.975],axis=0).T

def breakeven(df):
    # Extra proportional charge that would leave terminal wealth at the initial value.
    a,b=-.02,.02
    if not np.log1p(df.net-a*df.turnover).sum()>0>np.log1p(df.net-b*df.turnover).sum():
        return np.nan
    for _ in range(35):
        mid=(a+b)/2
        if np.log1p(df.net-mid*df.turnover).sum()>0:
            a=mid
        else:
            b=mid
    return (a+b)*5000

def main(db,work,res):
    cal=pd.DatetimeIndex(pd.to_datetime((db/"calendars/day.txt").read_text().split()))
    days=cal[cal>='2023-01-01']
    assert len(days)==958
    def prices(code):
        raw=np.fromfile(db/'features'/code.lower()/'close.day.bin',dtype='<f4')
        return pd.Series(raw[1:].astype(float),index=cal[int(raw[0]):int(raw[0])+len(raw)-1]).reindex(days)
    runs,years,check,intervals,marks=[],[],[],[],[]
    for m in POOLS:
        ids=SEEDS if m in MAIN else ['avg']
        paths={}
        for g in MODELS:
            for s in ids:
                key=g+str(s)
                df=pd.read_csv(res/f'{m}_portfolio_{key}.csv',index_col=0,parse_dates=True)
                assert df.index.equals(days) and df.turnover.iloc[0]==0 and df.turnover.iloc[1]>0
                np.testing.assert_allclose(df.net,df["return"]-df.cost,atol=1e-12)
                np.testing.assert_allclose(df.nav,(1+df.net).cumprod(),atol=1e-9)
                np.testing.assert_allclose(df.nav,df.account/1e8,atol=1e-9)
                np.testing.assert_allclose(df.stressed,df.net-.001*df.turnover,atol=1e-12)
                np.testing.assert_allclose(df.total_cost.iloc[-1],(df.cost*df.account.shift(1)).sum(),rtol=1e-6)
                np.testing.assert_allclose(df.total_turnover.iloc[-1],(df.turnover*df.account.shift(1)).sum(),rtol=1e-6)
                issue=json.loads((res/f"{m}_unpriced_{key}.json").read_text())
                weight=sum(issue.values())
                for ticker,w in issue.items():
                    series=prices(ticker)
                    assert not np.isfinite(series.iloc[-1])
                    marks.append(dict(market=m,group=g,seed=s,ticker=ticker,weight=w,
                                      last_close_date=series.last_valid_index().date().isoformat()))
                paths[g,s]=df
                runs.append(dict(market=m,group=g,seed=s,**stats(df.net),gross=stats(df["return"])["annual"],
                      stress=stats(df.stressed)["annual"],turnover=df.turnover.mean(),fee_cash=df.total_cost.iloc[-1],
                      stale_w=weight,writeoff=(df.nav.iloc[-1]*(1-weight))**(252/len(days))-1,
                      extra_break_even_bp=breakeven(df)))
                for year,part in df.groupby(df.index.year):
                    years.append(dict(market=m,group=g,seed=s,year=year,days=len(part),total=stats(part.net)['total']))
        for name in ['net','stressed']:
            a,b=[np.column_stack([paths[g,s][name] for s in ids]) for g in ['sum20','base']]
            diff=a-b
            bands=paired_annual(a,b)
            for label,arr,q in zip(['v3','base','v3_minus_base'],[a,b,diff],bands):
                ann=[np.expm1(np.log1p(z).mean(axis=0)*252) for z in [a,b]]
                point=ann[0] if label=="v3" else ann[1] if label=="base" else ann[0]-ann[1]
                intervals.append(dict(market=m,cost=name,contrast=label,days=len(a),runs=len(ids),
                      positive_runs=int((point>0).sum()),annual=point.mean(),annual_low=q[0],annual_high=q[1],
                      **{'daily_'+k:v for k,v in paired(arr.mean(1)).items()}))
        if m.startswith('csi'):
            sym={'csi1000':'sh000852','csi300':'sh000300','csi500':'sh000905'}[m]
            idx=prices(sym)
            # Use just the two available endpoints. No interpolation of missing observations.
            check.append(dict(market=m,symbol=sym,start=idx.iloc[0],end=idx.iloc[-1],missing=idx.isna().sum(),
                              total=idx.iloc[-1]/idx.iloc[0]-1,annual=(idx.iloc[-1]/idx.iloc[0])**(252/len(idx))-1))
    for filename,rows in [('runs',runs),('returns_yearly',years),('profit_intervals',intervals),('indices',check),('unpriced',marks)]:
        pd.DataFrame(rows).to_csv(res/(filename+'.csv'),index=False)
    tab=pd.DataFrame(runs).drop(columns='seed').groupby(['market','group'],sort=False).mean()
    tab.to_csv(res/'returns.csv')
    annual=pd.DataFrame(years).drop(columns='seed').groupby(['market','group','year'],sort=False).mean()
    annual.to_csv(res/'yearly.csv')
    print(tab.round(6).to_string())
    print(pd.DataFrame(intervals).query("cost=='net'").round(6).to_string(index=False))
if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]))
