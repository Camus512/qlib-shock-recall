"""Five paired single-seed portfolios per configuration. No signal on missing closes."""
from pathlib import Path
import sys,gc,time,json
import pandas as pd
import numpy as np
import qlib
from qlib.contrib.evaluate import backtest_daily
from qlib.contrib.strategy import TopkDropoutStrategy

BENCH={key:None for key in ["csi1000","csi300","csi500","outside1","outside0"]}
CASH=1e8

def portfolios(prices,work,results,market,keys):
    qlib.init(provider_uri=str(prices.resolve()),region="cn",kernels=1,logging_level=40)
    p=np.load(work/market/"pred.npz")
    idx=pd.MultiIndex.from_arrays([pd.to_datetime(p["date"].astype("datetime64[ns]")),p["code"]],names=["datetime","instrument"])
    codes=sorted(idx.get_level_values(1).unique())
    cal=idx.get_level_values(0).unique()
    last={}
    for c in codes:
        vals=np.fromfile(prices/"features"/c.lower()/"close.day.bin",dtype="<f4")[1:]
        if len(vals)==0 or not np.isfinite(vals[-1]):
            last[c]=True
    raw=pd.read_csv(prices/"instruments/all.txt",sep=r"\s+",names=["code","start","end"],index_col=0)
    ended=set(raw.index[raw.end<str(cal[-1].date())])|set(last)
    # The source's raw change field is distorted by ex-rights events.
    # Retain the original 9.5% convention but measure it with adjusted returns.
    threshold=("$close/Ref($close,1)-1>=0.095","$close/Ref($close,1)-1<=-0.095")
    for key in keys:
        dest=results/f"{market}_portfolio_{key}.csv"
        if dest.exists():
            continue
        t=time.monotonic()
        signal=pd.Series(p[key],index=idx)
        if results.name=="sensitivity":
            from stale import PriorCloseSignal
            signal=PriorCloseSignal(signal,prices,codes,cal)
        strat=TopkDropoutStrategy(signal=signal,topk=50,n_drop=5)
        if results.name=="sensitivity":
            signal.strategy=strat
        out,pos=backtest_daily(start_time=str(cal[0].date()),end_time=str(cal[-1].date()),
                     strategy=strat,account=CASH,benchmark=BENCH[market],exchange_kwargs=dict(
                     codes=codes,limit_threshold=threshold,deal_price="close",open_cost=.0005,
                     close_cost=.0015,min_cost=5))
        out["net"]=out["return"]-out.cost
        out["nav"]=(1+out.net).cumprod()
        # A fixed-path cost stress test, 10 extra basis points per side.
        out["stressed"]=out.net-0.001*out.turnover
        out["holdings"]=[len(pos[day].get_stock_list()) for day in cal]
        np.testing.assert_array_equal(out.index.to_numpy(dtype="datetime64[ns]"),cal.to_numpy(dtype="datetime64[ns]"))
        assert np.isfinite(out[["nav","net"]]).all().all()
        if BENCH[market] is None:
            out=out.drop(columns=["bench"],errors="ignore")
        else:
            assert np.isfinite(out["bench"]).all()
        np.testing.assert_allclose(out.nav,out.account/CASH,atol=1e-7)
        assert out.turnover.iloc[0]==0 and out.turnover.iloc[1]>0
        weights=pos[cal[-1]].get_stock_weight_dict()
        held={k:v for k,v in weights.items() if k in ended}
        (results/f"{market}_unpriced_{key}.json").write_text(json.dumps({k:float(v) for k,v in held.items()}))
        print("complete", market,key,round(out.nav.iloc[-1],6),"final unavailable",held,
              "time",round(time.monotonic()-t,2),flush=True)
        out.to_csv(dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
        del out,pos,strat,weights
        gc.collect()
if __name__=="__main__":
    portfolios(*map(Path,sys.argv[1:4]),sys.argv[4],sys.argv[5:])
