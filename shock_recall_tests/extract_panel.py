"""Extract Alpha158, the old score and next-session return directly from a Qlib snapshot."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"shock_recall_v3"))
import numpy as np
import pandas as pd
import qlib
from qlib.data import D
from qlib.contrib.data.handler import Alpha158
from previous import ShockRecall

def make(db,out,market,begin,end,extra=False,bucket=1):
    out.mkdir(parents=True,exist_ok=True)
    qlib.init(provider_uri=str(db.resolve()),region='cn',custom_ops=[ShockRecall],kernels=5,
              joblib_backend="loky",logging_level=40)
    fields,names=Alpha158.get_feature_config(None)
    label=Alpha158.get_label_config(None)[0]
    assert len(fields)==158 and len(label)==1
    fs=fields+["ShockRecall($close,5,50,60,30,1)",*label,"$close"]
    spans=D.list_instruments(D.instruments(market),start_time=begin,end_time=end,as_list=False)
    if extra:
        # Fixed sample by ticker hash. Exclude current index members only on active dates.
        import hashlib
        excluded={}
        for m in ["csi300","csi500","csi1000"]:
            for c,terms in D.list_instruments(D.instruments(m),start_time=begin,end_time=end,as_list=False).items():
                excluded.setdefault(c,[]).extend(terms)
        spans={c:v for c,v in spans.items() if c.startswith(("SH60","SH68","SZ00","SZ30"))
               and int(hashlib.sha256(c.encode()).hexdigest(),16)%5==bucket}
    codes=sorted(spans)
    meta={"market":market,"begin":begin,"end":end,"codes":codes,"fields":fs,"names":names}
    dest=out/"manifest.json"
    if dest.exists():
        assert json.loads(dest.read_text())==meta
    dest.write_text(json.dumps(meta,indent=2))
    dates=np.loadtxt(db/"calendars/day.txt",dtype="datetime64[D]")
    last=dates[dates<=np.datetime64(end)][-3]
    for j in range(0,len(codes),60):
        target=out/f"part_{j:04d}.npz"
        if target.exists():
            continue
        sub={c:spans[c] for c in codes[j:j+60]}
        frame=D.features(sub,fs,start_time=begin,end_time=end,freq="day")
        frame=frame.loc[frame["$close"]>0].astype("f4")
        assert not frame.index.has_duplicates and frame.columns.tolist()==fs
        x=frame.to_numpy().copy()
        x[~np.isfinite(x)]=np.nan
        code=frame.index.get_level_values("instrument").to_numpy(dtype="<U10")
        dt=frame.index.get_level_values("datetime").to_numpy(dtype="datetime64[D]")
        if extra:
            keep=np.ones(len(dt),bool)
            for c in sub:
                for a,b in excluded.get(c,[]):
                    keep &= ~((code==c)&(dt>=np.datetime64(a,"D"))&(dt<=np.datetime64(b,"D")))
            x,dt,code=x[keep],dt[keep],code[keep]
        y=x[:,159].copy()
        y[dt>last]=np.nan
        with target.with_suffix(".tmp").open("wb") as f:
            np.savez(f,code=code,dt=dt,y=y,x=x[:,:159])
        target.with_suffix(".tmp").replace(target)
        print(market,j+len(sub),len(codes),len(frame),flush=True)

if __name__=="__main__":
    make(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6],extra="--extra" in sys.argv,bucket=0 if "--bucket0" in sys.argv else 1)
