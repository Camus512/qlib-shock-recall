"""Check raw Qlib expression results and the additional nonmember sample."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import qlib
from qlib.data import D
from shock_recall import ShockRecall

def verify(db,work,res):
    qlib.init(provider_uri=str(db.resolve()),region="cn",kernels=3,joblib_backend="loky",
              custom_ops=[ShockRecall],logging_level=40)
    choice=json.loads((res/"choice.json").read_text())["choice"]
    assert choice=="sum20", "This delivery's default targets the recorded validation winner"
    config=json.loads((work/"train/manifest.json").read_text())
    (res/"alpha158.json").write_text(json.dumps({"names":config["names"],"fields":config["fields"][:158]},indent=2))
    dates=np.loadtxt(db/"calendars/day.txt",dtype="datetime64[D]")
    stats=[]
    for m in ["learn","valid","csi1000","csi300","csi500","nonmember"]:
        with np.load(work/m/"rows.npz") as p:
            days,code,scores=p["dt"],p["code"],p[choice]
            names,counts=np.unique(code,return_counts=True)
            target=names[counts>=100]
            selected=target[np.linspace(0,len(target)-1,24,dtype=int)]
            expr="ShockRecall($close,$open)"
            prices=D.features(selected.tolist(),[expr],start_time=str(days.min()),end_time=str(days.max()))
            ix=np.isin(code,selected)
            idx=pd.MultiIndex.from_arrays([code[ix],pd.to_datetime(days[ix].astype("datetime64[ns]"))],names=["instrument","datetime"])
            got=prices[expr].reindex(idx).to_numpy()
            np.testing.assert_allclose(got,scores[ix],atol=1e-5,equal_nan=True)
            if m=="nonmember":
                for pool in ["csi300","csi500","csi1000"]:
                    spans=D.list_instruments(D.instruments(pool),start_time=str(days.min()),end_time=str(days.max()),as_list=False)
                    for c in set(names)&set(spans):
                        mark=days[code==c]
                        for a,b in spans[c]:
                            assert not ((mark>=np.datetime64(a,"D"))&(mark<=np.datetime64(b,"D"))).any()
            stats.append(dict(pool=m,rows=len(days),codes=len(names),sessions=len(p["starts"]),first=str(days.min()),
                      last=str(days.max()),last_label=str(dates[dates.searchsorted(days.max())+2]),
                      expression_rows=int(ix.sum()),max_absolute_error=float(np.nanmax(abs(got-scores[ix])))))
    (res/"sample.json").write_text(json.dumps(stats,indent=2))
    print(pd.DataFrame(stats).to_string(index=False))
if __name__=="__main__":
    verify(*map(Path,sys.argv[1:4]))
