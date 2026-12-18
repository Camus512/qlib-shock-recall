"""Same training dates, 40 trees, all input columns and paired row draws."""
import sys,json,time,gc
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
HERE=Path(__file__).resolve().parent
DESIGN=json.loads((HERE/"design.json").read_text())
CANDIDATES=["sum5","split5","sum20","split20"]
SEEDS=DESIGN["seeds"]
PARAMS=dict(objective='mse',learning_rate=.1,num_leaves=63,max_depth=8,min_data_in_leaf=500,
            lambda_l1=100,lambda_l2=500,feature_fraction=1.,bagging_fraction=.8789,bagging_freq=1,
            deterministic=True,force_col_wise=True,verbosity=-1,max_bin=127,num_threads=4)
def inputs(folder,g):
    x=np.load(folder/"x.npy",mmap_mode="c")
    if g=='base':
        return np.ascontiguousarray(x[:,:158])
    if g!='v2':
        with np.load(folder/"rows.npz") as f:
            x[:,158]=f[g]
    return x

def fit(work,dest,groups):
    learn=work/"learn"
    valid=work/"valid"
    (dest/"models").mkdir(exist_ok=True,parents=True)
    (dest/"results").mkdir(exist_ok=True)
    names=json.loads((work/"train/manifest.json").read_text())["names"]
    with np.load(learn/"rows.npz") as f:
        y=f["y"].astype(float)
        starts=f['starts']
        assert f['dt'].max()<np.datetime64("2021-01-01")
    for left,right in zip(starts,np.r_[starts[1:],len(y)]):
        v=y[left:right]
        v[:]=(v-v.mean())/v.std(ddof=1)
    assert np.isfinite(y).all()
    for g in groups:
        t=time.monotonic()
        x=inputs(learn,g)
        z=inputs(valid,g)
        columns=names+([] if g=="base" else [g])
        dataset=lgb.Dataset(x,label=y,feature_name=columns,params=PARAMS)
        for s in SEEDS:
            key=f"{g}_{s}"
            path=dest/"models"/(key+".txt")
            if path.is_file() and (valid/(key+".npy")).exists():
                continue
            params=dict(PARAMS,bagging_seed=301+s)
            model=lgb.train(params,dataset,num_boost_round=DESIGN["rounds"])
            model.save_model(str(path))
            out=model.predict(z,num_threads=4)
            assert np.isfinite(out).all()
            np.save(valid/(key+".npy"),out)
            print(key,model.current_iteration(),model.feature_importance()[-1],round(time.monotonic()-t,2),flush=True)
        del x,z,dataset
        gc.collect()
if __name__=="__main__":
    fit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
