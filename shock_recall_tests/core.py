import json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

HERE=Path(__file__).resolve().parent
V3=HERE.parent/'shock_recall_v3'
sys.path.insert(0,str(V3))
from metrics import paired, daily
from shock_recall import shock_recall
SEEDS=list(range(5))
MAIN=['csi1000','outside1']
POOLS=MAIN+['csi300','csi500','outside0']
MODELS=['base','sum20']
NAMES=json.loads((V3/'results/features.json').read_text())

def verify():
    for f,h in json.loads((HERE/'hashes.json').read_text()).items():
        assert hashlib.sha256((V3/f).read_bytes()).hexdigest()==h

def models(g):
    ls=[lgb.Booster(model_file=str(V3/f'models/{g}_{s}.txt')) for s in SEEDS]
    for model in ls:
        assert model.feature_name()==NAMES+([g] if g!='base' else [])
    return ls

def inputs(root,m):
    return np.load(root/m/'x.npy',mmap_mode='r')

def prepare(db,parts,work,m):
    verify()
    out=work/m
    out.mkdir(exist_ok=True,parents=True)
    dates=np.loadtxt(db/'calendars/day.txt',dtype='datetime64[D]')
    begin=dates.searchsorted(np.datetime64('2023-01-01'))
    start=begin-270
    assert dates[-1]==np.datetime64('2026-12-16')
    blocks=[]
    for f in sorted(parts.glob('part_*.npz')):
        with np.load(f) as p:
            mask=p['dt']>=dates[begin]
            if mask.any():
                blocks.append((f,mask,p['code'][mask],p['dt'][mask],p['y'][mask]))
    code,dt,y=(np.concatenate([a[j] for a in blocks]) for j in [2,3,4])
    n=len(dt)
    order=np.lexsort((code,dt))
    inv=np.argsort(order)
    assert not ((code[order][1:]==code[order][:-1])&(dt[order][1:]==dt[order][:-1])).any()
    x=np.lib.format.open_memmap(out/'x.npy',mode='w+',dtype='f4',shape=(n,159))
    loc=dates.searchsorted(dt)-start
    j=0
    for f,mask,c,t,_ in blocks:
        with np.load(f) as p:
            vals=p['x'][mask,:158]
            x[inv[j:j+len(c)],:158]=vals
            j+=len(c)
    assert j==n
    # Calculate signals on the trading calendar without using t+1 or t+2 to define membership.
    by_stock=np.argsort(code,kind='stable')
    bounds=np.r_[0,1+np.flatnonzero(code[by_stock][1:]!=code[by_stock][:-1]),n]
    for l,r in zip(bounds,bounds[1:]):
        ids=by_stock[l:r]
        c=code[ids[0]]
        def load(field):
            raw=np.fromfile(db/'features'/c.lower()/f'{field}.day.bin',dtype='<f4')
            v=np.full(len(dates)+2,np.nan)
            v[int(raw[0]):int(raw[0])+len(raw)-1]=raw[1:]
            return v[start:]
        close=load('close')
        idx=loc[ids]
        assert (close[idx]>0).all()
        expected=close[idx+2]/close[idx+1]-1
        np.testing.assert_allclose(expected,y[ids],atol=2e-7,equal_nan=True)
        factor=shock_recall(pd.Series(close[:-2]),pd.Series(load('open')[:-2]))
        x[inv[ids],158]=factor.to_numpy()[idx]
    x.flush()
    days,starts=np.unique(dt[order],return_index=True)
    assert np.array_equal(days,dates[begin:])
    np.savez(out/'rows.npz',date=dt[order],code=code[order],y=y[order],starts=starts)
    preds={}
    for g in MODELS:
        z=x if g=='sum20' else np.ascontiguousarray(x[:,:158])
        for s,booster in enumerate(models(g)):
            preds[g+str(s)]=booster.predict(z,num_threads=4)
        preds[g+'avg']=np.mean([preds[g+str(s)] for s in SEEDS],axis=0)
    assert all(np.isfinite(v).all() for v in preds.values())
    np.savez(out/'pred.npz',date=dt[order],code=code[order],**preds)
    print(m,n,np.isfinite(y).sum(),len(days),len(bounds)-1,flush=True)
if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:4]),sys.argv[4])
