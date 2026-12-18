"""Build a common calendar-checked sample. Never truncate a stock's history on index entry."""
from pathlib import Path
import json,sys
import numpy as np
from shock_recall import components

def pack(db,folder,out,kind,first,last):
    out.mkdir(exist_ok=True,parents=True)
    dates=np.loadtxt(db/"calendars/day.txt",dtype="datetime64[D]")
    a=dates.searchsorted(np.datetime64(first))
    b=dates.searchsorted(np.datetime64(last),side="right")
    blocks=[]
    for path in sorted(folder.glob('part_*.npz')):
        with np.load(path) as data:
            dt=data["dt"]
            mask=(dt>=dates[a])&(dt<=dates[b-3])&np.isfinite(data['y'])
            if mask.any():
                blocks.append((path,mask,data['code'][mask],dt[mask],data['y'][mask]))
    codes=np.concatenate([block[2] for block in blocks])
    dt=np.concatenate([block[3] for block in blocks])
    y=np.concatenate([block[4] for block in blocks])
    order=np.lexsort((codes,dt))
    assert not ((codes[order][1:]==codes[order][:-1])&(dt[order][1:]==dt[order][:-1])).any()
    inv=np.argsort(order)
    x=np.lib.format.open_memmap(out/"x.npy",mode='w+',dtype="f4",shape=(len(y),159))
    j=0
    for p,mask,c,t,z in blocks:
        with np.load(p) as f:
            vals=f['x'][mask]
            assert vals.shape[1]==(162 if kind=="prior" else 159)
            pos=inv[j:j+len(c)]
            x[pos,:158]=vals[:,:158]
            x[pos,158]=vals[:,160 if kind=="prior" else 158]
            j+=len(c)
    x.flush()
    del x
    uniq,starts=np.unique(dt[order],return_index=True)
    assert np.array_equal(uniq,dates[a:b-2])
    assert np.min(np.diff(np.r_[starts,len(y)]))>=100
    start=max(0,a-270)
    loc=dates.searchsorted(dt)
    features={}
    by_stock=np.argsort(codes,kind="stable")
    boundaries=np.r_[0,1+np.flatnonzero(codes[by_stock][1:]!=codes[by_stock][:-1]),len(codes)]
    for l,r in zip(boundaries,boundaries[1:]):
        ids=by_stock[l:r]
        target=inv[ids]
        code=codes[ids[0]]
        def raw(field):
            f=np.fromfile(db/"features"/code.lower()/f"{field}.day.bin",dtype="<f4")
            q=np.full(len(dates),np.nan)
            q[int(f[0]):int(f[0])+len(f)-1]=f[1:]
            return q[start:b]
        prices,opening=raw("close"),raw("open")
        idx=loc[ids]-start
        assert np.all(np.isfinite(prices[idx])&(prices[idx]>0))
        np.testing.assert_allclose(prices[idx+2]/prices[idx+1]-1,y[ids],atol=2.e-7)
        data=components(prices,opening)
        for k,v in data.items():
            if k not in features:
                features[k]=np.full(len(dt),np.nan,dtype="f4")
            features[k][target]=v[idx]
    np.savez(out/"rows.npz",dt=dt[order],code=codes[order],y=y[order],starts=starts,**features)
    print(out,len(dt),len(uniq),len(boundaries)-1,uniq[[0,-1]],dates[b-1],flush=True)
if __name__=="__main__":
    pack(*map(Path,sys.argv[1:4]),*sys.argv[4:7])
