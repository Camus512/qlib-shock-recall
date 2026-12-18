"""Remove the component predictable from Alpha158 on strictly earlier training years."""
from core import *
from scipy.stats import rankdata

PARAMS=dict(objective="regression",num_leaves=63,max_depth=8,min_data_in_leaf=500,
            learning_rate=.075,lambda_l2=100,max_bin=127,deterministic=True,
            force_col_wise=True,seed=81,num_threads=4,verbosity=-1)

def panel(folder,initial):
    with np.load(folder/'rows.npz') as p:
        dt=p['dt' if initial else 'date']
        y=p['y'].astype(float)
        mat=np.load(folder/'x.npy',mmap_mode='r')
        v=p['sum20'] if initial else mat[:,158]
        ok=np.isfinite(y)&np.isfinite(v)
        x=np.ascontiguousarray(mat[ok,:158])
        days=dt[ok]
        data=np.column_stack([v[ok],y[ok]])
    groups=pd.DataFrame(data,index=pd.DatetimeIndex(days.astype("datetime64[ns]")))
    rank=groups.groupby(level=0).rank(pct=True)
    rank=rank-rank.groupby(level=0).transform('mean')
    return x,rank.to_numpy(),days

def fit(folder,out):
    x,rank,days=panel(folder,True)
    assert days.max()<np.datetime64("2021")
    print("training",len(x),days.min(),days.max(),flush=True)
    for i,name in enumerate(["feature","outcome"]):
        # Both learners see only the original Alpha158 columns.
        ds=lgb.Dataset(x,label=rank[:,i],feature_name=NAMES)
        m=lgb.train(PARAMS,ds,num_boost_round=100)
        m.save_model(str(out/"models"/(name+".txt")))
        print(name,m.num_trees(),flush=True)

def analyze(folder,initial,name,out,beta=None):
    x,target,dt=panel(folder,initial)
    assert (dt.max()<np.datetime64('2023')) if initial else (dt.min()>=np.datetime64('2023'))
    preds=np.column_stack([lgb.Booster(model_file=str(out/"models"/(n+".txt"))).predict(x,num_threads=4)
                           for n in ["feature","outcome"]])
    del x
    days,start=np.unique(dt,return_index=True)
    def center(v):
        return v-v.mean(axis=0)
    def corr(a,b):
        return float(np.dot(center(a),center(b))/np.sqrt(np.dot(center(a),center(a))*np.dot(center(b),center(b))))
    rows=[]
    for t,a,b in zip(days,start,np.r_[start[1:],len(dt)]):
        assert b-a>=100
        v,y=target[a:b].T
        fv,fy=center(preds[a:b]).T
        e=v-fv
        u=y-fy
        vals=dict(date=str(t),count=b-a,raw=corr(v,y),residual=corr(e,u),
                  cov=(e*u).mean(),var=(e*e).mean(),feature_var=(v*v).mean(),
                  rank_base=corr(rankdata(fy),y))
        if beta is not None:
            vals['rank_plus']=corr(rankdata(fy+beta*e),y)
            vals['add_delta']=vals['rank_plus']-vals['rank_base']
        rows.append(vals)
    daily_table=pd.DataFrame(rows)
    daily_table.to_csv(out/f"results/{name}_residual.csv",index=False)
    return daily_table

def main(train_root,work,out):
    fit(train_root/'learn',out)
    val=analyze(train_root/'valid',True,'validation',out)
    beta=val['cov'].mean()/val['var'].mean()
    print('validation only coefficient',beta,flush=True)
    (out/"results/calibration.json").write_text(json.dumps(dict(coefficient=beta,
       validation_residual=val.residual.mean(),validation_n=int(val['count'].sum()),params=PARAMS),indent=2))
    series=[]
    for m in POOLS:
        df=analyze(work/m,False,m,out,beta)
        r2=1-df['var'].sum()/df.feature_var.sum()
        for key in ['raw','residual','add_delta']:
            series.append(dict(market=m,metric=key,n=df['count'].sum(),days=len(df),score_R2=r2,
                               **paired(df[key])))
        print(m,r2,df[['raw','residual','add_delta']].mean().to_dict(),flush=True)
    pd.DataFrame(series).to_csv(out/'results/residual_summary.csv',index=False)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]))
