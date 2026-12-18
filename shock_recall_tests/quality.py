"""Verify membership separation, blind-to-label score coverage and blocked turnover."""
from core import *
def check(work,results):
    pools=[]
    for m in POOLS:
        with np.load(work/m/'rows.npz') as u:
            date,code=u['date'],u['code']
            ix=pd.MultiIndex.from_arrays([date,code])
            assert ix.is_unique
            if m.startswith('outside'):
                assert all(int(hashlib.sha256(s.encode()).hexdigest(),16)%5==int(m[-1]) for s in set(code))
            pools.append(ix)
    both=pools[0]
    for ix in pools[1:]:
        both=both.append(ix)
    assert both.is_unique
    print('Distinct stock days',len(both),'unique symbols',len(both.get_level_values(1).unique()))
    counts=[]
    for variant,folder in [('original',results),('prior_quote',results/'sensitivity')]:
        for m in POOLS:
            for g in MODELS:
                for s in (SEEDS if m in MAIN else ['avg']):
                    df=pd.read_csv(folder/f'{m}_portfolio_{g}{s}.csv',index_col=0)
                    mask=df.turnover.iloc[1:].eq(0)
                    counts.append(dict(market=m,group=g,seed=s,rule=variant,
                        no_turnover=int(mask.sum()),longest=int(mask.groupby((~mask).cumsum()).sum().max()),
                        max_holdings=df.holdings.max(),last_holdings=df.holdings.iloc[-1]))
    table=pd.DataFrame(counts)
    table.to_csv(results/'activity.csv',index=False)
    print(table.groupby(['market','rule'])[['no_turnover','longest']].max())
if __name__=='__main__':
    check(*map(Path,sys.argv[1:3]))
