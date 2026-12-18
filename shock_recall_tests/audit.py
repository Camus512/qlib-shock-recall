"""Offline verification of coefficients, ranking tests, portfolio accounting and uncertainty."""
from core import *
from returns import stats,paired_annual

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-10)

def check(res):
    verify()
    for g in MODELS:
        assert len(models(g))==5
    for g in ["feature","outcome"]:
        learner=lgb.Booster(model_file=str(res.parent/f'models/{g}.txt'))
        assert learner.feature_name()==NAMES and learner.num_trees()==100
    val=pd.read_csv(res/'validation_residual.csv')
    assert val.date.max()<'2023-01-01'
    close(val['cov'].sum()/val['var'].sum(),json.loads((res/'calibration.json').read_text())['coefficient'])
    inputs=pd.read_csv(res/'samples.csv').set_index("market")
    ranking=pd.read_csv(res/'ranking.csv').set_index(['market','test'])
    neutral=pd.read_csv(res/'residual_summary.csv').set_index(['market','metric'])
    perms=pd.read_csv(res/'perm_summary.csv').set_index(['market','test'])
    for m in POOLS:
        table=pd.read_csv(res/f'{m}_scores.csv',index_col=0)
        residual=pd.read_csv(res/f'{m}_residual.csv',index_col=0)
        assert residual.index.equals(table.index) and len(table)==956
        assert inputs.loc[m,'scored']==inputs.loc[m,'labels']+inputs.loc[m,'unlabelled']
        for test in ['raw','residual','add_delta']:
            for key,v in paired(residual[test]).items():
                close(v,neutral.loc[(m,test),key])
        for test in ['RankIC','IC']:
            baseline,augmented=[table[[g+str(i)+'_'+test for i in range(5)]].mean(axis=1) for g in MODELS]
            for key,v in paired(augmented-baseline).items():
                close(v,ranking.loc[(m,test),key])
            if m in MAIN and test=='RankIC':
                rows=pd.read_csv(res/f'{m}_permutation.csv',index_col=0)
                assert rows.index.equals(table.index)
                for mode in ['random','conditional']:
                    gap=augmented-rows[[mode+str(i) for i in SEEDS]].mean(axis=1)
                    close(gap,rows[mode+'_gap'])
                    for key,v in paired(gap).items():
                        close(v,perms.loc[(m,mode),key])
    print('Validated frozen models, residual forecasts and two shuffle methods.')
    for folder in [res,res/'sensitivity']:
        assert len(list(folder.glob('*_portfolio_*.csv')))==26
        summary=pd.read_csv(folder/'returns.csv').set_index(['market','group'])
        ci=pd.read_csv(folder/'profit_intervals.csv').set_index(['market','cost','contrast'])
        for m in POOLS:
            seeds=SEEDS if m in MAIN else ['avg']
            paths={}
            for group in MODELS:
                annual=[]
                for s in seeds:
                    t=pd.read_csv(folder/f'{m}_portfolio_{group}{s}.csv',index_col=0)
                    assert t.index.is_unique and len(t)==958 and t.turnover.iloc[0]==0
                    close(t['return']-t.cost,t.net)
                    close((1+t.net).cumprod(),t.account/1e8)
                    close(t.stressed,t.net-0.001*t.turnover)
                    close((t.account.shift(1)*t.cost).sum(),t.total_cost.iloc[-1])
                    annual.append(stats(t.net)['annual'])
                    paths[group,s]=t
                close(np.mean(annual),summary.loc[(m,group),'annual'])
            for col in ['net','stressed']:
                a,b=[np.column_stack([paths[g,s][col] for s in seeds]) for g in ['sum20','base']]
                delta=paired_annual(a,b)[2]
                result=ci.loc[(m,col,'v3_minus_base')]
                close(delta,[result.annual_low,result.annual_high])
                close(np.mean(a-b),result.daily_delta)
        print('Verified 26 NAV paths and paired annual intervals in',folder.name)
if __name__=='__main__':
    check(HERE/'results')
