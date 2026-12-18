"""Verify saved models and recalculate the reported paired comparisons from daily files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from metrics import paired

def audit():
    src=Path(__file__).resolve().parent
    r=src/"results"
    choice=json.loads((r/"choice.json").read_text())
    version=choice["choice"]
    candidates=["sum5","split5","sum20","split20"]
    val=pd.read_csv(r/"validation_daily.csv",index_col=0,parse_dates=True)
    assert val.index.min().year==2021 and val.index.max().year==2022
    for g,test in choice["rank_ic"].items():
        np.testing.assert_allclose(val.filter(regex=f"^{g}_._RankIC$").to_numpy().mean(),test)
    assert max(candidates,key=choice["rank_ic"].get)==version=="sum20"
    names=json.loads((r/"features.json").read_text())
    assert names==json.loads((r/"alpha158.json").read_text())["names"]
    assert len(list((src/"models").glob("*.txt")))==45
    for f in sorted((src/"models").glob("*.txt")):
        model=lgb.Booster(model_file=str(f))
        group,seed=f.stem.split("_")
        assert model.feature_name()==names+([] if group=="base" else [group])
        assert model.num_trees()==40
        txt=f.read_text()
        assert f"[bagging_seed: {301+int(seed)}]" in txt
    base=pd.read_csv(r/"summary.csv")
    diff=pd.read_csv(r/"differences.csv")
    perms=pd.read_csv(r/"permutation.csv")
    placebo=pd.read_csv(r/"placebo.csv")
    def verify_delta(row,gap):
        for label,value in paired(gap).items():
            np.testing.assert_allclose(row[label],value,atol=1e-12)
    for market in base.market.unique():
        def read(suffix):
            return pd.read_csv(r/f"{market}_{suffix}.csv",index_col=0,parse_dates=True)
        a,b,c=read("daily"),read("shuffle"),read("placebo")
        assert a.index.equals(b.index) and a.index.equals(c.index)
        assert a.index.min().year==2023 and a.index.max().year==2026
        assert len(a)==956 and a.index.is_unique
        def mean(g,metric="RankIC"):
            return a[[f"{g}_{s}_{metric}" for s in range(5)]].mean(axis=1)
        for _,row in base[base.market==market].iterrows():
            for metric in ["IC","RankIC"]:
                np.testing.assert_allclose(row[metric],mean(row.group,metric).mean())
        for _,row in diff[diff.market==market].iterrows():
            verify_delta(row,mean(version)-mean(row.other))
        for _,row in perms[perms.market==market].iterrows():
            original=mean(row.group)
            np.testing.assert_allclose(b[row.group+"_0"],original,atol=1.e-11)
            shuffled=b[[f"{row.group}_{s}" for s in range(1,6)]].mean(axis=1)
            verify_delta(row,original-shuffled)
        verify_delta(placebo[placebo.market==market].iloc[0],mean(version)-c.filter(regex="_RankIC$").mean(axis=1))
    print("Verified 45 LightGBM models, validation selection, and four test panels including both shuffle controls.")
if __name__=="__main__":
    audit()
