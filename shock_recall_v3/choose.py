"""Use only the predefined validation dates and four candidate formulae."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from train import CANDIDATES,SEEDS
from metrics import daily,paired

def choose(work,dest):
    folder=work/"valid"
    names=["base","v2",*CANDIDATES]
    preds={f"{g}_{s}":np.load(folder/f"{g}_{s}.npy") for g in names for s in SEEDS}
    with np.load(folder/"rows.npz") as p:
        assert p["dt"].min()>=np.datetime64('2021') and p["dt"].max()<np.datetime64('2023')
        table=daily(p,preds)
    table.to_csv(dest/"validation_daily.csv")
    ordered={g:table[[f"{g}_{s}_RankIC" for s in SEEDS]].mean(axis=1) for g in names}
    winner=max(CANDIDATES,key=lambda g:ordered[g].mean())
    h=5 if winner.endswith('5') else 20
    assert str(h) in winner
    report=dict(choice=winner,horizon=h,days=len(table),rank_ic={k:v.mean() for k,v in ordered.items()},
                vs_previous=paired(ordered[winner]-ordered["v2"]),vs_base=paired(ordered[winner]-ordered["base"]))
    (dest/"choice.json").write_text(json.dumps(report,indent=2))
    print(report)
if __name__=="__main__":
    choose(Path(sys.argv[1]),Path(sys.argv[2]))
