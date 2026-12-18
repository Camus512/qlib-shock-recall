import unittest
import math
from pathlib import Path
import tempfile
import pandas as pd
import numpy as np
import qlib
from qlib.data import D
from qlib.data.base import Feature
from qlib.data.ops import Ref
from shock_recall import shock_recall, ShockRecall


def oracle(close,opening,h,n,half,minimum):
    """Scalar reference on the last date, independent of vectorized windows."""
    def session(t):
        if t<1 or not all(np.isfinite(q) and q>0 for q in [opening[t],close[t-1],close[t]]):
            return None
        return [math.log(opening[t]/close[t-1]),math.log(close[t]/opening[t])]
    stop=len(close)-h
    recent=[session(t) for t in range(stop,len(close))]
    if any(x is None for x in recent):
        return np.nan
    old=[(session(stop-1-j),2**(-j/half)) for j in range(n)]
    old=[(ret,w) for ret,w in old if ret is not None]
    if len(old)<minimum:
        return np.nan
    weights=sum(w for _,w in old)
    scale=sum((abs(r[0])+abs(r[1]))*w for r,w in old)/(2*weights)
    def normalize(x):
        return x/(x+scale) if x+scale else 0.
    total=0
    for i in (0,1):
        r=sum(max(-q[i],0) for q in recent)/h
        m=sum(max(-q[i],0)*w for q,w in old)/weights
        total+=normalize(r)*normalize(m)
    return 100*total


class TestRecall(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(727)
        self.c=pd.Series(np.exp(rng.normal(0,.02,480).cumsum()))
        self.o=self.c*np.exp(rng.normal(0,.018,480))

    def test_oracle(self):
        self.c.iloc[[11,33,98,156]]=np.nan
        self.o.iloc[[5,6,29,140,318]]=np.nan
        for args in [(5,30,10,17),(20,250,60,150)]:
            result=shock_recall(self.c,self.o,*args)
            expected=[oracle(self.c.values[:i],self.o.values[:i],*args) for i in range(1,481)]
            np.testing.assert_allclose(result,expected,atol=1e-9,equal_nan=True)
            self.assertTrue(result.dropna().between(0,100).all())

    def test_zero_net_move(self):
        # A drop overnight followed by a full recovery still matches historical overnight losses.
        c=pd.Series([1.]*300)
        o=pd.Series([.9]*300)
        aligned=shock_recall(c,o).iloc[-1]
        self.assertGreater(aligned,0)
        o.iloc[-20:]=1.1
        self.assertAlmostEqual(shock_recall(c,o).iloc[-1],0.)

    def test_minimum(self):
        self.assertEqual(shock_recall(self.c,self.o).first_valid_index(),170)
        self.assertTrue(shock_recall(self.c[:0],self.o[:0]).empty)
        c=pd.Series([1.]*200)
        self.assertEqual(shock_recall(c,c).iloc[-1],0.)

    def test_no_future_or_distant_past(self):
        orig=shock_recall(self.c,self.o)
        self.c.iloc[380:]=300
        self.o.iloc[380:]=400
        np.testing.assert_allclose(orig[:380],shock_recall(self.c,self.o)[:380])
        np.testing.assert_allclose(orig.iloc[350],shock_recall(self.c.iloc[80:351],self.o.iloc[80:351]).iloc[-1])

    def test_gaps(self):
        for v in [np.nan,np.inf,0,-1]:
            c=self.c.copy()
            c.iloc[305]=v
            score=shock_recall(c,self.o)
            self.assertTrue(score.iloc[305:326].isna().all())
            self.assertTrue(np.isfinite(score.iloc[326]))

    def test_scale(self):
        np.testing.assert_allclose(shock_recall(self.c,self.o),shock_recall(200*self.c,200*self.o),atol=1e-10)

    def test_validation(self):
        for kw in [dict(minimum=251),dict(half_life=np.nan),dict(horizon=0),dict(history=3.2),dict(half_life=True)]:
            with self.assertRaises(ValueError):
                shock_recall(self.c,self.o,**kw)
        with self.assertRaises(ValueError):
            shock_recall(self.c,self.o[1:])
        with self.assertRaises(ValueError):
            shock_recall(self.c[::-1],self.o[::-1])
        self.assertEqual(ShockRecall(Feature("close"),Ref(Feature("open"),2)).get_extended_window_size(),(272,0))

    def test_qlib(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            dates=pd.bdate_range("2020-01-01",periods=len(self.c)).strftime("%Y-%m-%d")
            (root/"calendars").mkdir()
            (root/"calendars/day.txt").write_text("\n".join(dates)+"\n")
            folder=root/"features/aaa"
            folder.mkdir(parents=True)
            self.o.iloc[300]=np.nan
            for name,prices in [("close",self.c),("open",self.o)]:
                np.r_[0,prices].astype("<f4").tofile(folder/f"{name}.day.bin")
            qlib.init(provider_uri=d,custom_ops=[ShockRecall],kernels=1,logging_level=40)
            expr=["ShockRecall($close,$open)"]
            expected=shock_recall(self.c.astype('f4'),self.o.astype('f4'))
            for start in [0,111,479]:
                val=D.features(["AAA"],expr,start_time=dates[start],end_time=dates[-1]).loc["AAA"].iloc[:,0]
                np.testing.assert_allclose(val,expected.iloc[start:],atol=1e-5)

if __name__=="__main__":
    unittest.main(verbosity=2)
