"""Post-hoc tradability sensitivity. A prior unpriced holding cannot occupy a sell slot."""
from pathlib import Path
import numpy as np
import pandas as pd
from qlib.backtest.signal import SignalWCache

class PriorCloseSignal(SignalWCache):
    def __init__(self,series,prices,codes,cal):
        super().__init__(series)
        self.strategy=None
        full=pd.DatetimeIndex(pd.to_datetime((prices/'calendars/day.txt').read_text().split()))
        self.missing={d:set() for d in cal}
        offset=full.get_indexer(cal)
        for sym in codes:
            f=np.fromfile(prices/'features'/sym.lower()/'close.day.bin',dtype='<f4')
            v=np.full(len(full),np.nan)
            v[int(f[0]):int(f[0])+len(f)-1]=f[1:]
            for d in cal[~np.isfinite(v[offset])]:
                self.missing[d].add(sym)

    def get_signal(self,start_time,end_time):
        signal=super().get_signal(start_time,end_time)
        d=pd.Timestamp(start_time).normalize()
        if signal is None or d not in self.missing:
            return signal
        held=set(self.strategy.trade_position.get_stock_list())
        stale=sorted(held.intersection(self.missing[d]))
        # Protect existing positions only until a quote returns. Never manufacture a sale.
        if stale:
            assert not set(signal.index).intersection(stale)
            return pd.concat([signal,pd.Series(np.inf,index=stale)])
        return signal
