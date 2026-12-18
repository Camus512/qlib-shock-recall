"""ShockRecall v3. One Qlib operator for matching overnight and intraday losses.

Use adjusted closing and opening prices on the same trading calendar. This is
a research feature, not a measured investor response or a probability.
"""
from math import isfinite
from numbers import Integral, Real

import numpy as np
import pandas as pd
from qlib.data.base import ExpressionOps


def _check(horizon, history, half_life, minimum):
    for name, value in (("horizon", horizon), ("history", history), ("minimum", minimum)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if minimum > history:
        raise ValueError("minimum cannot exceed history")
    if (isinstance(half_life, bool) or not isinstance(half_life, Real)
            or not isfinite(half_life) or half_life <= 0):
        raise ValueError("half_life must be finite and positive")
    return int(horizon), int(history), float(half_life), int(minimum)


def _sum(values, length):
    result = np.zeros(len(values), dtype=float)
    if length <= len(values):
        result[length - 1:] = np.convolve(values, np.ones(length), mode="valid")
    return result


def _ratio(x, denominator):
    return np.divide(x, denominator, out=np.zeros_like(x), where=denominator > 0)


def components(close, opening, horizons=(5, 20), history=250, half_life=60, minimum=150, *, comparisons=True):
    """Shared calculations for the main feature and the study controls."""
    size = len(close)
    names = ("sum", "split", "cue", "history", "addcue", "addhistory") if comparisons else ("sum",)
    output = {name + str(h): np.full(size, np.nan) for h in horizons for name in names}
    if size == 0:
        return output

    # The previous close is required. Keep invalid bars in their time slots.
    good = np.isfinite(close) & (close > 0)
    valid = good & np.isfinite(opening) & (opening > 0) & np.r_[False, good[:-1]]
    log_close = np.log(np.where(good, close, 1.).astype(float))
    log_open = np.log(np.where(valid, opening, 1.).astype(float))
    overnight = np.where(valid, log_open - np.roll(log_close, 1), 0.)
    intraday = np.where(valid, log_close - log_open, 0.)
    gap_loss = np.maximum(-overnight, 0.)
    day_loss = np.maximum(-intraday, 0.)

    weights = np.exp2(-np.arange(min(history, size), dtype=float) / half_life)

    def weighted(x):
        return np.convolve(x, weights, mode="full")[:size]

    observed = weighted(valid.astype(float))
    magnitude = weighted((np.abs(overnight) + np.abs(intraday)) * .5)
    past_gap = weighted(gap_loss)
    past_day = weighted(day_loss)
    count = np.cumsum(valid)
    count[history:] = count[history:] - count[:-history]

    for h in horizons:
        rows = np.flatnonzero((_sum(valid.astype(float), h) == h) & (np.arange(size) >= h))
        rows = rows[count[rows - h] >= minimum]
        past = rows - h  # Most recent historical session precedes the cue.
        typical = _ratio(magnitude[past], observed[past])

        def loss(phase, past_loss):
            recent = _sum(phase, h)[rows] / h
            current = _ratio(recent, recent + typical)
            memory = _ratio(past_loss[past], past_loss[past] + magnitude[past])
            return current, memory

        gap, old_gap = loss(gap_loss, past_gap)
        day, old_day = loss(day_loss, past_day)
        output[f"sum{h}"][rows] = 100 * (day * old_day + gap * old_gap)
        if comparisons:
            output[f"split{h}"][rows] = 100 * (day * old_day - gap * old_gap)
            output[f"cue{h}"][rows] = 100 * (day - gap)
            output[f"history{h}"][rows] = 100 * (old_day - old_gap)
            output[f"addcue{h}"][rows] = 100 * (day + gap)
            output[f"addhistory{h}"][rows] = 100 * (old_day + old_gap)
    return output


def shock_recall(close: pd.Series, opening: pd.Series, horizon=20, history=250, half_life=60, minimum=150):
    """Score recurring downside activity from 0 to 100. Input gaps remain NaN.

    Missing observations invalidate a recent window. History allows gaps,
    excludes broken returns and keeps their time distance. Inputs must have
    a unique ascending index containing every trading day.
    """
    h, n, half, m = _check(horizon, history, half_life, minimum)
    if not close.index.equals(opening.index) or not close.index.is_unique or not close.index.is_monotonic_increasing:
        raise ValueError("align close and open on a unique ascending trading calendar")
    values = components(
        close.to_numpy(dtype=float, na_value=np.nan),
        opening.to_numpy(dtype=float, na_value=np.nan),
        horizons=(h,), history=n, half_life=half, minimum=m, comparisons=False,
    )
    return pd.Series(values[f"sum{h}"], index=close.index, name=close.name)


class ShockRecall(ExpressionOps):
    """ShockRecall($close,$open,20,250,60,150). Register only one version at a time."""

    def __init__(self, close, opening, horizon=20, history=250, half_life=60, minimum=150):
        if not all(hasattr(x, "load") for x in (close, opening)):
            raise TypeError("ShockRecall v3 requires both $close and $open expressions")
        self.close, self.opening = close, opening
        self.params = _check(horizon, history, half_life, minimum)
        self.lookback = self.params[0] + self.params[1]

    def __str__(self):
        return f"ShockRecall({self.close},{self.opening}," + ",".join(map(str, self.params)) + ")"

    def _load_internal(self, instrument, start_index, end_index, *args):
        close = self.close.load(instrument, start_index, end_index, *args)
        opening = self.opening.load(instrument, start_index, end_index, *args)
        return shock_recall(close, opening, *self.params)

    def get_longest_back_rolling(self):
        return self.lookback + max(self.close.get_longest_back_rolling(), self.opening.get_longest_back_rolling())

    def get_extended_window_size(self):
        ca, cb = self.close.get_extended_window_size()
        oa, ob = self.opening.get_extended_window_size()
        return max(ca, oa) + self.lookback, max(cb, ob)
