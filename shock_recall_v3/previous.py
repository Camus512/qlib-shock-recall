"""One custom Qlib operator. Modes are ablations of the same price-path calculation."""
from numbers import Integral, Real
from math import isfinite
import numpy as np
import pandas as pd
from qlib.data.base import ExpressionOps


def _check(horizon, blocks, half_life, minimum, mode):
    if minimum is None and isinstance(blocks, Integral):
        minimum = (3 * int(blocks) + 4) // 5
    for k,v in (("horizon",horizon), ("blocks",blocks), ("minimum",minimum)):
        if isinstance(v,bool) or not isinstance(v,Integral) or v < 1:
            raise ValueError(f"{k} must be a positive integer")
    if minimum > blocks:
        raise ValueError("minimum cannot exceed blocks")
    if isinstance(half_life,bool) or not isinstance(half_life,Real) or not isfinite(half_life) or half_life <= 0:
        raise ValueError("half_life must be finite and positive")
    if isinstance(mode,bool) or not isinstance(mode,Integral) or mode not in (0,1,2):
        raise ValueError("mode must be 0, 1 or 2")
    if mode and horizon < 2:
        raise ValueError("Timing comparisons require at least two returns")
    return int(horizon), int(blocks), float(half_life), int(minimum), int(mode)


def _timing_weights(horizon):
    """Gaussian kernel indexed by session distance. One bar apart has weight 1/2."""
    t = np.arange(horizon, dtype=float)
    return np.exp2(-(t[:, None] - t[None, :]) ** 2)


def _similarity(x, y, mode):
    """Compare each cue to the true history and all its within-block circular shifts."""
    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    h = x.shape[1]
    kernel = _timing_weights(h) if mode == 2 else None
    def apply(a):
        return a if kernel is None else np.einsum("ij,jk->ik", a, kernel)

    kx = apply(x)
    xx = dot(kx, x)
    def match(history):
        energy = xx + dot(apply(history), history)
        cross = 2 * dot(kx, history)
        return np.clip(np.divide(cross, energy, out=np.zeros_like(cross), where=energy > 0), 0, 1)

    aligned = match(y)
    if mode == 0:
        return aligned
    null = aligned.copy()
    for shift in range(1, h):
        null += match(np.roll(y, shift, axis=1))
    return aligned - null / h


def shock_recall(prices: pd.Series, horizon=5, blocks=50, half_life=60, minimum=None, mode=1):
    """Price input in ascending order. Keep missing rows on the trading calendar.

    A current block with a missing price cannot be evaluated. Ignore only the
    affected historical blocks. The default minimum is 60% of reference blocks.
    Neither prices nor returns are filled. An incomplete warmup is permitted
    after the minimum number of complete references has been reached.

    For each historical loss, mode 1 returns credit for alignment above the
    mean similarity of all circular shifts of that historical block. Mode 2
    applies a Gaussian timing kernel first. Both scores can be negative.
    Mode 0 preserves absolute similarity. All modes output zero for a complete
    nondeclining cue and NaN when coverage is insufficient. For research
    only. No model parameter is a calibrated estimate of human memory.
    """
    h, n, half, minimum, mode = _check(horizon, blocks, half_life, minimum, mode)
    x = prices.to_numpy(dtype=np.float64, na_value=np.nan)
    out = np.full(len(x), np.nan)
    if len(x) <= (minimum + 1) * h:
        return pd.Series(out, index=prices.index, name=prices.name)
    good = np.isfinite(x) & (x > 0)
    bad = np.r_[0, np.cumsum(~good)]
    whole = bad[h+1:] == bad[:-h-1]
    logp = np.log(np.where(good, x, 1.0))
    net = logp[h:] - logp[:-h]
    paths = np.lib.stride_tricks.sliding_window_view(np.diff(logp), h)
    # i is a start in price space. Allow early dates only after enough complete blocks.
    i = np.flatnonzero(whole)
    i = i[i >= minimum * h]
    n = min(n, (len(x)-1)//h - 1)
    cols = np.arange(1, n + 1)
    refs = i[:,None] - h * cols
    usable = (refs >= 0) & whole[refs.clip(min=0)]
    count = usable.sum(axis=1)
    ready = count >= minimum
    out[i[ready]+h] = 0
    active = ready & (net[i] < 0)
    if active.any():
        i, refs, usable = i[active], refs[active], usable[active]
        rows, js = np.nonzero(usable)
        moves = net[refs[rows, js]]
        typical = np.bincount(rows, weights=np.abs(moves), minlength=len(i)) / count[active]
        # Subtract the age of the nearest usable block to avoid underflow.
        with np.errstate(over="ignore", under="ignore"):
            time = np.exp2(-(js - usable.argmax(axis=1)[rows]).astype(float) * h / half)
        denominator = np.bincount(rows, weights=time, minlength=len(i))
        down = moves < 0
        r = rows[down]
        hist = refs[r, js[down]]
        loss = -moves[down]
        salience = loss / (loss + typical[r])
        vals = np.zeros(len(r))
        # Bound the temporary arrays independently of the size of the panel.
        for a in range(0, len(r), 16384):
            sl = slice(a, a + 16384)
            vals[sl] = _similarity(paths[i[r[sl]]], paths[hist[sl]], mode)
        numerator = np.bincount(r, weights=time[down] * salience * vals, minlength=len(i))
        out[i+h] = 100 * numerator / denominator
    return pd.Series(out, index=prices.index, name=prices.name)


class ShockRecall(ExpressionOps):
    """ShockRecall($close,5,50,60,30,1) uses up to 255 prior bars and today.

    Register this class instead of v1. Mode 0 uses the original kernel with
    gap-safe history, 1 subtracts an alignment baseline (default), and 2
    additionally allows nearby days to match. Modes 1 and 2 are signed."""

    def __init__(self, feature, horizon=5, blocks=50, half_life=60, minimum=None, mode=1):
        self.feature = feature
        self.params = _check(horizon, blocks, half_life, minimum, mode)
        self.history = self.params[0] * (1 + self.params[1])

    def __str__(self):
        return "ShockRecall(" + str(self.feature) + "," + ",".join(map(str,self.params)) + ")"

    def _load_internal(self, instrument, start_index, end_index, *args):
        prices = self.feature.load(instrument, start_index, end_index, *args)
        return shock_recall(prices, *self.params)

    def get_longest_back_rolling(self):
        return self.feature.get_longest_back_rolling() + self.history

    def get_extended_window_size(self):
        left, right = self.feature.get_extended_window_size()
        return left + self.history, right
