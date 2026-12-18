# ShockRecall

[简体中文](README.zh-CN.md) · [Operator](shock_recall_v3/shock_recall.py) · [Reproduce the study](REPRODUCING.md) · [MIT](LICENSE)

**Do recent losses occur in the same part of the trading day as past losses?** ShockRecall adds one feature to [Microsoft Qlib](https://github.com/microsoft/qlib). It treats overnight gaps and intraday moves separately. A stock can open below yesterday's close and recover every day, leaving its closing price unchanged. The feature retains that recurring downside pattern.

The score ranges from 0 to 100. A higher score indicates stronger overlap in the timing of losses. It has no built-in bullish or bearish direction. Prices alone cannot establish what investors remember.

**Research preview.** Adding the feature to Alpha158 improved average return ranking slightly in this experiment. The results do not establish a reliable forecasting or trading advantage.

## Try it without market data

Use Python 3.12 in a fresh environment. On macOS, LightGBM may require an OpenMP runtime.

```bash
git clone https://github.com/Camus512/qlib-shock-recall.git
cd qlib-shock-recall
python -m pip install .
python demo.py
```

Both simulated stocks close at 100 every day. Historically they open at 98. During the last 20 sessions the first continues to open at 98, while the second opens at 102 and falls back to 100. Their final scores are **25.00** and **0.00**. These are feature values, with no probability interpretation.

## Use in Qlib

Point `provider_uri` at your own daily Qlib data. Both prices must use the same adjustment convention.

```python
import qlib
from qlib.data import D
from shock_recall import ShockRecall

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn",
          custom_ops=[ShockRecall])
scores = D.features(
    ["SH600000"], ["ShockRecall($close,$open,20,250,60,150)"],
    start_time="2025-01-01", end_time="2025-03-31",
)
```

For aligned pandas Series, use `from shock_recall import shock_recall` and call `shock_recall(close, opening)`. Keep missing sessions in the index. You can also copy the [single Python module](shock_recall_v3/shock_recall.py) into an existing Qlib environment.

## How it works

For each session compute $g_t=\log(O_t/C_{t-1})$ and $d_t=\log(C_t/O_t)$. Use only the downside of each return, $L(r)=\max(0,-r)$.

| Expression argument | Default | Meaning |
|---|---:|---|
| `horizon` | 20 | Recent sessions through today's close, all valid |
| `history` | 250 | Earlier sessions, ending just before the recent window |
| `half_life` | 60 | Historical weight halves every 60 trading sessions |
| `minimum` | 150 | Required valid historical sessions |

For phase $i$ (overnight or intraday), $R_i$ is the recent mean loss and $H_i$ is the historical weighted mean loss. $S$ is the weighted historical mean of $(|g|+|d|)/2$. Weights are $2^{-k/60}$ by default, with $k=0$ for the newest historical session.

$$
\mathrm{ShockRecall}_t=100\sum_{i\in\{g,d\}}\frac{R_i}{R_i+S}\frac{H_i}{H_i+S}
$$

A zero denominator contributes zero. A session requires a positive finite previous close, open and close. Gaps keep their original time distance. Insufficient observations return `NaN`. Defaults require at least 171 price rows and use up to 271, including today.

## What changed in the experiment?

LightGBM used either 158 Qlib features alone or the same features plus ShockRecall. Training used CSI 1000 in 2016–2020. Validation in 2021–2022 selected the 20-session sum from [four variants](shock_recall_v3/design.json). Signals at close $t$ target the close-to-close return from $t+1$ to $t+2$. The evaluation covers January 3, 2023 through December 16, 2026, with 956 labeled signal dates and 958 portfolio sessions.

| Sample | Mean Rank IC, baseline → augmented | Annualized net return, baseline → augmented | Difference in percentage points, 95% interval |
|---|---:|---:|---:|
| CSI 1000, primary | 0.029855 → 0.030399 | 0.59% → 1.53% | +0.94 [−1.20, +3.24] |
| Outside 1, additional sample | 0.055279 → 0.055802 | 11.51% → 11.27% | −0.24 [−4.69, +3.96] |

Rank IC measures how closely daily predicted rankings match subsequent return rankings. The primary gain was **+0.000544** with a 95% interval of **[−0.000102, +0.001187]**. After accounting for information predictable from Alpha158, the residual correlation was +0.00153 [−0.00712, +0.01022].

![Annualized net return differences across five samples. All 95% intervals cross zero.](docs/intervals.svg)

- Teal rows average five paired backtests. Blue rows trade the average prediction from five models. Outside 0 and 1 use separate ticker hash samples excluding current CSI 300, 500 and 1000 members each day. All samples share the same market period.
- The simulation targets 50 positions and five replacements per day at the next close, with 0.05% buy and 0.15% sell fees. The augmented CSI 1000 portfolio averaged a **−42.48%** maximum drawdown. Adding 10 basis points per side on the same trades reduced its annualized return to **−3.19%**.
- All five paired net return intervals include zero. The 5,000 paired bootstrap draws use 20-session blocks. Intervals exclude retraining uncertainty and have no multiple-testing adjustment. Some evaluation periods were examined in earlier research. Historical simulations cannot establish live returns.

[Ranking](shock_recall_tests/results/ranking.csv) · [Residuals](shock_recall_tests/results/residual_summary.csv) · [Return intervals](shock_recall_tests/results/profit_intervals.csv) · [Missing-quote sensitivity](shock_recall_tests/results/sensitivity/returns.csv) · [Full analysis in Chinese](shock_recall_tests/README.md)

## Reproducibility

Run `make check` after installation for offline tests and chart verification. The [reproduction guide](REPRODUCING.md) covers the two research stages, including original model hashes and data requirements. The repository includes code and summary statistics. Obtain the [community snapshot](https://github.com/chenditc/investment_data/releases/tag/2026-12-16) separately to retrain the models.

Independent research project by [Camus512](https://github.com/Camus512). The [MIT license](LICENSE) covers this project. External software and data retain their own terms.
