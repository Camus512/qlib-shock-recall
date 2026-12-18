# Reproducing ShockRecall · 复现指南

[English overview](README.md) · [中文概览](README.zh-CN.md) · [第一阶段计算规则](shock_recall_v3/RUN.md) · [第二阶段指标说明](shock_recall_tests/RUN.md)

## 1. Offline checks · 离线检查

Run from the repository root with Python 3.12. The install needs network access. Tests use synthetic prices and the committed summary statistics. On macOS, install an OpenMP runtime if LightGBM cannot load `libomp`.

在仓库根目录运行以下命令。安装依赖需要网络。检查步骤使用合成价格和仓库内的汇总表，无需下载行情。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt .
make check
```

Without Make, run the individual checks directly.

```bash
python demo.py
python -m unittest discover -s shock_recall_v3 -v
python -m unittest discover -s checks -v
python checks/plot.py --check
```

The operator tests compare against a scalar implementation and real Qlib expression evaluation on a temporary synthetic dataset. Release checks verify input hashes, date counts, paired arithmetic across both trading rules, the archive guard and local documentation links. Rebuild the chart with `python checks/plot.py`. An optional [GitHub Actions template](ci/tests.yml.example) contains the same commands. Hosted checks are inactive until a maintainer adds the file at `.github/workflows/tests.yml`.

离线检查包括逐日公式对照、Qlib 注册、未来数据隔离、缺价处理，以及两套交易规则的汇总核算。直接核查模型和逐日收益需先完成下一节。仓库内的 GitHub Actions 文件是模板。

## 2. Retrain and simulate · 从行情重跑

The [December 16, 2026 community release](https://github.com/chenditc/investment_data/releases/tag/2026-12-16) is an external input. Check the provider's terms before using it. Both stages enforce its SHA-256 digest before extracting selected files.

```text
bd9844a3a6b06a42d08fab42f610f1242e6e2be312e0506f6ddef903e6cb04ca
```

Allow tens of GB of free disk space for separate stage caches. Use a new destination, keep Python assertions enabled, and use `--jobs 1` to reduce concurrent backtests. The scripts use multiple workers during feature extraction. Model training and portfolio simulation are substantially more expensive than the offline checks.

完整实验需要从外部取得固定日期的快照，请先了解提供方的使用条款。两个阶段各自保留缓存，建议预留数十 GB 空间。使用全新的输出目录，勿使用 Python 的 `-O` 选项。`--jobs` 只控制同时运行的回测任务数量。

```bash
curl -fL https://github.com/chenditc/investment_data/releases/download/2026-12-16/qlib_bin.tar.gz -o qlib_bin.tar.gz
python reproduce.py qlib_bin.tar.gz rerun --jobs 2
```

1. [Selection](shock_recall_v3/design.json) extracts Alpha158 and the control features, trains 45 LightGBM models, selects a formula on the validation years, checks agreement with Qlib and runs the prediction comparisons. The pipeline stops if the selected formula differs from `sum20`.
2. [Diagnostics](shock_recall_tests/plan.json) reuse the five baseline and five augmented models. Two additional regressions test residual information. The script evaluates five stock samples and 26 simulated portfolios under each of two turnover rules. Only the original rule was specified in advance.
3. Both stages run their detailed audits. Inspect `rerun/selection/shock_recall_v3/results/` and `rerun/diagnostics/shock_recall_tests/results/`. The two folders of the same names in the repository contain **published summaries only**. Weights, daily ledgers, security holdings, raw data and caches are generated locally.

The wrapper compares the retrained model files with [the original hashes](shock_recall_tests/hashes.json). Source or feature-order differences stop the run. Model binaries can differ across platforms. The wrapper records all differences in `rerun/selection/comparison.json` and freezes the hashes of the new models for stage two. Add `--require-exact` to stop on any mismatch. Published hashes remain unchanged. Original research reused feature caches across stages, while this entry point rebuilds the inputs.

第一阶段选择公式、训练模型并验证表达式。第二阶段复用其中 10 个模型做独立信息检验及模拟交易。重训后模型文件可能因系统、依赖版本或浮点差异而变化。脚本会把差异写入 `rerun/selection/comparison.json`，并固定这次重训的模型用于第二阶段。如需完全一致，可追加 `--require-exact`。算子源码或输入列顺序变化会直接终止运行。原研究复用了部分特征缓存，完整入口从头提取特征。

## 3. Repeat the full audits · 复核重跑产物

After a full run, the following commands recheck models and daily paths without retraining.

```bash
python rerun/selection/shock_recall_v3/audit.py
python rerun/diagnostics/shock_recall_tests/audit.py
```

In the CSV files, `base` means Alpha158, `sum20` means Alpha158 with ShockRecall, and `v3_minus_base` means their paired difference. Return columns are decimal fractions. Multiply by 100 for percentage points when comparing annualized returns. The first stage calls the original non-index sample `nonmember`, the second calls it `outside0`. `outside1` was added only in stage two. The extra cost and missing-price write-off columns are separate stress scenarios.

在汇总表中，`base` 表示基线，`sum20` 表示加算子，`v3_minus_base` 表示配对差值。年化收益差乘以 100 后以百分点表示。第一阶段的 `nonmember` 即第二阶段的 `outside0`，`outside1` 是第二阶段新增样本。额外成本和缺价持仓归零是分开的压力测试。
