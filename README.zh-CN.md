# ShockRecall

[English](README.md) · [算子源码](shock_recall_v3/shock_recall.py) · [复现指南](REPRODUCING.md) · [MIT 许可](LICENSE)

**最近的下跌，和过去的下跌发生在同一时段吗？** ShockRecall 是一个为 [Microsoft Qlib](https://github.com/microsoft/qlib) 编写的自定义算子。它把一天拆成两个时段，分别观察从昨收盘到今开盘、从今开盘到今收盘发生的损失。

例如，一只股票每天都低开，随后涨回昨收盘价。从收盘价看，股价一直没变。算子却能识别出反复低开的现象。分数在 0 到 100 之间，越高说明近期与历史的下跌时段重合越强。分数没有预设未来涨跌方向，也无法从价格直接推断投资者的心理。

**当前是研究预览版。** 把这一列交给 LightGBM 后，平均预测排名略有改善。现有实验还不足以证明它能稳定提高预测能力或增加扣费收益。

## 不下载行情也能试

建议使用 Python 3.12 虚拟环境。macOS 上的 LightGBM 可能需要 OpenMP 运行库。

```bash
git clone https://github.com/Camus512/qlib-shock-recall.git
cd qlib-shock-recall
python -m pip install .
python demo.py
```

两只模拟股票每天都收在 100，过去每天都开在 98。最近 20 天，第一只依旧从 98 涨回 100，第二只改为从 102 跌回 100。前者延续了过去的隔夜损失，得 **25.00 分**。后者的损失转到盘中，得 **0.00 分**。分数不能解释成下跌概率。

## 在 Qlib 里使用

将 `provider_uri` 换成你的本地 Qlib 日线数据目录。开盘价与收盘价须使用相同的复权口径。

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

若已有按交易日升序对齐的 pandas 序列，可以直接 `from shock_recall import shock_recall`，然后调用 `shock_recall(close, opening)`。保留缺价日期。已有 Qlib 环境也可以直接复制[算子文件](shock_recall_v3/shock_recall.py)。

## 算法

对隔夜和盘中分别计算对数收益，下跌时取损失绝对值，上涨时损失记作零。近期取最近 20 个完整交易日，历史取此前最多 250 个交易日。历史权重每 60 个交易日减半，至少需要 150 个有效历史日。两个窗口互不重叠。

设 $R_i$ 为时段 $i$ 的近期平均损失，$H_i$ 为该时段的历史加权平均损失。$S$ 为两个时段绝对对数收益均值的历史加权平均值。分母为零时该项取零。

$$
\mathrm{ShockRecall}_t=100\sum_{i\in\{\text{隔夜},\text{盘中}\}}\frac{R_i}{R_i+S}\frac{H_i}{H_i+S}
$$

默认参数下，最早有 171 行价格才能打分，完整回看需要含当天在内的 271 行。近期缺价或历史不足时返回 `NaN`。[完整计算规则](shock_recall_v3/RUN.md)

## 实验发现

用 LightGBM 做对照实验。基线使用 Qlib 的 Alpha158，实验组只多一列 ShockRecall。2016 至 2020 年用中证 1000 训练，2021 至 2022 年[从四个候选中选定公式](shock_recall_v3/results/choice.json)。测试覆盖 2023 年 1 月 3 日至 2026 年 12 月 16 日，共 956 个有收益标签的信号日、958 个模拟交易日。当天收盘后打分，预测下一交易日收盘到再下一交易日收盘的收益。

| 样本 | 排名相关性，基线 → 加算子 | 扣费年化收益，基线 → 加算子 | 年化差与 95% 区间，百分点 |
|---|---:|---:|---:|
| 中证 1000，主检验 | 0.029855 → 0.030399 | 0.59% → 1.53% | +0.94 [−1.20, +3.24] |
| 指数外新增样本 | 0.055279 → 0.055802 | 11.51% → 11.27% | −0.24 [−4.69, +3.96] |

排名相关性（Rank IC）衡量每天的股票预测排名和后续实际收益排名有多接近。主检验提升 **0.000544**，95% 区间为 **[−0.000102, +0.001187]**。扣除辅助模型能从 Alpha158 解释的部分后，剩余相关性为 +0.00153，区间为 [−0.00712, +0.01022]。

![五组股票加入算子后的扣费年化收益变化，所有区间均跨过零](docs/intervals.svg)

- 圆点表示年化收益差，横线表示 95% 区间。前两组分别模拟五对模型后取平均，后三组先平均五个模型的预测再模拟交易。Outside 0 和 1 分别按股票代码哈希抽样，每天排除沪深 300、中证 500 和中证 1000 成分股。五组共享市场时期。
- 模拟组合目标持有 50 只，每天计划替换 5 只，次日收盘成交。买入费用 0.05%，卖出费用 0.15%。中证 1000 实验组的平均最大回撤为 **−42.48%**。按原交易路径，买卖各增加 0.10% 成本后，年化收益降至 **−3.19%**。
- 五组扣费收益差的区间都包含零。区间来自 5,000 次配对重采样，每块连续 20 个交易日，未校正多次比较，也未涵盖重新训练的不确定性。此前研究已看过部分测试期的表现。全部收益均为历史模拟。

[第一阶段预测研究](shock_recall_v3/README.md) · [第二阶段独立信息与扣费回测](shock_recall_tests/README.md) · [预测汇总](shock_recall_tests/results/ranking.csv) · [收益区间](shock_recall_tests/results/profit_intervals.csv) · [缺价敏感性](shock_recall_tests/results/sensitivity/returns.csv)

## 复现与许可

安装后执行 `make check` 可离线测试算子并核对汇总和图表。[复现指南](REPRODUCING.md) 提供两阶段完整命令。公开仓库包含源码和研究汇总，完整复现需另行取得[社区行情快照](https://github.com/chenditc/investment_data/releases/tag/2026-12-16)并重新训练模型。

本项目由 [Camus512](https://github.com/Camus512) 独立维护，采用 [MIT 许可](LICENSE)。第三方软件和行情数据沿用各自的许可与使用条款。
