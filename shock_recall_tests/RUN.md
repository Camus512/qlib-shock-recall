# 第二阶段复现说明

请从[仓库根目录的复现指南](../REPRODUCING.md)开始。第二阶段需要第一阶段重新训练的模型。公开仓库只附汇总表，下文中的逐日文件由脚本生成。

## 文件索引

- [plan.json](plan.json) 是主检验设计。[hashes.json](hashes.json) 记录模型和算子的文件指纹。core.py 只用当天和之前的行情构造模型输入。每一个信号日都留在回测面板中。排名评估才检查未来收益标签是否可用。
- residual.py 训练两个只看 Alpha158 的辅助模型，输出分数和收益的剩余部分。prediction.py 保持模型不变做两种打乱检验。scores 表按模型分别输出 IC 和 Rank IC。只有 residual 表额外要求 v3 分数非空。
- 交易组 base 为 Alpha158，sum20 为 Alpha158 加 v3。末尾 0 至 4 为种子，avg 表示先把五个模型的预测取平均再交易。csi1000 和 outside1 各有 10 条路径，csi300、csi500 和 outside0 各有 2 条路径。两套换仓规则共 52 条路径。逐日 portfolio 表中的 return 为日毛收益，cost 为费用，net 为两者之差，stressed 为加计成本后的估算。收益和回撤在 CSV 中均为小数形式。
- results 为原定交易规则，results/sensitivity 为发现长期缺价持仓阻碍换仓后追加的敏感性检验。returns 表是每组均值，runs 是逐次记录，yearly 是分年累计收益。profit_intervals 的 v3_minus_base 为配对差值。annual_low 和 annual_high 是年化差的区间，daily_low 和 daily_high 是日均收益差的区间。
- 手续费、固定比例的额外摩擦和末日缺价持仓归零是不同假设。gross 为同路径加回费用，stress 为额外成本情景，writeoff 为单独将缺价持仓期末价值置零。两个压力情景没有叠加，均不改变已模拟的成交和股数。
