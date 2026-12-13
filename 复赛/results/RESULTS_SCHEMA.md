# 结果字段与文件

| 文件 | 细粒度 |
|---|---|
| [v4_trials.csv](results/v4_trials.csv) | beer、repeat、fold、mechanism、rate 为场景键。加 task、route 和风险 threshold 成为唯一行键。guess 是 22 类排序后的从零编号，见 styles / schema。prob 为代理概率，event 为给定阈值的硬标签。inside 为 40 维区域实际命中，outer 为安全外包命中，width 和 span_body 单位为分。visible 是字段数，distance 是模型的邻域距离。 |
| [v4_summary.csv](results/v4_summary.csv) | 分区、场景、任务、路线汇总。风险的 Brier 和 AP 使用 1 分主阈值，风险 n 保留三个阈值的行数，所以实际主风险评价次数为 n/3。主分区 750 次和另分区 250 次均来自 250 款酒。 |
| [v4_style_complement.csv](results/v4_style_complement.csv) | 各类两预测头共同判对、各自单独命中与共同失误的次数。beers 表示该类别的独立酒数。 |
| [v4_selection.csv](results/v4_selection.csv) | 固定外折中四档缺失的内验证择头，成组或偏低场景用相同缺失率门控，validation_n 是实际内验证的酒数。 |
| [v4_panel_fragility.csv](results/v4_panel_fragility.csv) | 按酒保留品评人数、五项均分最大值、三个阈值的软事件频率和重抽偏离原标签的频率。 |
| [v4_budget_products.csv](results/v4_budget_products.csv) · [掩码](results/v4_budget_masks.npz) | 预算、路线、折及逐酒的风格预测、均值绝对误差、Brier。压缩位图以折内 test_beers 顺序存储，unpackbits 使用 225 列，行和恰为预算。 |
| [v4_deltas.csv](results/v4_deltas.csv) | route 减 ref，条件于已存预测的酒款配对区间。Brier、MAE 越低越好。 |
| [V3 Q1 逐酒与分摊](reference/v3/q1_products.csv) · [外部结果](reference/v3/q1_external_products.csv) | 此前冻结的诊断结果。外部 sample 仅能在对应研究内解释。 |

[分区](reference/v2/partitions.json) · [结果接口字典](reference/v3/schema.json) · [正式数据输入指纹](inputs/BUNDLED_SHA256.json)
