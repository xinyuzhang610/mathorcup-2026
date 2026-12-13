# 图 6 重绘说明

- 左图：ModelViz 09_REL_017「带有边缘分布的多组回归拟合散点图」，Git blob 4b45d7f553497989b09cf4e18a387a0d13ba9b65。沿用 4:1 主图/边缘布局、分组 sns.regplot、填充密度曲线，改为嵌套 GridSpec 以组合森林图；KDE 限制并独立归一于 [0,1]，拟合线仅在组内观测范围，添加等秩参考。颜色与论文统一，组别同时以形状编码。未展示拟合线置信带，避免与右图相关系数重抽区间混淆。
- 右图：ModelViz 09_REL_001「棒棒糖气泡图」，Git blob 1ee767f14b708e2fb892d267d217225332e12f64。适配横向分类系数布局、分组底色和零线，以原始不对称 95% 重抽区间取代棒棒糖虚线与气泡面积，增加三组并列标记。不是仓库原生森林图。
- 原始数据：本地工程 `D:/Dev/projects/mathorCup/semifinal/autonomous_solution_v4/results/q1_external_products.csv`（body 174 行）及 `q1_external_rank.csv`（15 行，保留完整精度）。前者转为全队列相对秩 `(rank-1)/173`，无并列值，保留逐酒编号与组别；并非原始量尺数值的副本。`prepare_data.py` 保存抽取结果及复算检查，`figure6_body_ranks.csv` 是实际绘图数据；`figure6_external_rank.csv` 是原始汇总数据。
- 复算 Spearman：all=0.688000227796919；BEER=0.725738275845618；NABLAB=0.40321698216435053，与原始汇总精确一致。右图酯味缺 2 个低醇标签，其余 n=174。所有点估计处于各自区间内。PNG 5200×2240，SVG/PDF 矢量输出。字体警告已消除，人工查看预览未见明显裁切和遮挡。
- 本次排版将入稿宽度设为 16.0 cm，放大图内标题、图例和坐标文字，去掉底注。
- 运行 `python prepare_data.py`（可选）再运行 `python plot_figure6.py`。依赖 numpy、pandas、matplotlib、seaborn、scipy。中文依次尝试 Noto Sans CJK SC、Microsoft YaHei 和 Noto Sans CJK JP。
- 手动读取与适配仓库原始 Python，未运行 ModelViz 全自动流水线；未改动本地项目原始数据、脚本或论文。图中为外部队列内排秩表现，不是绝对评分校准或独立低醇工艺因果证据。
