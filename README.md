# 2026 MathorCup 大数据挑战赛 · 赛道 A

> 第八届 MathorCup 数学应用挑战赛 — 大数据竞赛（赛道 A）参赛代码与结果。
> **队伍编号：MCB2603302**

赛题为啤酒风味建模：初赛围绕感官评分补全、关键化合物识别与风格生成迁移；复赛聚焦**低醇啤酒的风味缺口与缺测条件下的质量预测**。

## 成绩与方法摘要

### 初赛 ·《基于感官联合预测与约束分布迁移的啤酒风味分析》

| 问题 | 方法 | 关键结果 |
| --- | --- | --- |
| Q1 感官评分补全 | 嵌套折内模型选择 + 收缩凸集成，独立校准残差构建预测区间 | 三折折外宏平均 **R² = 0.2409**，等级精确一致率 **59.14%**，相差 ≤1 级 **96.20%**；CatBoost 单模型 R² = 0.2444 |
| Q2 关键化合物识别 | 秩相关 + 拓扑重叠构建化学共变网络，50 项感官各筛 3 项候选 | 60 次风格分层重采样下前三集合平均 Jaccard **0.267**；三证据融合 Jaccard 0.154（对照纯 MDI 0.194） |
| Q3 风格生成迁移 | 经验边缘 + 层次收缩高斯 Copula 生成风格条件化学谱，冻结感官模型预测画像 | 共 **258** 个任务；Pils/Lager→Tripel 稀疏 Copula 两次各有 **9/11** 款源酒获得目标距离改善 |

### 复赛 ·《低醇啤酒的风味缺口与缺测条件下的质量预测》

- 30 页终稿配套的完整可复现代码：数据处理、低醇诊断、训练、校准、检测策略、推理与数值核验
- 多版本基线对比（v1 / v2 / v3）与对照研究（budget stress、frontier、机制归因、SHAP 交互）
- 支持两种推理场景：完整输入 / 重缺测输入（缺失率可指定），输出 `style_risk.csv`、`sensory.csv` 与 `conditions.json`

## 目录结构

```
初赛/
├── solution/          # Q1-Q3 求解代码（q1.py / q2.py / q3.py 及变体）与脚本
├── data/              # 中间结果与小规模数据表
└── 资料/AMCB2603302.pdf   # 初赛论文（82 页正文 + 附录）

复赛/
├── src/               # 主研究源码 + v1/v2/v3 基线 + 论文排版与复现脚本
├── data/              # 模型就绪输入、数据字典、冻结划分、推理样例、图表输入
├── results/           # 主研究 / 历史对照 / 逐酒预测 / 图表证据 / SHA-256 清单
├── figures/           # 终稿 40 组图与绘图源码
├── models/            # 默认推理、风险校准与外折研究模型说明
└── README.md          # 复赛复现说明（环境、推理、完整复算流程）
```

## 快速开始（复赛推理）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r 复赛/requirements.txt

python 复赛/src/prepare_workspace.py --out reproduction_work
cd reproduction_work/autonomous_solution_v4
python -B predict.py reference/v3/demo/full_input.csv --out demo_default
```

详细命令见 [`复赛/README.md`](复赛/README.md)。


## 图表

![Graphical Abstract](docs/images/graphical-abstract.png)

| 位置 | 内容 |
| --- | --- |
| `docs/images/` | 网页用 PNG（300 dpi）：总览图 + 4 张结果图 |
| `docs/figures/` | 投稿用矢量图：同名 PDF / SVG |
| `工具/make_figures.py` | 一键重新生成全部图表（SciencePlots `nature` 风格 + NPG 配色） |

```bash
python 工具/make_figures.py
```

## 技术栈

- Python 3.12 + pandas / numpy / scikit-learn / CatBoost
- 统计建模：凸集成、Nested CV、Bootstrap 稳定性、高斯 Copula、秩相关网络
- 可复现性：数据与模型 SHA-256 校验、冻结折划分、数值复算脚本

## 说明

- 赛题原文与原始数据未包含在本仓库（主办方版权），复现完整训练需自行获取官方赛题与附件
- 复赛论文尚未公开（等待结果），初赛论文见 `初赛/资料/`
- 代码与结果供学习交流使用

## License

[MIT](LICENSE)