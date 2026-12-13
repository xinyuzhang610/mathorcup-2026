# MathorCup 复赛 A 赛道支撑材料

队伍编号 MCB2603302。本附件对应《低醇啤酒的风味缺口与缺测条件下的质量预测》30 页终稿。

| 路径 | 内容 |
|---|---|
| `src/` | 数据处理、低醇诊断、训练、校准、检测策略、推理和数值核验源码。包含对照模型、论文排版源码和生成复现工作区的脚本。 |
| `data/` | 250 款酒的模型输入和 40 项品评均分、公开补充数据、数据字典、冻结划分、两个推理样例及图表输入。 |
| `results/` | 主研究、历史对照及逐酒预测。包括复现示例、图表证据和文件 SHA-256 清单。 |
| `figures/` | 终稿入用的 40 组图、编号索引、绘图源码及可编辑流程图。 |
| `models/` | 默认推理、风险校准和代表外折研究的模型文件，使用说明见该目录。 |

## 环境和推理

复现环境为 Python 3.12。以下命令从解压后的附件根目录运行。PowerShell 中可使用当前 Python 3.12 创建独立环境。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python src/prepare_workspace.py --out reproduction_work
cd reproduction_work/autonomous_solution_v4
python -B predict.py reference/v3/demo/full_input.csv --out demo_default
python -B predict.py reference/v3/demo/heavy_input.csv --rate 0.7 --out demo_heavy
python -B predict_research.py reference/v3/demo/heavy_input.csv --rate 0.7 --out demo_research
```

前两条推理命令分别使用完整输入与重缺测输入，输出风格和品评代理风险 `style_risk.csv`、感官点预测与区间 `sensory.csv`、配置 `conditions.json`。第三条读取代表外折研究模型，同时输出区域成员判定参数。两个样例各含五款酒，感官表各有 200 行。预测新样本时沿用原字段名和变换尺度，未测列可省略或留空，`beer` 为可选的标识列。缺失机制与新增遮盖率由命令参数指定，用于选择对应的校准场景。

## 数据、实验和复算

附件随附模型就绪的处理数据和公开补充数据。完整训练和低醇诊断需要组委会原题与原始附件。先回到解压根目录，把 `--official` 指向含赛题 PDF 和 `附件/` 的官方 A 题目录。脚本先核查原件 SHA-256，再生成一个新的独立工作区。

```powershell
python src/prepare_workspace.py --out reproduction_full --official 'D:/path/to/official-track-A'
cd reproduction_full/autonomous_solution_v4
python -B verify_numeric.py --with-official
python -B mechanism.py
python -B research.py --fold r0_f0 --save-example
python -B research.py
python -B measure_v4.py
python -B diagnostics_v4.py
```

`verify_numeric.py` 从归档逐酒记录回算 240 行主实验指标和 24 行预算结果，并检查 144 组预算掩码、整酒区域几何和分区索引。去掉 `--with-official` 可先回算主实验指标及数学检查。完整训练与代表折重跑均会更新工作区副本的结果。默认推理权重和冻结结果留在附件原目录。

主分区和另分区均来自同一批 250 款酒。逐酒预测包含重复留出记录。风险输出对应五项感官均分任一超阈的事件；整酒联合覆盖要求四十项实测均分同时命中。竞争 TabICL、TabPFN 的归档输出可直接核查，单独复算使用 `src/optional/` 的各自依赖，模型权重根据该目录记录及 `fetch_weights.py` 获取。

## 图表和排版

`figures/ledger.json` 将图件文件名和最终编号对应起来。绘图命令见 `figures/README.md`。需要重排 Word 时，在复现工作区中安装 `paper/requirements-paper.txt`，运行 `python -B paper_final_30p/build_revision.py`，再用 Windows Microsoft Word 执行 `./paper_final_30p/render.ps1`。成稿脚本直接使用冻结图件，研究复算不依赖 Word。

[复赛赛题来源](https://m.saikr.com/contest/notice_detail/51126) · [组委会格式及提交规范](https://m.saikr.com/contest/notice_detail/49567)



## SVG-only compact archive
This edition includes all 40 original SVG figures and excludes 80 redundant PNG/PDF exports. All drawing source, research data, predictions and models are retained. The workspace layout has been updated; the standard research preparation and numerical verification do not require the PNG/PDF copies. For the optional Word paper rebuild, export each SVG to a matching PNG in paper_final_30p/figures/ after preparing the workspace (e.g. with Inkscape: inkscape figure.svg --export-type=png --export-filename=figure.png --export-dpi=300). Alternatively, regenerate figures using the documented original drawing scripts. Re-exported PNG byte hashes may differ from the original frozen PNGs; the historical paper hash audit is not an exact-byte reproduction claim for this compact edition. The original PNG/PDF files and original archive are preserved outside this compact package.
