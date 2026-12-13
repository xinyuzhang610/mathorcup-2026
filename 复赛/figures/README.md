# 图表使用与复现

`final/` 为 30 页终稿的原图，共 40 组，仅提供 SVG。三张流程图另有 Draw.io 源文件。 `ledger.json` 记录终稿编号及题注。图 8 的环形分摊和图 10 的分组外部验证在 `code/figure5/`、`code/figure6/` 有独立绘图脚本；图 14 的风格误判使用 `code/earlier_adapted/f09_failure.py`。历史文件名沿用作图阶段编号。

先运行根目录指南中的工作区准备命令，再从 `autonomous_solution_v4` 运行。示例会在工作区内生成图，不修改附件内的 `final/` 图件。

```powershell
python -B paper_revision/plots.py rose
python -B paper_revision/comparison_panels.py
python -B paper_revision/selected_figures/figure5/plot_figure5.py
python -B paper_revision/selected_figures/figure6/plot_figure6.py

$env:DATA_PATH = (Resolve-Path visualization_review/source_data/f09_failure.csv).Path
$env:OUTPUT_DIR = Join-Path $PWD 'replot_f09'
python -B visualization_review/skill_runs/f09_failure/workspace/adapted_plot.py
Remove-Item Env:DATA_PATH, Env:OUTPUT_DIR
```

图表配套输入已随包交付。重建投入数据时，带官方原件的工作区可运行 `paper_revision/prepare.py`、`paper_revision/budget_stress.py` 与 `paper_revision/shap_interactions.py`。流程图可在 Draw.io 中从 `.drawio` 打开和导出。中文图件使用可显示中文的字体（如微软雅黑或 Noto CJK），字体和渲染器会影响重绘的文件指纹。

`MODEL_VIZ_MAPPING.md` 在 `code/`，记录模板出处和真实数据对应关系。模板服务流程使用 `code/earlier/requirements-modelviz.txt` 及固定上游版本。已有适配脚本和最终图件可独立使用。 [ModelViz 固定修订](https://github.com/hrdZhu/modelviz-skill/tree/cd9eac0202163706bbcef269c0c5623c79bb8eb5)



## SVG-only compact archive
This edition includes all 40 original SVG figures and excludes 80 redundant PNG/PDF exports. All drawing source, research data, predictions and models are retained. The workspace layout has been updated; the standard research preparation and numerical verification do not require the PNG/PDF copies. For the optional Word paper rebuild, export each SVG to a matching PNG in paper_final_30p/figures/ after preparing the workspace (e.g. with Inkscape: inkscape figure.svg --export-type=png --export-filename=figure.png --export-dpi=300). Alternatively, regenerate figures using the documented original drawing scripts. Re-exported PNG byte hashes may differ from the original frozen PNGs; the historical paper hash audit is not an exact-byte reproduction claim for this compact edition. The original PNG/PDF files and original archive are preserved outside this compact package.
