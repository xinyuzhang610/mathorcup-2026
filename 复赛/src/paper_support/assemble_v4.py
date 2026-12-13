"""Generate V4 study tables and figure index from the frozen result files."""
from pathlib import Path
import csv
import json
import pandas as pd

P = Path(__file__).resolve().parent
ROOT = P.parent

def profile(title, head, rows, widths, note):
    return dict(title=title, head=head, rows=rows, widths=widths, note=note)

def main():
    summary = pd.read_csv(ROOT/"results/v4_summary.csv")
    budget = pd.read_csv(ROOT/"results/v4_budget_summary.csv")
    tables = json.loads((P/"tables.json").read_text("utf-8"))
    rows = []
    for label, task, route, metric in [
        ("风格 V3 原头","style","v3_head","f1"),
        ("风格内验证择头","style","selected","f1"),
        ("风格固定条件融合","style","conditional_fusion","f1"),
        ("风险 V3 校准","risk","v3_calibrated","brier"),
        ("风险不确定度软化","risk","exchangeable_panel","brier"),
        ("四十维尺度盒","region","box","inside"),
        ("四十维相关椭球","region","energy_correlated","inside"),
        ("四十维盒与椭球交集","region","intersection","inside"),
    ]:
        reports = []
        for key in ("paired","alternate"):
            periods = []
            for rate in (0.,.7):
                x = summary.query("partition==@key and mechanism=='mcar' and rate==@rate and task==@task and route==@route").iloc[0]
                periods.append(f"{100*x.inside:.1f}% / {x.width:.3f}" if task=="region" else f"{x[metric]:.4f}")
            reports.extend(periods)
        rows.append([label,*reports])
    tables["v4_routes"] = profile("新增预测路线的同折结果",["路线","主 0%","主 70%","另 0%","另 70%"],rows,[4.2,2.8,2.8,2.8,2.8],
        "风格列为宏 F1，风险列为 Brier，区域为实际命中率与平均外包宽度（分）。")
    rows = []
    for b in (17,34,68,112):
        for route,label in [("fixed","固定顺序"),("v3_bound","方差上界"),("conditional_mi","混合积分")]:
            user = budget.query("budget==@b and route==@route").set_index("partition")
            x,y = user.loc["paired"],user.loc["alternate"]
            rows.append([str(b),label,f"{x.f1:.4f}",f"{x.mae:.4f}",f"{y.f1:.4f}",f"{y.mae:.4f}"])
    tables["v4_budgets"] = profile("相同预测器下三种测量策略",["实测数","策略","主 F1","主 MAE","另 F1","另 MAE"],rows,[2.1,3.5,2.45,2.45,2.45,2.45],
        "所有模型共用相同的初测 17 项。每一预算的字段数等于实际可观测字段数。")
    (P/"tables.json").write_text(json.dumps(tables,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    new = [
        ("v4_fusion","条件风格融合的同折比较",2),
        ("v4_risk","重复品评监督与代理风险",2),
        ("v4_region","联合区域的命中与外包宽度",2),
        ("v4_value","条件互信息选测的预算响应",2),
    ]
    (ROOT/"figures").mkdir(exist_ok=True)
    hist = ROOT/"reference/v3/figure_index.csv"
    with (ROOT/"figures/index.csv").open("w",newline="",encoding="utf-8-sig") as f:
        csv.writer(f).writerows([*csv.reader(hist.read_text("utf-8-sig").splitlines()),*new])
if __name__=="__main__":
    main()
