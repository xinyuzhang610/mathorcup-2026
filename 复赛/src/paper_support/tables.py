"""All numerical manuscript tables come from published result files."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent; ROOT=P.parent; R=ROOT/"results"
tables={}
def rd(n):return pd.read_csv(R/(n+".csv"))
def fmt(v,n=3):
    if pd.isna(v):return "—"
    return f"{v:.{n}f}"
def pct(v):return fmt(0. if abs(v)<.0005 else 100*v,1)+"%"
def tab(k,title,head,rows,widths,note):
    tables[k]=dict(title=title,head=head,rows=[[str(e) for e in row] for row in rows],widths=widths,note=note)
def full():
    meta=pd.read_csv(ROOT/"inputs/evidence/feature_dictionary.csv").set_index("field_name")
    q=pd.read_csv(ROOT/"reference/v1/q1_calibrated_effects.csv").query("reference=='equal_Blond_and_Pils'").set_index("field")
    names={"acetaldehyde":"乙醛","ethyl_hexanoate":"己酸乙酯","ethyl_octanoate":"辛酸乙酯","ethyl_acetate":"乙酸乙酯",
           "isoamyl_alcohol":"异戊醇","isobutanol":"异丁醇","DMS":"二甲基硫","glycerol":"甘油"}
    rows=[]
    for n,label in names.items():
        z=q.loc[n]; unit=meta.loc[n,"unit"] if n in meta.index else ""
        rows.append([label,unit,fmt(z.mean_low),fmt(z.mean_reference),fmt(z.mean_shift),f"[{fmt(z.bootstrap_lo)}, {fmt(z.bootstrap_hi)}]"])
    tab("chem","主要化学字段的实测差异",["化合物","单位","低醇","参照","差值","重抽范围"],rows,[2.8,1.7,2,2,2,4.2],"等权 Blond 与 Pils/Lager。浓度取附件 8 校准值，范围为逐项酒款重抽的 95% 区间。")
    q=rd("q1_gaps")
    tab("gaps","风味差异与模型可重构部分",["感官端点","观测差","拟合差","正值敏感性","低醇留组 MAE"],[[v.field,*[fmt(v[k]) for k in ("observed","fitted","positive_only","target_mae")]] for _,v in q.iterrows()],[3.5,2.4,2.4,3.2,3.5],"主量尺为 0–6 分。敏感性仅改变酯、高级醇和含硫定量字段的零值处理。")
    gen=rd("generations");can=rd("candidate_metrics");front=rd("frontier_metrics")
    rows=[]
    for r in (0,.3,.5,.7):
        for n in ("V1","V1_explore","V2","V2_margin","V3"):
            v=gen.query("partition=='paired' and mechanism=='mcar' and name==@n and rate==@r").iloc[0]
            rows.append([pct(r),n,fmt(v.f1),fmt(v.mae),fmt(v.brier,4)])
    tab("generations","三代模型同折比较",["新增缺失","方案","宏 F1","感官 MAE","代理 Brier"],rows,[2.6,4,2.7,2.8,3.2],"每个场景 250 款、三轮留出。V2_margin 只更换风格输出。")
    rows=[]
    for name in ("catboost","cat_aug","ungated","neumiss","icl","icl_recover","hybrid","pfn"):
        pair=front.query("evaluated=='frontier' and mechanism=='mcar' and partition=='paired' and route==@name").set_index("rate")
        alt=front.query("evaluated=='frontier' and mechanism=='mcar' and partition=='alternate' and rate==.7 and route==@name").iloc[0]
        rows.append([name,fmt(pair.loc[0,"f1"]),fmt(pair.loc[.7,"f1"]),fmt(alt.f1),fmt(pair.loc[.7,"brier"],4)])
    tab("frontier","竞争路线的实测端点",["路线","完整 F1","70% F1","另分区 F1","70% Brier"],rows,[4,2.5,2.5,3,3],"同域 CPU 推理。表格预训练模型使用开发集选定的 48 个字段。空格表示该路线未承担的任务。")
    v=rd("paired_ci");e=rd("exploratory_ci")
    rows=[]
    for _,t in v.query("rate==.7 and reference in ['V2','V2_margin']").iterrows():
        rows.append(["内选",t.reference,t.metric,fmt(t.delta,4),f"[{fmt(t.lo,4)}, {fmt(t.hi,4)}]"])
    for _,t in e.query("partition=='paired' and ((rate==0 and model=='hybrid') or (rate==.7 and model=='calibrated'))").iterrows():
        rows.append([t.model,t.reference,t.metric,fmt(t.delta,4),f"[{fmt(t.lo,4)}, {fmt(t.hi,4)}]"])
    tab("paired","按酒款重抽的差值",["新方案","对照","指标","新减旧","95% 区间"],rows,[2.6,3.0,2.6,2.2,4.5],"完整输入列出后期融合，其余行均为 70% 随机缺失。区间条件于已训练模型和固定预测。")
    risk=rd("defects_metrics");calib=rd("calibrated_metrics")
    rows=[]
    for name in ("prior","selected","risk_pool","independent","joint_hard","joint_soft","guarded","calibrated_pool"):
        if name in ("prior","selected","risk_pool"):z=can.query("task=='risk'")
        elif name=="calibrated_pool":z=calib.query("threshold==1")
        else:z=risk.query("threshold==1")
        p=z.query("mechanism=='mcar' and rate==.7 and route==@name").set_index("partition")
        rows.append([name,fmt(p.loc["paired","brier"],4),fmt(p.loc["alternate","brier"],4),fmt(p.loc["paired","ap"]),fmt(p.loc["alternate","ap"])])
    tab("risk","五项风险并集的预测质量",["概率路线","主 Brier","另 Brier","主 AP","另 AP"],rows,[4.6,2.6,2.6,2.4,2.4],"代理阈值严格大于 1 分，发生率为 103/250。AP 是平均精确率。")
    rows=[]
    for name in ("marginal","symmetric","conditional","upper","union7","tolerance_upper","decision7"):
        v=can.query("mechanism=='mcar' and rate==.7 and task=='interval' and route==@name").set_index("partition")
        rows.append([name,fmt(v.loc["paired","width"]),pct(v.loc["paired","region"]),fmt(v.loc["alternate","width"]),pct(v.loc["alternate","region"])])
    tab("intervals","区间宽度与整酒命中",["构造","主宽度","主覆盖","另宽度","另覆盖"],rows,[4.2,2.7,2.6,2.7,2.6],"union7 是七个残差原型的 40 维并集；decision7 单独校准七个端点。覆盖按各行实际区域计算。")
    b=rd("budget_metrics")
    tab("budget","两种分区下的等预算表现",["字段数","选测策略","主 F1","另 F1","主 MAE","主 Brier"],[[str(int(v.budget)),v.plan,fmt(v.macro_f1),fmt(b.query("partition=='alternate' and budget==@v.budget and plan==@v.plan").iloc[0].macro_f1),fmt(v.mae),fmt(v.brier,4)] for _,v in b[b.partition=="paired"].iterrows()],[1.7,3.5,2.3,2.3,2.3,2.7],"每条路径按实际可见字段计数，预算 17 时自适应法与固定起始面板相同。")
    # Supplementary tables provide distinct data that cannot be read off the figures.
    d=rd("q1_products");q=d[d.low]
    tab("low8","低醇留组的逐酒核对",["编号","酒体","预测","余味","预测","最近距离"],[[int(v.beer),fmt(v.score_body),fmt(v.fit_body),fmt(v.score_aftertaste),fmt(v.fit_aftertaste),fmt(v.nearest_distance)] for _,v in q.iterrows()],[2.0,2.4,2.4,2.4,2.4,3.2],"模型用 242 款全醇酒拟合。最后一列是七个经验分位轴上的欧氏距离。")
    c=rd("q1_cv");z=c.pivot(index=["scheme","model"],columns="field",values="error")
    tab("q1cv","科学诊断模型的完整交叉验证",["验证与模型","酒体","余味","酒精感","酯味","甜味","DMS"],[[{"random":"随机","style_holdout":"整风格"}[i[0]]+"／"+{"linear":"线性","additive":"主效应","interaction":"含交互","within_style_shuffle":"风格内打乱","constant":"常数"}[i[1]],*[fmt(v[k]) for k in ("body","aftertaste","alcohol","F_esters_all","sweetness","dms")]] for i,v in z.iterrows()],[5.0,1.5,1.5,1.7,1.5,1.5,1.5],"所有数值均为 0–6 分量尺的 MAE。风格内打乱以整行化学向量为单位。")
    ex=rd("q1_external_rank")
    tab("ext","跨研究五端点及分组范围",["主端点","外部组","样本数","秩相关","重抽下限","重抽上限"],[[v.field,v.group,int(v.n),fmt(v.rho),fmt(v.lo),fmt(v.hi)] for _,v in ex.iterrows()],[3.0,2.5,2.,2.3,2.4,2.5],"外部缺失标签逐端点删除。样本重抽范围未同时校正。")
    q=rd("q1_decomposition")
    tab("parts","七组化学证据的完整分摊",["端点","化学模块","分摊（分）","95% 下限","95% 上限"],[[v.field,v.module,fmt(v.contribution),fmt(v.lo),fmt(v.hi)] for _,v in q.sort_values(["field","module"]).iterrows()],[3.4,3.9,2.6,2.5,2.6],"在固定全醇经验分位尺度下，600 次按风格酒款重抽。交互项各半分摊。")
    q=rd("styles");wide=q.pivot(index="style",columns="rate",values="recall");detail=q[q.rate==.7].set_index("style")
    tab("styles","全部风格的召回率与主误判去向",["真实风格","款数","0%","30%","50%","70%","70% 常见误判"],[[k,int(detail.loc[k,"n"]),*[fmt(v[r],2) for r in (0,.3,.5,.7)],detail.loc[k,"common_error"]] for k,v in wide.iterrows()],[3.5,1.3,1.55,1.55,1.55,1.55,3.8],"主分区三轮合并。漏判去向为本类最常见的其他风格。")
    m=rd("degradation")
    tab("degrade","各缺失条件相对完整输入的退化",["分区","机制","遮盖","宏 F1 退化","MAE 增幅","Brier 增幅"],[[v.partition,v.mechanism,pct(v.rate),pct(v.f1_relative),pct(v.mae_relative),pct(v.brier_relative)] for _,v in m.iterrows()],[2.4,3.2,2,2.7,2.5,2.4],"各指标方向统一为正数表示退化，使用各分区 V3 完整输入作分母。")
    a=rd("attributes").query("repeat<3")
    for m,cn in (("mcar","随机"),("by_origin","来源组"),("mnar_low","低值优先")):
        sub=pd.concat([a[(a.mechanism==m)&a.rate.gt(0)],a[a.rate.eq(0)]])
        agg=sub.groupby(["attribute","rate"]).apply(lambda g:pd.Series({k:np.average(g[k],weights=g.n) for k in ("mae","width","coverage")}),include_groups=False)
        rows=[]
        for k in sub.attribute.unique():
            t=agg.loc[k]; rows.append([k,*[fmt(t.loc[r,"mae"]) for r in (0,.3,.5,.7)],fmt(t.loc[.7,"width"]),pct(t.loc[.7,"coverage"])])
        tab("traits_"+m,cn+"遮盖下的四十项评分",["属性","MAE 0%","30%","50%","70%","70% 宽度","逐项命中"],rows,[3.5,1.85,1.65,1.65,1.65,2.45,2.3],"四档均报主分区逐酒加权 MAE。宽度、命中取 40 维局部残差联合盒的坐标投影。")
    q=rd("challenge_metrics");cs=rd("transfer_metrics");rows=[]
    for _,v in q.query("rate==.7").iterrows():rows.append([v.partition,v.mechanism,v.route,fmt(v.f1),fmt(v.accuracy)])
    tab("ablate","化学表示与两两判别的场景消融",["分区","缺失机制","固定分类变体","宏 F1","准确率"],rows,[2.3,3.2,4.6,2.4,2.5],"同一留出酒和 70% 遮盖。删除乙醇后仍可使用相关化学字段。")
    q=rd("budget_ci").query("reference=='v2_fixed' and metric=='f1'")
    tab("budgetci","自适应与 V2 固定顺序的同预测器差异",["分区","预算","宏 F1 差","区间下限","区间上限"],[[v.partition,int(v.budget),fmt(v.delta),fmt(v.lo),fmt(v.hi)] for _,v in q.iterrows()],[2.8,2.3,3.4,3.2,3.2],"每项覆盖 250 款。类别内按酒款重抽 700 次。")
    rows=[]
    for file in sorted((R/"paired").glob("r*_f?.json")):
        f=json.loads(file.read_text("utf-8"));rows.append([f["fold"],len(f["ids"]["fit"]),len(f["ids"]["validation"]),len(f["ids"]["calibration"]),len(f["ids"]["test"]),"/".join(f["choice"].values())])
    tab("folds","外层分区及内层选择",["折","内拟合","内验证","校准","测试","风格／评分／风险"],rows,[2,1.9,1.9,1.8,1.7,5.4],"开发集含内拟合和内验证。校准样本独立于分头选型。")
    v=rd("calibrated_metrics");rows=[]
    for _,q in v.query("mechanism=='mcar' and rate in [0,.7]").iterrows():
        rows.append([q.partition,pct(q.rate),fmt(q.threshold,1),pct(q.prevalence),fmt(q.mean_risk),fmt(q.brier,4),fmt(q.ap)])
    tab("thresholds","事件阈值与概率口径敏感性",["分区","遮盖","阈值","发生率","平均概率","Brier","AP"],rows,[2.3,1.8,1.6,2.2,2.3,2.3,2.3],"阈值单位为品评均分。不同阈值的事件集合嵌套。")
    (P/"tables.json").write_text(json.dumps(tables,ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":full()
