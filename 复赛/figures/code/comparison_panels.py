"""Replot the frozen comparisons used in the manuscript from their source tables."""
from pathlib import Path

import numpy as np
import pandas as pd

from plots import C, GRAY, INK, MOD, SEQ, grid, head, plt

HERE = Path(__file__).resolve().parent
MARKERS = ("o", "s", "^", "D", "P")
PARTITIONS = ("paired", "alternate")
PARTITION_NAMES = ("主分区", "另分区")
ROUTES = {
    "rank_factor": "秩与因子", "raw_factor": "原尺度因子", "median_only": "中位填补",
    "no_pair_shrink": "无对比收缩", "ethanol_removed": "删除乙醇", "icl": "原始 TabICL",
    "icl_recover": "结构恢复 TabICL", "hybrid": "后期融合", "cat_aug": "遮盖增强树",
    "neumiss": "NeuMiss 变体", "pfn": "TabPFN", "ungated": "去掩码门",
    "adaptive": "自适应", "v2_fixed": "V2 固定选测", "univariate": "单字段排序", "random": "随机",
    "v3_head": "V3 分类头", "selected": "折内选型", "conditional_fusion": "条件融合",
    "neighbours": "化学近邻", "multiscale": "多尺度核", "v3_calibrated": "V3 校准",
    "exchangeable_panel": "重复评分软标签", "hard_kernel": "硬标签", "uniform_soft": "固定软权重",
    "fixed": "固定顺序", "v3_bound": "V3 方差上界", "conditional_mi": "混合条件信息",
}
# Document the precise upstream designs adapted here. All actual point values come from data/.
TEMPLATES = {
    "f05_forest": (("09_REL_006",), "独立点和误差线、零点虚线；将误差线转为水平并同尺度分面。"),
    "f07_falsification": (("12_TRD_004", "09_REL_001"), "两种留出条件用同色连点；每款酒的残差用零线和棒棒糖。"),
    "f10_geometry": (("12_TRD_004", "09_REL_019"), "带标记的缺失水平曲线，与按缺失机制分行的数值热图并列。"),
    "f11_frontier": (("12_TRD_004", "08_PRD_003"), "离散缺失水平逐点比较，对两个指标各自设轴。"),
    "f12_budget": (("07_OPT_001", "12_TRD_004"), "用共用量尺和图例比较两分区的预算曲线。"),
    "f14_risk": (("09_REL_006", "08_PRD_008"), "散点保留等值线，校准分箱以线和不同形状的点呈现。"),
    "v4_fusion": (("12_TRD_004", "08_PRD_003"), "两分区用相同纵轴和同一图例比较已评估的路线。"),
    "v4_risk": (("12_TRD_004", "08_PRD_003"), "两分区用相同的 Brier 误差量尺比较。"),
    "v4_region": (("09_REL_006",), "同尺度的双分区点图以虚线标出 90% 目标；不拟合额外的线。"),
    "v4_value": (("07_OPT_001", "12_TRD_004"), "使用成功检测数作横轴，比较实测预算点。"),
}


def panels(sharex=False, sharey=False, h=4.05):
    return plt.subplots(1, 2, figsize=(9.1, h), sharex=sharex, sharey=sharey, layout="constrained")


def plot_curves(ax, data, key, field, measure, names, labels=ROUTES, color_index=None):
    scale = 100 if field == "rate" else 1
    for i, route in enumerate(names):
        rows = data.loc[data[key].eq(route)].sort_values(field).dropna(subset=[measure])
        assert not rows.empty and rows[field].is_unique, (route, field, measure)
        color = C[color_index[route] if color_index else i]
        ax.plot(rows[field] * scale, rows[measure], color=color, marker=MARKERS[i],
                markersize=5.8, markeredgecolor="white", markeredgewidth=.65,
                linewidth=1.85, linestyle="--" if i in (2, 4) else "-", label=labels[route])
    ax.set_xticks(sorted(data[field].unique() * scale))
    grid(ax)


def paired(d, tag):
    configs = {
        "f12_budget": ("plan", "budget", "macro_f1", ["adaptive", "v2_fixed", "univariate", "random"], "风格宏 F1"),
        "v4_fusion": ("route", "rate", "f1", ["v3_head", "selected", "conditional_fusion", "neighbours", "multiscale"], "风格宏 F1"),
        "v4_risk": ("route", "rate", "brier", ["v3_calibrated", "exchangeable_panel", "hard_kernel", "uniform_soft"], "Brier 误差"),
        "v4_value": ("route", "budget", "f1", ["fixed", "v3_bound", "conditional_mi"], "风格宏 F1"),
    }
    key, field, measure, routes, ylabel = configs[tag]
    fig, axs = panels(sharex=True, sharey=True, h=3.9)
    for i, (ax, partition) in enumerate(zip(axs, PARTITIONS, strict=True)):
        p = d[d.partition.eq(partition)]
        plot_curves(ax, p[p[key].isin(routes)], key, field, measure, routes)
        head(ax, "ab"[i], PARTITION_NAMES[i])
    axs[0].set_ylabel(ylabel)
    fig.supxlabel("新增随机缺失 / %" if field == "rate" else "成功测量字段数", fontsize=10)
    handles, labels = axs[0].get_legend_handles_labels()
    legend_ax = axs[0] if tag == "v4_fusion" else axs[1]
    location = "upper left" if tag == "v4_risk" else "lower left" if tag == "v4_fusion" else "lower right"
    legend_ax.legend(handles, labels, fontsize=8, loc=location)
    return fig


def forest(d):
    fig, axs = panels(sharex=True, sharey=True, h=3.75)
    keys = ["ethanol", "body_solids", "ethyl_esters", "higher_alcohols", "sulfur", "bitterness", "acid"]
    for j, (ax, field) in enumerate(zip(axs, ["body", "aftertaste"], strict=True)):
        q = d[d.field.eq(field)].set_index("module").loc[keys]
        y = np.arange(len(q))
        ax.axvline(0, color=GRAY, ls="--", lw=.85)
        ax.errorbar(q.contribution, y, xerr=[q.contribution-q.lo, q.hi-q.contribution],
                    fmt=MARKERS[j], color=C[j], capsize=3.1, elinewidth=1.7,
                    markersize=6, markeredgecolor="white", zorder=3)
        ax.set_yticks(y, MOD)
        head(ax, "ab"[j], ("酒体", "余味")[j])
        grid(ax)
    axs[0].invert_yaxis()
    fig.supxlabel("贡献及 95% 重抽区间 / 分", fontsize=10)
    return fig


def falsification(d):
    fig, (a, b) = panels()
    cv=d[d.panel.eq("cv") & d.field.eq("body")]
    names = {"linear": "线性", "additive": "非线性主效应", "interaction": "含交互",
             "within_style_shuffle": "风格内打乱"}
    for j, (key, label) in enumerate(names.items()):
        values = cv[cv.model.eq(key)].set_index("scheme").loc[["random", "style_holdout"], "error"]
        a.plot([0, 1], values, marker=MARKERS[j], markersize=6.3, color=C[j], lw=1.8, label=label)
    a.set(xticks=[0, 1], xticklabels=["随机留出", "整风格留出"], ylabel="酒体 MAE / 分")
    a.legend(loc="upper left", fontsize=8.1)
    beer = d[d.panel.eq("low")]
    assert len(beer) == 8
    for j, (field, label) in enumerate((("body", "酒体"), ("aftertaste", "余味"))):
        residual = beer["score_"+field] - beer["fit_"+field]
        x = np.arange(len(beer)) + (-.13 if j == 0 else .13)
        b.vlines(x, 0, residual, color=C[j], alpha=.42, lw=1.25)
        b.scatter(x, residual, color=C[j], s=30, marker=MARKERS[j], label=label, zorder=4)
    b.axhline(0, color=GRAY, lw=.8)
    b.set(xticks=np.arange(len(beer)), xticklabels=beer.beer.astype(int).astype(str),
          xlabel="低醇酒款编号", ylabel="观测减预测 / 分")
    b.legend(loc="lower right", fontsize=8.1)
    for ax in (a, b):
        grid(ax)
    head(a, "a", "酒体留出误差")
    head(b, "b", "八款低醇酒的留组残差")
    return fig


def geometry(d):
    fig, (a, b) = panels()
    q=d[(d.panel=="ablation") & (d.partition=="paired") & (d.mechanism=="mcar")]
    plot_curves(a, q, "route", "rate", "f1", list(ROUTES)[:5])
    a.set(xlabel="新增随机缺失 / %", ylabel="风格宏 F1")
    a.legend(fontsize=7.9)
    q=d[d.panel.ne("ablation") & d.partition.eq("paired")]
    vals=q.pivot(index="mechanism", columns="rate", values="f1").loc[["mcar","by_origin","mnar_low"]]
    vals.loc[:,0] = vals.loc["mcar",0]
    im=b.imshow(vals, aspect="auto", cmap=SEQ, vmin=.35, vmax=.46)
    for (i,j), value in np.ndenumerate(vals.to_numpy()):
        b.text(j,i,f"{value:.3f}",color="white" if value>.409 else INK,ha="center",va="center")
    b.set(xticks=range(4), xticklabels=[f"{x:.0%}" for x in vals.columns], xlabel="新增缺失率",
          yticks=range(3), yticklabels=["随机", "按来源组", "低值优先"])
    b.tick_params(length=0)
    fig.colorbar(im, ax=b, shrink=.78, label="风格宏 F1")
    head(a, "a", "固定两两分类头的消融")
    head(b, "b", "同一模型的缺失机制对照")
    return fig


def frontier(d):
    fig, axs = panels(sharex=True)
    q=d[(d.partition=="paired") & (d.mechanism=="mcar") & (d.evaluated=="frontier")]
    color_index = {"icl": 0, "icl_recover": 1, "hybrid": 2, "cat_aug": 3,
                   "neumiss": 4, "pfn": 5, "ungated": 6}
    for i, (ax, measure, routes, name, ylabel) in enumerate(zip(
        axs, ("f1", "brier"), (("icl", "icl_recover", "hybrid", "cat_aug", "neumiss"),
                               ("pfn", "cat_aug", "neumiss", "ungated")),
        ("风格分类", "代理风险"), ("风格宏 F1", "Brier 误差"), strict=True)):
        plot_curves(ax, q, "route", "rate", measure, routes, color_index=color_index)
        ax.set(xlabel="新增随机缺失 / %", ylabel=ylabel)
        ax.legend(fontsize=8.0)
        head(ax, "ab"[i], name)
    return fig


def risk(d):
    fig, (a, b) = panels(sharex=True, sharey=True)
    q=d[d.panel.eq("union")]
    a.scatter(q.independent_union, q.joint_union, s=15,color=C[0], alpha=.33, linewidth=0)
    a.set(xlabel="按边际独立合成的并集概率", ylabel="32 状态模型的并集概率")
    q=d[d.panel.eq("bins") & d.n.ge(10)]
    names={"selected":"内选风险", "risk_pool":"残差组合", "joint_soft":"状态联合", "calibrated":"独立校准"}
    for j, (route, name) in enumerate(names.items()):
        v=q[q.route.eq(route)].sort_values("risk")
        b.plot(v.risk,v.observed,marker=MARKERS[j],color=C[j],lw=1.55,label=name)
    b.set(xlabel="平均预测概率", ylabel="分箱实测发生率")
    b.legend(loc="upper left", fontsize=8)
    for ax in (a,b):
        ax.plot([0,1],[0,1],ls="--",color=GRAY,lw=.8,zorder=0)
        ax.set(xlim=(0,1),ylim=(0,1),aspect="equal")
    head(a,"a","同一组边际概率")
    head(b,"b","分箱校准")
    return fig


def region(d):
    fig, axs = panels(sharex=True, sharey=True)
    names={"box":"尺度盒", "intersection":"盒与椭球交集", "energy_correlated":"相关椭球"}
    for i,(partition, ax) in enumerate(zip(PARTITIONS, axs, strict=True)):
        q = d[d.partition.eq(partition) & np.isclose(d.rate,.7)].set_index("route")
        ax.axhline(90, ls="--", color=GRAY, lw=.85)
        for j,(route,label) in enumerate(names.items()):
            v=q.loc[route]
            ax.scatter(v.width,100*v.inside, s=53, marker=MARKERS[j], color=C[j], label=label, zorder=3)
        head(ax,"ab"[i],PARTITION_NAMES[i])
        grid(ax)
    axs[0].set_ylabel("整酒联合命中率 / %")
    axs[1].legend(loc="upper right", fontsize=8.2)
    fig.supxlabel("平均外包宽度 / 分", fontsize=10)
    return fig


def render(tag, data):
    dedicated = {"f05_forest": forest, "f07_falsification": falsification, "f10_geometry": geometry,
                 "f11_frontier": frontier, "f14_risk": risk, "v4_region": region}
    if tag in dedicated:
        return dedicated[tag](data)
    return paired(data, tag)


def main():
    for tag in TEMPLATES:
        fig = render(tag, pd.read_csv(HERE/"data"/f"{tag}.csv"))
        for extension in ("png", "pdf", "svg"):
            fig.savefig(HERE/"figures"/f"{tag}.{extension}", dpi=450, bbox_inches="tight", pad_inches=.075)
        plt.close(fig)
        print(tag, flush=True)


if __name__ == "__main__":
    main()
