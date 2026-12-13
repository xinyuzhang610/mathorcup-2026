# -*- coding: utf-8 -*-
"""生成数模项目论文级图表：docs/images 放网页用 PNG，docs/figures 放 PDF/SVG 矢量，
并生成一张 Graphical Abstract 总览图。

风格：SciencePlots 官方 science + nature + no-latex（存放在 .figdeps/styles/）
配色：NPG（Nature Publishing Group）色板
"""
import os
import sys
import warnings

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STY = os.path.join(ROOT, '.figdeps', 'styles')
IMG = os.path.join(ROOT, 'docs', 'images')
FIG = os.path.join(ROOT, 'docs', 'figures')
os.makedirs(IMG, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

for f in [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\times.ttf']:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)

plt.style.use([
    os.path.join(STY, 'science.mplstyle'),
    os.path.join(STY, 'nature.mplstyle'),
    os.path.join(STY, 'no-latex.mplstyle'),
])
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'Arial', 'DejaVu Sans'],
    'font.serif': ['Times New Roman', 'SimSun'],
    'axes.titlesize': 9.5,
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.8,
    'axes.unicode_minus': False,
    'axes.grid': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})
NPG = ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2', '#DC0000', '#B09C85']
BLUE, RED, TEAL = NPG[3], NPG[0], NPG[2]
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=NPG)


def panel(ax, label):
    ax.text(0.005, 1.03, label, transform=ax.transAxes, fontsize=9.5, fontweight='bold',
            va='bottom', ha='left', color='#111827')


def save(fig, name):
    """同时输出网页 PNG 与论文矢量 PDF/SVG"""
    fig.savefig(os.path.join(IMG, name + '.png'), bbox_inches='tight', pad_inches=0.04)
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight', pad_inches=0.04)
    fig.savefig(os.path.join(FIG, name + '.svg'), bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print('   ', name, '(png + pdf + svg)')


# ---------------- 图 1：Q1 点线双面板 ----------------
df = pd.read_csv(os.path.join(ROOT, '初赛/solution/tables/q1_fold_metrics.csv'))
g = df.groupby('model').agg(r2=('r2_macro', 'mean'), acc=('grade_accuracy', 'mean'))
g = g[g['r2'] > 0].sort_values('r2').tail(6)
models = list(g.index)
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.0))
for ax, col, color, title, xlim in [
        (axes[0], 'r2', BLUE, '宏平均 R²', (0, 0.30)),
        (axes[1], 'acc', RED, '等级精确一致率', (0.40, 0.62))]:
    y = np.arange(len(g))
    vals = g[col].values
    ax.hlines(y, 0 if col == 'r2' else 0.40, vals, color='#d1d5db', linewidth=1.0, zorder=1)
    ax.scatter(vals, y, s=24, color=color, zorder=3, linewidths=0)
    for yi, v in zip(y, vals):
        ax.annotate('%.3f' % v, (v, yi), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=6.8, color='#374151')
    ax.set_xlim(*xlim)
    ax.set_title(title, pad=10)
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.set_ylim(-0.6, len(g) - 0.4)
    ax.set_xlabel('三折折外均值' if col == 'r2' else '三折均值')
panel(axes[0], 'a')
panel(axes[1], 'b')
fig.suptitle('初赛 Q1：表现最好的 6 个模型（三折平均）', fontsize=10, y=1.04)
save(fig, 'q1-models')

# ---------------- 图 2：Q2 稳定性 ----------------
df2 = pd.read_csv(os.path.join(ROOT, '初赛/solution/tables/q2/q2_bootstrap_jaccard_by_target.csv'))
med = df2['mean_top3_jaccard'].median()
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.hist(df2['mean_top3_jaccard'], bins=18, color=TEAL, edgecolor='white', linewidth=.5)
ax.axvline(med, color=BLUE, linestyle='--', linewidth=1.0)
ax.annotate('中位数 %.3f' % med, (med, ax.get_ylim()[1] * 0.9), xytext=(6, 0),
            textcoords='offset points', fontsize=7.2, color=BLUE)
ax.set_xlabel('重采样下前三候选集合的 Jaccard 均值')
ax.set_ylabel('感官属性数量')
ax.set_title('初赛 Q2：候选集合在 100 次重采样下的稳定性（n=50 项）', pad=10)
panel(ax, 'c')
save(fig, 'q2-stability')

# ---------------- 图 3：Q3 权衡 ----------------
df3 = pd.read_csv(os.path.join(ROOT, '初赛/solution/artifacts/q3_migration_sensitivity.csv'))
fig, ax = plt.subplots(figsize=(6.2, 3.1))
sc = ax.scatter(df3['movement_l1'], df3['anchor_rmse'], c=df3['changed_fraction'],
                cmap='cividis', s=11, linewidths=0)
cb = fig.colorbar(sc, ax=ax, pad=.02, fraction=.045)
cb.set_label('改动比例', fontsize=7.5)
cb.ax.tick_params(labelsize=6.5)
cb.outline.set_linewidth(.4)
ax.set_xlabel('移动量 L1')
ax.set_ylabel('锚点 RMSE')
ax.set_title('初赛 Q3：迁移强度与锚点保持的权衡', pad=10)
panel(ax, 'd')
save(fig, 'q3-tradeoff')

# ---------------- 图 4：复赛预算-F1 ----------------
df4 = pd.read_csv(os.path.join(ROOT, '复赛/results/main/v4_budget_summary.csv'))
part = df4['partition'].iloc[0]
df4 = df4[df4['partition'] == part]
short = {'conditional_mi': 'cond-MI', 'v3_bound': 'v3-bound', 'fixed': 'fixed'}
fig, ax = plt.subplots(figsize=(7.2, 3.0))
for i, (route, sub) in enumerate(df4.groupby('route')):
    sub = sub.sort_values('budget')
    c = NPG[i % len(NPG)]
    ax.plot(sub['budget'], sub['f1'], marker='o', markersize=2.6, linewidth=1.0, color=c)
    ax.annotate(short.get(route, route), (sub['budget'].iloc[-1], sub['f1'].iloc[-1]),
                xytext=(5, 0), textcoords='offset points', va='center', fontsize=6.6, color=c)
ax.set_xlabel('检测预算')
ax.set_ylabel('F1')
ax.set_title('复赛：检测预算与风险识别 F1（仅 %s 划分）' % part, pad=10)
ax.margins(x=0.22)
panel(ax, 'e')
save(fig, 'final-budget')


# ---------------- Graphical Abstract ----------------
def card(ax, x, y, w, h, title, lines, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2',
                                linewidth=0.9, edgecolor=edge, facecolor='white'))
    ax.text(x + w / 2, y + h - 2.0, title, ha='center', va='top', fontsize=6.4,
            fontweight='bold', color='#111827')
    ax.text(x + w / 2, y + h - 6.2, '\n'.join(lines), ha='center', va='top', fontsize=5.3,
            color='#4b5563', linespacing=1.75)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=7,
                                 linewidth=0.9, color='#9aa3af', shrinkA=0, shrinkB=0))


fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.set_xlim(0, 100)
ax.set_ylim(0, 54)
ax.axis('off')

ax.text(50, 52.3, '啤酒风味的可解释建模：从感官补全到低醇设计',
        ha='center', va='center', fontsize=10, fontweight='bold', color='#111827')
ax.text(50, 48.9, '2026 MathorCup 大数据挑战赛 · 赛道 A · 队伍 MCB2603302',
        ha='center', va='center', fontsize=6.2, color='#6b7280')

# 初赛
ax.text(2, 44.6, '初赛 · 感官联合预测与约束分布迁移', fontsize=6.6, fontweight='bold', color=BLUE)
ax.plot([2, 98], [43.4, 43.4], color='#e5e7eb', linewidth=0.7)
card(ax, 2, 28.0, 28, 14.0, 'Q1 感官评分补全',
     ['250 款酒 × 231 化学字段 × 50 项感官', '嵌套折内选择 + 收缩凸集成',
      'R² 0.241 · 等级一致 59.1% · ±1 级 96.2%'], BLUE)
card(ax, 36, 28.0, 28, 14.0, 'Q2 关键化合物识别',
     ['秩相关 + 拓扑重叠化学共变网络', '217 化合物 → 50 感官各 3 候选',
      '重采样 Jaccard 中位 0.267'], TEAL)
card(ax, 70, 28.0, 28, 14.0, 'Q3 风格生成与迁移',
     ['经验边缘 + 层次收缩高斯 Copula', '冻结感官模型预测画像',
      '258 任务 · 9/11 源酒改善'], NPG[1])
arrow(ax, 30.6, 35.0, 35.4, 35.0)
arrow(ax, 64.6, 35.0, 69.4, 35.0)

# 复赛
ax.text(2, 24.0, '复赛 · 低醇啤酒的风味缺口与缺测条件预测', fontsize=6.6, fontweight='bold', color=RED)
ax.plot([2, 98], [22.8, 22.8], color='#e5e7eb', linewidth=0.7)
card(ax, 2, 7.2, 28, 14.0, '低醇风味缺口诊断',
     ['与全醇同类风格逐项对比', '定位缺失感官维度 + 化学证据',
      '输出缺口清单'], RED)
card(ax, 36, 7.2, 28, 14.0, '缺测条件质量预测',
     ['完整输入 / 重缺测两种场景', '风格与品评代理风险 + 区间',
      '输出 style_risk / sensory'], NPG[5])
card(ax, 70, 7.2, 28, 14.0, '预算与风险权衡',
     ['多版本基线 v1–v3 + 检测策略', '预算越大 F1 越高（约 0.41→0.45）',
      'SHA-256 校验可复现'], NPG[7])
arrow(ax, 30.6, 14.2, 35.4, 14.2)
arrow(ax, 64.6, 14.2, 69.4, 14.2)

ax.text(50, 2.4, 'SciencePlots (nature) · NPG 配色 · 全部结果可复现',
        ha='center', va='center', fontsize=5.6, color='#9aa3af')

save(fig, 'graphical-abstract')
print('\n全部完成：docs/images/*.png 用于网页；docs/figures/*.pdf|svg 用于投稿')
