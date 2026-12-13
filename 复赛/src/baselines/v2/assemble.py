"""Turn final machine outputs into traceable manuscript numbers and tables."""

from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd

from analyze import f1_bootstrap
from v1src.data import PROJECT, csv_save, json_save


R=PROJECT/'results'
P=PROJECT/'paper'


def rd(name):
    return pd.read_csv(R/name)


def row(t,**fields):
    for k,v in fields.items():
        t=t.loc[t[k].eq(v)]
    if len(t)!=1:
        raise ValueError(fields)
    return t.iloc[0]


def ff(x,n=3):
    return f'{float(x):.{n}f}'


def pc(x):
    return f'{float(x):.1%}'


def ci(a,b,n=3):
    return f'[{ff(a,n)}, {ff(b,n)}]'


def report_tables():
    scores=rd('paired_metrics.csv')
    alt=rd('alternate_partition_metrics.csv')
    q1=rd('q1_mixture_envelopes.csv')
    pairs=rd('paired_differences.csv')
    interval=rd('frontier_intervals.csv')
    interval_alt=rd('frontier_alt_intervals.csv')
    svm=rd('frontier_margins.csv')
    svm_alt=rd('frontier_alt_margins.csv')
    bud=rd('measurement_budget_metrics.csv')
    assets=rd('measurement_budget_products.csv').rename(columns={'guess':'guess','style':'style'})
    T={}
    F={}
    get=lambda label,rate,mechanism='mcar':row(scores,route=label,rate=rate,mechanism=mechanism)
    for rate,key in [(0.,'ZERO'),(.7,'HEAVY')]:
        v1=get('v1_frozen',rate)
        v1e=get('v1_exploratory',rate)
        v2=get('v2_selected',rate)
        for label,a in [('V1',v1),('V1E',v1e),('V2',v2)]:
            F[label+'_'+key+'_F1']=ff(a['macro_f1'])
            F[label+'_'+key+'_MAE']=ff(a['mae'])
            F[label+'_'+key+'_BRIER']=ff(a['brier'],4)
        F['MARGIN_'+key]=ff(row(svm,technique='margin_svm',rate=rate,mechanism='mcar')['macro_f1'])
    diff=lambda metric,base:row(pairs,candidate='v2_selected',reference=base,mechanism='mcar',rate=.7,metric=metric)
    for key,k,label in [('F1','macro_f1','v1_frozen'),('F1_EXP','macro_f1','v1_exploratory'),('MAE','mae','v1_frozen'),
                        ('BRIER','brier','v1_frozen'),('BRIER_EXP','brier','v1_exploratory')]:
        d=diff(k,label)
        F['CI_'+key]=ci(d.lo95,d.hi95,4)
        F['DELTA_'+key]=ff(d.delta,4)
    v1=get('v1_frozen',.7)
    u=row(interval,technique='upper_adapt',rate=.7,mechanism='mcar')
    w=row(interval_alt,technique='upper_adapt',rate=.7,mechanism='mcar')
    m=row(svm_alt,technique='margin_svm',rate=.7,mechanism='mcar')
    F.update(V1_WIDTH=ff(v1.width),V1_COVER=pc(v1.coverage),NEW_WIDTH=ff(u.width),NEW_COVER=pc(u.coverage),
             WIDTH_GAIN=pc(1-u.width/v1.width),COVER_ALT=pc(w.coverage),MARGIN_ALT=ff(m.macro_f1))
    sv=rd('frontier_risk_sets.csv').query("mechanism=='mcar' and rate==0.7")
    F.update(DEFER=pc(sv.decision.eq('review').mean()),SET_COVER=pc(sv.covered.mean()))
    noise=json.loads((R/'q1_summary.json').read_text('utf-8'))
    F.update(FLIP_COUNT=str(noise['conditional_flip_over_0p2']),HALF_MAE=ff(noise['average_half_panel_mae']))
    alt_s=row(alt,route='v2_selected',rate=.7,mechanism='mcar')
    F.update(ALT_F1=ff(alt_s.macro_f1),ALT_MAE=ff(alt_s.mae),ALT_BRIER=ff(alt_s.brier,4),
             ALT_PRIOR=ff(row(alt,route='risk_prior',rate=.7,mechanism='mcar')['brier'],4))
    F['BLOCK_F1']=ff(get('v2_selected',.7,'by_origin')['macro_f1'])
    F['MNAR_F1']=ff(get('v2_selected',.7,'mnar_low')['macro_f1'])
    d_opt=row(bud,plan='hybrid_d_optimal',budget=68)
    d_random=row(bud,plan='random',budget=68)
    F.update(BUDGET_F1=ff(d_opt.style_macro_f1),BUDGET_RANDOM_F1=ff(d_random.style_macro_f1),
             BUDGET_MAE=ff(d_opt.mae),BUDGET_RANDOM_MAE=ff(d_random.mae))
    alternative_budget=rd('measurement_alt_budget_metrics.csv')
    F['BUDGET_ALT_F1']=ff(row(alternative_budget,plan='hybrid_d_optimal',budget=68).style_macro_f1)
    F['BUDGET_ALT_RANDOM_F1']=ff(row(alternative_budget,plan='random',budget=68).style_macro_f1)
    acq=assets[assets.budget.eq(68)]
    selected=acq[acq.plan.eq('hybrid_d_optimal')]
    random=acq[acq.plan.str.startswith('random')]
    ci0=f1_bootstrap(selected,random, np.random.default_rng(7688))
    F['BUDGET_F1_CI']=ci(ci0[0],ci0[1])
    for k,s in [('BODY','body'),('FINISH','aftertaste'),('ACETAL','acetaldehyde_mg_L')]:
        u=row(q1,field=s,outside_radius=1.)
        F[k+'_RANGE']=ci(u.effect_lo,u.effect_hi)
    cut=rd('q1_reference_style_effects.csv')
    for key,k in [('BODY','body'),('FINISH','aftertaste'),('ACETAL','acetaldehyde_mg_L')]:
        F[key+'_JOINT_UP']=ff(cut.loc[cut.field.eq(k),'primary_joint_hi'].max())
    tol=rd('population_tolerance.csv')
    F['TOL_ALT']=pc(row(tol,experiment='alternate',technique='tail_lp').coverage)
    T['reference']={'title':'表 1　未知参照组成下的效应范围',
      'head':['端点','单位','两参照范围','21 风格自由混合','同时带最大上缘'],
      'rows':[[name,unit,ci(row(q1,field=s,outside_radius=0.).effect_lo,row(q1,field=s,outside_radius=0.).effect_hi),
               ci(row(q1,field=s,outside_radius=1.).effect_lo,row(q1,field=s,outside_radius=1.).effect_hi),
               ff(cut.loc[cut.field.eq(s),'primary_joint_hi'].max()) if s in ('body','aftertaste','acetaldehyde_mg_L') else '—']
              for name,s,unit in [('酒体','body','分'),('余味','aftertaste','分'),('乙醛','acetaldehyde_mg_L','mg/L'),
                                  ('乙酸乙酯','ethyl_acetate','mg/L'),('辛酸乙酯','ethyl_octanoate','mg/L')]],
      'widths':[2.3,1.5,3.6,4.1,4.5]}
    T['core']={'title':'表 2　同酒款同遮盖的 V1 与 V2 对照',
      'head':['新增随机缺失','风格宏 F1','感官 MAE（分）','代理 Brier'],
      'rows':[[pc(rate),'/'.join(ff(get(x,rate).macro_f1) for x in ['v1_frozen','v1_exploratory','v2_selected']),
               '/'.join(ff(get(x,rate).mae) for x in ['v1_frozen','v1_exploratory','v2_selected']),
               '/'.join(ff(get(x,rate).brier,4) for x in ['v1_frozen','v1_exploratory','v2_selected'])]
              for rate in (0.,.3,.5,.7)],'widths':[2.7,4.3,4.5,4.5]}
    covrows=[['V1 对称盒',pc(v1.coverage),ff(v1.width),'固定第一轮']]
    for key,name in [('interval_symmetric','V2 对称盒'),('interval_card','V2 双侧异方差＋卡片'),
                     ('interval_gap_card','V2 父子差分闭包')]:
        val=get(key,.7)
        covrows.append([name,pc(val.coverage),ff(val.width),'首轮 V2'])
    for key,name in [('upper_static','零下界及固定上尾'),('upper_adapt','零下界及动态上尾')]:
        v=row(interval,technique=key,rate=.7,mechanism='mcar')
        covrows.append([name,pc(v.coverage),ff(v.width),'后续探索'])
    covrows.append(['动态上尾（另分区）',pc(w.coverage),ff(w.width),'同酒款重划分'])
    T['intervals']={'title':'表 4　70% 随机遮盖的 40 项联合覆盖与宽度',
      'head':['方法','联合覆盖','平均宽度（分）','证据阶段'],'rows':covrows,'widths':[5.1,3,3.7,4.2]}
    T['budget']={'title':'表 3　固定测量预算的留出结果',
      'head':['预算','随机宏 F1','联合信息宏 F1','单字段排序宏 F1','随机 / 联合 MAE'],
      'rows':[[str(j),ff(row(bud,budget=j,plan='random').style_macro_f1),
               ff(row(bud,budget=j,plan='hybrid_d_optimal').style_macro_f1),
               ff(row(bud,budget=j,plan='univariate_style').style_macro_f1),
               ff(row(bud,budget=j,plan='random').mae)+' / '+ff(row(bud,budget=j,plan='hybrid_d_optimal').mae)]
              for j in (34,68,112)],'widths':[1.5,3.2,3.7,4.0,3.6]}
    T['failures']={'title':'表 5　保留的反证与取舍',
      'head':['候选','主要失败条件','保留的启示'],
      'rows':[['重叠观察核','共同可测坐标短缺；70% 宏 F1 约 0.223','必须区分没有观察与偏离类别中心'],
              ['共测高斯判别','共享协方差和单峰中心难刻画邻近风格','精确边际化能消除填零错误，分类仍需非线性'],
              ['显式后验方差积分','核均值消融几乎相同','收益主要来自化学条件均值与监督度量'],
              ['双侧异方差和差分约束','联合尺度过大，且闭包很少收紧端点','归一化按误差波动，未必按 40 项联合长度最优'],
              ['纯母体尾部线性规划','另分区联合覆盖落到 '+F['TOL_ALT'],'尾部酒和校准量制约稳定性'],
              ['概率自动判定','重遮盖下 '+F['DEFER']+' 产品需复测','不能由边际概率误差改善推断可靠的自动告警率']],
      'widths':[3.7,5.9,6.4]}
    P.mkdir(exist_ok=True)
    json_save(P/'numbers.json',F)
    json_save(P/'tables.json',T)
    csv_save(pd.DataFrame([{'delta':d_opt.style_macro_f1-d_random.style_macro_f1,'lo95':ci0[0],'hi95':ci0[1],
                    'same_predictors':True,'budget':68}]),R/'measurement_68_paired.csv')
    print(json.dumps(F,ensure_ascii=False,indent=2))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        report_tables()

