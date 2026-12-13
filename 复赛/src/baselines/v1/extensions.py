"""Second-round exploratory endpoints, using the frozen product partitions."""

from itertools import product
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

import joblib

from src.data import EVIDENCE, PROJECT, RATES, RISK_FIELDS, RISK_THRESHOLDS, csv_save, digest, load_data, rule_project
from src.diagnosis import quantitative_effect
from src.models import MECHANISMS, conformal_cuts, fit_model, make_masks, masked, projection_risk, scale_from_train
from src.warning import PRIMARY_RISK, summary_inputs


def fit_style_decomposition(x, y, sty, graph, masks, n_classes):
    scale = 6
    counts = np.bincount(sty, minlength=n_classes)
    grand = y.mean(axis=0)
    sums = np.zeros((n_classes,y.shape[1]))
    np.add.at(sums, sty, y)
    means = (sums + scale * grand) / (counts[:, None] + scale)
    residual = y - means[sty]
    design = np.concatenate([graph.transform.transform(masked(x, masks[rate])) for rate in RATES])
    model = Ridge(alpha=85.0 * len(RATES)).fit(design, np.tile(residual, (len(RATES),1)))
    return means, model


def main():
    output = PROJECT / 'results'
    data = load_data()
    x, style, y, severity = summary_inputs(data)
    family = data.meta['origin'].fillna('unknown').to_numpy()
    n_classes = len(data.class_names)
    lookup = {int(b):i for i,b in enumerate(data.x.index)}
    partitions = json.loads((output / 'q2_partitions.json').read_text('utf-8'))
    chosen = [data.y.columns.get_loc(field) for field in RISK_FIELDS]
    outputs = []
    for partition in partitions:
        dev, cal, test = [np.array([lookup[int(b)] for b in partition[key]]) for key in (
            'dev_beers','calibration_beers','test_beers'
        )]
        seed = partition['seed']
        fit_masks = make_masks(x[dev], family, 'mcar', seed+500)
        graph, trees = [fit_model(name, x[dev], style[dev], y[dev], severity[dev], n_classes, fit_masks)
                        for name in ('graph','trees')]
        means, residual_model = fit_style_decomposition(x[dev], y[dev], style[dev], graph, fit_masks, n_classes)
        prior = graph.risk_prior[PRIMARY_RISK]
        scale = np.std(y[dev], axis=0).clip(.15,None)
        center, step, _, _ = scale_from_train(x[dev])
        masks = {m: (make_masks(x[cal], family, m, seed+70+i, center, step),
                     make_masks(x[test], family, m, seed+80+i, center, step))
                 for i, m in enumerate(MECHANISMS)}
        for mechanism, rate in product(MECHANISMS, RATES):
            if rate == 0 and mechanism != 'mcar':
                continue
            cal_masks, test_masks = masks[mechanism]
            xt, xc = masked(x[test], test_masks[rate]), masked(x[cal], cal_masks[rate])
            p_graph, y_graph, r_graph = graph.predict(xt)
            p_tree, y_tree, r_tree = trees.predict(xt)
            _, yg_cal, _ = graph.predict(xc)
            _, yt_cal, _ = trees.predict(xc)
            weight = rate
            blend = weight*p_graph + (1-weight)*p_tree
            ys = rule_project(weight*y_graph + (1-weight)*y_tree,data.rules)
            cal_ys = rule_project(weight*yg_cal + (1-weight)*yt_cal,data.rules)
            hierarchical = rule_project(blend @ means + residual_model.predict(graph.transform.transform(xt)),data.rules)
            residuals = y[cal][:, chosen]-cal_ys[:,chosen]
            # Preserve cross-defect dependence by sampling one residual vector per product.
            joint_p = projection_risk(ys[:,chosen],residuals,RISK_THRESHOLDS[PRIMARY_RISK])
            null = np.full(len(xt), prior)
            marginal, joint = conformal_cuts(y[cal], cal_ys, scale)
            methods = {
                'mask_weighted_graph_tree': (blend,ys, .5*joint_p+.5*null),
                'style_hierarchy': (blend,hierarchical, .5*joint_p+.5*null),
                'residual_empirical': (blend,ys,joint_p),
                'trees': (p_tree, rule_project(y_tree,data.rules), r_tree[:, PRIMARY_RISK]),
                'graph': (p_graph,rule_project(y_graph,data.rules), r_graph[:, PRIMARY_RISK]),
                'prior_risk': (blend,ys,null),
            }
            for name, (p, z, risk) in methods.items():
                true = severity[test] > RISK_THRESHOLDS[PRIMARY_RISK]
                measure = pd.DataFrame({'beer':data.x.index[test], 'repeat':partition['repeat'], 'fold':partition['fold'],
                               'mechanism':mechanism, 'rate':rate,'method':name,'true_style':style[test], 'style_guess':p.argmax(axis=1),
                               'classification_nll':-np.log(p[np.arange(len(test)),style[test]].clip(1e-9,1)),
                               'sensory_absolute_error':np.abs(z-y[test]).mean(axis=1),
                               'proxy_true':true, 'proxy_probability':risk,
                               'joint_coverage_blend':(np.abs(y[test]-ys) <= joint*scale).all(axis=1),
                               'marginal_coverage_blend':(np.abs(y[test]-ys) <= marginal).mean(axis=1)})
                outputs.append(measure)
    frame = pd.concat(outputs,ignore_index=True)
    csv_save(frame,output/'extensions_by_product.csv')
    metrics = []
    for (mechanism, rate, mode), part in frame.groupby(['mechanism','rate','method']):
        metrics.append({'mechanism':mechanism, 'rate':rate, 'method':mode, 'style_macro_f1':f1_score(
            part['true_style'],part['style_guess'],average='macro',zero_division=0),
            'sensory_mae':part['sensory_absolute_error'].mean(), 'proxy_brier':np.mean(
                (part['proxy_probability']-part['proxy_true'])**2),
            'proxy_ap':average_precision_score(part['proxy_true'],part['proxy_probability']),
            'marginal_coverage_blend':part['marginal_coverage_blend'].mean(),
            'joint_coverage_blend':part['joint_coverage_blend'].mean()})
    csv_save(pd.DataFrame(metrics),output/'extensions_metrics.csv')
    ci_rows = []
    rng_ci = np.random.default_rng(28413)
    frame['brier'] = (frame['proxy_probability'] - frame['proxy_true'])**2
    for (mechanism, rate), groups in frame.groupby(['mechanism','rate']):
        for field, a, b in [
            ('brier', 'mask_weighted_graph_tree', 'prior_risk'),
            ('brier', 'residual_empirical', 'prior_risk'),
            ('sensory_absolute_error', 'mask_weighted_graph_tree', 'graph'),
            ('sensory_absolute_error', 'style_hierarchy', 'mask_weighted_graph_tree'),
        ]:
            by_beer = groups.pivot_table(index='beer',columns='method',values=field)
            diff = (by_beer[a] - by_beer[b]).to_numpy()
            boot = rng_ci.choice(diff, (1500,len(diff)), replace=True).mean(axis=1)
            ci_rows.append({'mechanism':mechanism,'rate':rate,'metric':field,'candidate':a,'control':b,
                            'difference':diff.mean(),'lo95':np.quantile(boot,.025),'hi95':np.quantile(boot,.975)})
    csv_save(pd.DataFrame(ci_rows),output/'extensions_paired.csv')
    fit_extended_bundle(data, x, style, y, severity, family, output)

    tri = EVIDENCE/'followup_research_data.csv'
    if digest(tri) != 'a85129c1c7dc0e8cb5f9d9fde6b5ea2e548b8ac0852c3f6307026a874704c039':
        raise ValueError('2026 external source version changed')
    later = pd.read_csv(tri,encoding='latin1')
    rng = np.random.default_rng(240)
    results=[]
    for ref, field, strict in product(('Blond','Pilsner'),
                                      ('Body fullness','Ethyl acetate','Ethyl hexanoate','Ethyl octanoate',
                                       'Dimethyl sulfide','Glycerol','Real extract','Acetaldehyde'), (False,True)):
        subset = later['style'].eq(ref)
        if field not in later:
            continue
        low = later['low_non_alcohol'].eq('NABLAB') & (later['ABV'].lt(.5) if strict else True)
        control = later['low_non_alcohol'].eq('BEER') & later['ABV'].ge(.5)
        row = quantitative_effect(later.loc[subset & low,field], [later.loc[subset & control,field]],rng)
        results.append({'external_style':ref,'external_field':field,'strict_abv':strict, **row})
    csv_save(pd.DataFrame(results),output/'q1_followup_triangulation.csv')
    print('Exploratory follow-up completed. No frozen performance files were replaced.')


def fit_extended_bundle(data, x, style, y, severity, family, output):
    base = joblib.load(output/'prototype.joblib')
    lookup = {int(b):i for i,b in enumerate(data.x.index)}
    dev, cal = [np.array([lookup[int(b)] for b in base[name]]) for name in ('fit_beers','calibration_beers')]
    fit_masks = make_masks(x[dev], family, 'mcar', 28426)
    models = {name:fit_model(name,x[dev],style[dev],y[dev],severity[dev],len(data.class_names),fit_masks)
              for name in ('graph','trees')}
    chosen = [data.y.columns.get_loc(f) for f in RISK_FIELDS]
    center, step, _, _ = scale_from_train(x[dev])
    calibration = {}
    for i, mechanism in enumerate(MECHANISMS):
        cal_masks = make_masks(x[cal], family, mechanism, 28473+i, center, step)
        for rate in RATES:
            xb = masked(x[cal],cal_masks[rate])
            yg = models['graph'].predict(xb)[1]
            yt = models['trees'].predict(xb)[1]
            point = rule_project(rate*yg+(1-rate)*yt,data.rules)
            calibration[(mechanism,rate)] = (conformal_cuts(y[cal],point,base['scales']),
                                              y[cal][:,chosen]-point[:,chosen])
    base['models'] = models
    base['calibration'] = calibration
    base['extended'] = True
    base['proxy_prior'] = models['graph'].risk_prior
    base['risk_component_indices'] = chosen
    base['choices'] = {'style':'graph/trees weighted by scenario rate','sensory':'graph/trees plus card projection',
                       'proxy':'paired panel-residual distribution shrunk toward prior'}
    joblib.dump(base,output/'prototype_extended.joblib',compress=3)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()

