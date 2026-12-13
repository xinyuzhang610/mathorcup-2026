"""Independently check source integrity, holdout arithmetic and CLI artifacts."""

from pathlib import Path
import ast
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from src.data import PROJECT, RATES, csv_save, digest, json_save, labels_export, load_data
from src.models import make_masks, masked


RESULT = PROJECT / 'results'


def independent_macro(true, pred, n_classes):
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(confusion, (true.astype(int), pred.astype(int)), 1)
    f1 = np.divide(2*confusion.diagonal(), confusion.sum(0)+confusion.sum(1), out=np.zeros(n_classes),
                   where=(confusion.sum(0)+confusion.sum(1))>0)
    return f1.mean()


def run_demo(data, output):
    demo = output / 'demo'
    demo.mkdir(exist_ok=True)
    example = data.x.iloc[:5].copy()
    family = data.meta['origin'].fillna('unknown').to_numpy()
    mask = make_masks(example.to_numpy(), family, 'mcar', 539)[.7]
    heavy = pd.DataFrame(masked(example.to_numpy(), mask), index=example.index, columns=example.columns)
    for mode, model, source, rate in [('frozen','prototype.joblib',example,0.),('exploratory','prototype_extended.joblib',heavy,.7)]:
        input_file = demo/f'{mode}_input.csv'
        csv_save(source.reset_index(), input_file)
        stage = demo / mode
        subprocess.run([sys.executable,'-B',str(PROJECT/'predict.py'),str(input_file),'--model',str(output/model),
                        '--output',str(stage),'--rate',str(rate)],check=True,cwd=PROJECT)
        a=pd.read_csv(stage/'style_and_proxy.csv')
        b=pd.read_csv(stage/'sensory_and_intervals.csv')
        np.testing.assert_allclose(a.filter(like='p_style_').sum(axis=1),1,atol=1e-5)
        assert len(a)==5 and b.shape[0]==5*40 and a['sensory_proxy_probability_gt_1'].between(0,1).all()
        assert np.all(b['joint_90_lo'] <= b['expected_mean_0_to_6'])
        assert np.all(b['joint_90_hi'] >= b['expected_mean_0_to_6'])
        assert np.all(b['marginal_90_lo'] <= b['expected_mean_0_to_6'])
        assert np.all(b['marginal_90_hi'] >= b['expected_mean_0_to_6'])


def main():
    data = load_data()
    labels_export(data, RESULT)
    schema = json.loads((RESULT/'schema.json').read_text('utf-8'))
    q1 = pd.read_csv(RESULT/'q1_sensory_and_acetaldehyde.csv')
    low=data.style.eq('Low/No alcohol')
    full=data.calibrated['ethanol..v.v.'].ge(.5) & ~low
    ref=[data.style.eq(c) & full for c in ['Blond','Pils/Lager']]
    material={'body':data.all_scores['body'],'aftertaste':data.all_scores['aftertaste'],
              'acetaldehyde_mg_L':data.calibrated['acetaldehyde']}
    for label,y in material.items():
        contrast=y.loc[low].mean()-(y.loc[ref[0]].mean()+y.loc[ref[1]].mean())/2
        stored=q1[q1['reference'].eq('equal_Blond_and_Pils') & q1['field'].eq(label)]['mean_shift'].iloc[0]
        assert abs(stored-contrast)<1e-11
    partitions = json.loads((RESULT/'q2_partitions.json').read_text('utf-8'))
    for repeat in range(3):
        counted=[]
        for split in [r for r in partitions if r['repeat']==repeat]:
            test=list(split['test_beers'])
            groups=[set(split[x]) for x in ['fit_beers','validation_beers','calibration_beers','test_beers']]
            assert set(split['dev_beers'])==groups[0]|groups[1]
            assert sum(map(len,groups))==len(set.union(*groups))==250
            assert 'published_graph' not in split['selected'].values()
            counted.extend(test)
        assert sorted(counted)==sorted(data.x.index)
    table=pd.read_csv(RESULT/'q2_by_product.csv')
    keys=['repeat','fold','mechanism','rate','method','beer']
    assert not table.duplicated(keys).any() and table['beer'].nunique()==250
    sel=table[table['method']=='selected']
    assert len(sel)==7500 and ((sel['actual_additional_missing']-sel['rate']).abs()<.004).all()
    assert sel['card_violations'].eq(0).all()
    summary=pd.read_csv(RESULT/'q2_metrics.csv').query("method=='selected'")
    max_rounded_deviation=0.
    with np.load(RESULT/'q2_predictions.npz',allow_pickle=False) as details:
        assert details['sensory_prediction'].shape==(7500,40) and details['style_probability'].shape==(7500,22)
        assert details['joint_lo'].min()>=0 and details['joint_hi'].max()<=6
        np.testing.assert_allclose(details['style_probability'].sum(axis=1),1,atol=1e-6)
        for record in summary.itertuples():
            mask=(details['mechanism']==record.mechanism)&(details['rate']==record.rate)
            truth_style=details['style_index'][mask]
            guess_style=details['style_probability'][mask].argmax(axis=1)
            raw=details['sensory_truth'][mask]
            point=details['sensory_prediction'][mask]
            f1=independent_macro(truth_style,guess_style,len(schema['style_names']))
            mae=np.abs(raw-point).mean()
            t=details['proxy_severity'][mask]>1
            brier=np.mean((t-details['proxy_calibrated'][mask,1])**2)
            np.testing.assert_allclose([record.style_macro_f1,record.sensory_mae,record.proxy_brier],[f1,mae,brier],
                                       rtol=2e-6,atol=2e-7)
            j=((raw+1e-6>=details['joint_lo'][mask]) &
               (raw-1e-6<=details['joint_hi'][mask])).all(axis=1).mean()
            max_rounded_deviation=max(max_rounded_deviation,abs(j-record.joint_coverage))
            assert abs(j-record.joint_coverage)<=1/750+1e-8
    run_demo(data,RESULT)
    q=PROJECT/'paper'
    files=[f for f in PROJECT.rglob('*.py') if not {'qa','verification'}.intersection(f.relative_to(PROJECT).parts)]
    for f in files:
        ast.parse(f.read_text(encoding='utf-8'),filename=str(f))
    ext=pd.read_csv(RESULT/'extensions_by_product.csv')
    assert len(ext)==45_000 and not ext.duplicated(keys).any()
    metadata={'official_sources_rechecked': data.provenance,'frozen_and_exploratory_cli_round_trips': True,
              'ext_saved_predictions': len(ext),'full_partition_checks': len(partitions),
              'outer_prediction_rows': len(table),'selected_prediction_rows': len(sel),
              'manuscript_data_claims_recalculated': ['Q1 three end points','10 scenarios macro F1, MAE, Brier and joint coverage'],
              'interval_float32_max_difference': max_rounded_deviation, 'python_files_parse': len(files),
              'authority': 'scientific QA at product level, not blind batch test',
              'current_paper_files': {f.name:digest(f) for f in q.glob('*.docx')},
              'current_pdf_files': {f.name:digest(f) for f in q.glob('MathorCup_A_*.pdf')}}
    json_save(RESULT/'qa.json',metadata)
    print(json.dumps(metadata,ensure_ascii=False,indent=2))


if __name__=='__main__':
    os.environ.setdefault('PYTHONUTF8','1')
    main()

