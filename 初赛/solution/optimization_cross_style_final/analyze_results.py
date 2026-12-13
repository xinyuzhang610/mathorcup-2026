"""Post-selection descriptive comparison; never selects or changes endpoints."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib,itertools
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
HERE=Path(__file__).parent;SOL=HERE.parent;sys.path.insert(0,str(SOL));sys.path.insert(0,str(HERE))
import data,q3,methods

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mean(a):return float(np.mean(a)) if len(a) else None
# 读取已完成实验及折内状态，汇总端点表现和约束证据。
def main():
    root=HERE/'results';complete=json.loads((root/'complete.json').read_text());assert complete['status'] in ('complete','complete_recovered')
    manifest=json.loads((root/'job_manifest.json').read_text());protocol=json.loads((HERE/'protocol_final.json').read_text());assert manifest['q1_predict_rows']==154800
    out=HERE/'analysis';out.mkdir(parents=True,exist_ok=True);d=data.load_data();X=d['X_raw'];styles=d['styles'].astype(str);beers=d['beers'];names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);dictionary=pd.read_csv(SOL/'tables/feature_dictionary.csv').set_index('field_name');eligible=dictionary.top3_eligible.astype(str).str.lower().isin(['true','1','yes']);compounds=np.array([j for j,n in enumerate(names) if bool(eligible.loc[n])]);unknown=np.array([j for j,n in enumerate(names) if pd.isna(dictionary.loc[n,'unit']) or str(dictionary.loc[n,'unit']).strip().lower() in ('','unknown','nan')]);measure=pd.read_csv(HERE/'preflight/measurement_evidence_all_beers.csv');b=pd.read_csv(root/'style_B_audit.csv');bidx=b.set_index(['pair_source','pair_target','seed','beer','method']);states={};records=[];bottlenecks=[];source_errors=[];geometry=[];solver=[];native=[]
    for meta in manifest['jobs_detail']:
        # 逐任务关联保存的候选、折状态及事后风格审计结果。
        p=Path(meta['directory']);c=pd.read_csv(p/'candidates.csv');state_key=meta['fold_state_path']
        if state_key not in states:states[state_key]=joblib.load(state_key)
        ctx=states[state_key];source,target=meta['pair'];seed=meta['global_seed'];beer=meta['beer'];method=meta['method'];fold=meta['fold'];idx=meta['source_index'];pick=meta['best_candidate_id'];audit=bidx.loc[(source,target,seed,beer,method)];success=pick>0;f=c.iloc[pick];riskids=ctx['riskids']
        with np.load(p/'arrays.npz') as z:spectra=z['spectra'];src=z['source_filled'];raw=z['raw'];upper=z['upper']
        moved=np.abs(spectra[pick]-src);scaled=moved/ctx['scale'];changed=np.flatnonzero(moved>1e-8);evidence=measure[measure.beer.eq(beer)];source_missing=bool(evidence.source_missing.any());all_verified=bool(evidence.paired_value_transform_verified.all() and not evidence.source_4vg_floor_code.any());nonzero=(c.candidate_id>0)&c.nonzero&c.movement_pass;strict=nonzero&c.strict_proxy;strict_trust=strict&c.trust_pass;forward=nonzero&c.trust_pass&(c.distance_gain>1e-8)
        r=dict(source=source,target=target,pair=source+' -> '+target,role='sensitivity' if source=='Lambic' else ('anchor' if source=='Pils/Lager' and target=='Tripel' else 'main'),fold=fold,seed=seed,beer=beer,source_row_index=idx,method=method,best_candidate_id=pick,
            n_nonzero_candidates=int(nonzero.sum()),n_strict_candidates=int(strict.sum()),n_strict_trust_candidates=int(strict_trust.sum()),n_distance_improving_candidates=int(c.strict_trust_distance.sum()),
            has_nonzero=bool(nonzero.any()),has_strict_nonzero=bool(strict.any()),has_strict_trust_nonzero=bool(strict_trust.any()),has_target_improvement=success,
            n_candidates=600,q1_actual_rows=meta['actual_q1_predict_rows'],q1_actual_calls=meta['actual_q1_predict_calls'],exact_unique_spectra=meta['unique_exact_spectra'],runtime_seconds=meta['elapsed_seconds'],source_trust_pass=meta['source_trust_pass'],endpoint_trust_pass=bool(f.trust_pass),
            source_distance=float(c.distance.iloc[0]),endpoint_distance=float(f.distance),distance_gain=float(c.distance_gain.iloc[pick]) if success else 0.,relative_distance_gain=float(c.distance_gain.iloc[pick]/max(c.distance.iloc[0],1e-12)) if success else 0.,
            movement=float(f.movement),n_changed_fields=len(changed),n_changed_compounds=int((moved[compounds]>1e-8).sum()),n_changed_unknown_unit_fields=int((moved[unknown]>1e-8).sum()),max_scaled_change=float(scaled.max()),
            endpoint_phase=f.phase,style_b_source=float(audit.style_b_source),style_b_after=float(audit.style_b_after),style_b_gain=float(audit.style_b_gain),style_b_same_direction=bool(audit.style_b_same_direction),style_b_flip=bool(audit.style_b_flip),target_training_fit_score_percentile=float(audit.target_train_score_percentile),
            style_b_cv_balanced_mean=float(audit.style_b_cv_balanced_mean),style_b_cv_balanced_min=float(audit.style_b_cv_balanced_min),n_source_train=int(audit.n_source_train),n_target_train=int(audit.n_target_train),
            source_missing_any=meta['feature_source_is_imputed'],source_missing_defect_any=source_missing,source_missing_diacetyl=bool(evidence[evidence.field.eq('X2.3.butanedione')].source_missing.iloc[0]),source_4vg_floor=meta['source_4vg_matches_inferred_floor'],four_defects_paired_unit_transform_verified=all_verified,
            n_chemical_violation_candidates=int((c.chemical_violation_count>0).sum()),n_mean_violation_candidates=int((c.mean_violation_count>0).sum()),n_upper_violation_candidates=int((c.upper_violation_count>0).sum()),trust_rejected_candidates=int((~c.trust_pass).sum()),top_changed_fields=json.dumps([str(names[j]) for j in np.argsort(-scaled)[:5] if scaled[j]>1e-8],ensure_ascii=False))
        for cap in (1,3,5,10):r['fixed_endpoint_maxscale_le_'+str(cap)]=bool(success and scaled.max()<=cap)
        records.append(r)
        for column in [v for v in c if v.startswith(('raw_delta_','upper_delta_','chemical_delta_'))]:
            n=int(forward.sum());nviol=int((c.loc[forward,column]>1e-8).sum());bottlenecks.append(dict(source=source,target=target,seed=seed,beer=beer,method=method,risk=column,n_forward_moving_trusted=n,n_violating=nviol,violation_fraction=nviol/n if n else None,max_delta_on_forward=float(c.loc[forward,column].max()) if n else None,interpretation='finite sampled candidates, no infeasibility proof'))
        if method==protocol['methods'][0] and seed==protocol['seeds'][0]:
            for j in riskids:source_errors.append(dict(source=source,target=target,beer=beer,fold=fold,target_rating=str(targets[j]),source_observed_rating=float(d['y_raw'][idx,j]),source_predicted_rating=float(raw[0,j]),source_upper=float(upper[0,j]),absolute_error=float(abs(raw[0,j]-d['y_raw'][idx,j])),observed_below_upper=bool(d['y_raw'][idx,j]<=upper[0,j]),scope='source OOF diagnostic after endpoint freeze; no designed-beer observed outcome'))
        if method=='A_sparse_copula':
            for s in meta['proposal']['solvers']:solver.append(dict(source=source,target=target,seed=seed,beer=beer,**s,objective_type='smooth latent surrogate only, not full frozen Q1 objective',endpoint_from_solver_neighborhood=bool(pick>=513)))
        # No additional Q1 evaluations: replay native proposal geometry solely
        # to reveal shared chemical clipping and derived reconstruction effects.
        proposal_context=dict(ctx,beer=int(beer));prop,_,_=methods.proposals(method,src,proposal_context,meta['source_seed']);raw_candidate=np.vstack([src,prop]);source_z=q3._empirical_to_gaussian(src[ctx['transfer']][None,:],ctx['xref']);zr=q3._empirical_to_gaussian(raw_candidate[:,ctx['transfer']],ctx['xref']);dz=zr-ctx['params']['mu_target'];native_dist=np.sqrt(np.maximum(np.einsum('ni,ij,nj->n',dz,ctx['precision'],dz),0));ng=float(c.distance.iloc[0])-native_dist;native_forward=ng>1e-8;reversed_direction=native_forward&(c.distance_gain.to_numpy()<=1e-8)
        native_row=dict(source=source,target=target,seed=seed,beer=beer,method=method,native_target_improving=int(native_forward[1:].sum()),after_repair_target_improving=int((c.distance_gain.iloc[1:]>1e-8).sum()),native_forward_lost_after_shared_repair=int(reversed_direction[1:].sum()),selected_native_gain=float(ng[pick]),selected_after_repair_gain=float(c.distance_gain.iloc[pick]),no_Q1_calls_in_native_replay=True)
        for name,j in zip(q3.DEFECTS,ctx['chemical_indices']):native_row['native_increase_count_'+name]=int((raw_candidate[1:,j]>src[j]+1e-8).sum())
        native.append(native_row)
    frame=pd.DataFrame(records).sort_values(['source','target','seed','method','beer']);frame.to_csv(out/'per_source_results.csv',index=False);pd.DataFrame(bottlenecks).to_csv(out/'active_constraints.csv',index=False);pd.DataFrame(source_errors).to_csv(out/'source_risk_OOF_diagnostics.csv',index=False);pd.DataFrame(solver).to_csv(out/'solver_diagnostics.csv',index=False);pd.DataFrame(native).to_csv(out/'native_vs_shared_repair.csv',index=False)
    summary=[]
    # 按风格对、种子和方法汇总全部源样本及成功子集。
    for (source,target,seed,method),g in frame.groupby(['source','target','seed','method']):
        good=g[g.has_target_improvement];n=len(g);row=dict(source=source,target=target,seed=int(seed),method=method,n_sources=n,n_nonzero_sources=int(g.has_nonzero.sum()),n_strict_nonzero=int(g.has_strict_nonzero.sum()),n_strict_trust_nonzero=int(g.has_strict_trust_nonzero.sum()),n_target_improving=int(g.has_target_improvement.sum()),n_B_supported=int(g.style_b_same_direction.sum()),n_B_class_flip=int(g.style_b_flip.sum()),target_improvement_rate=float(g.has_target_improvement.mean()),B_supported_rate=float(g.style_b_same_direction.mean()),mean_gain_all_sources=float(g.distance_gain.mean()),median_gain_all_sources=float(g.distance_gain.median()),mean_relative_gain_all_sources=float(g.relative_distance_gain.mean()),mean_gain_condition_on_success=mean(good.distance_gain),mean_changed_compounds_condition_on_success=mean(good.n_changed_compounds),mean_movement_condition_on_success=mean(good.movement),max_endpoint_scaled_change=float(good.max_scaled_change.max()) if len(good) else None,mean_runtime_seconds=float(g.runtime_seconds.mean()),actual_search_Q1_rows=int(g.q1_actual_rows.sum()),source_trust_failures=int((~g.source_trust_pass).sum()),n_source_missing_diacetyl=int(g.source_missing_diacetyl.sum()),n_success_missing_diacetyl=int(good.source_missing_diacetyl.sum()),n_source_4vg_floor=int(g.source_4vg_floor.sum()),n_success_4vg_floor=int(good.source_4vg_floor.sum()),n_success_defect_all_verified=int(good.four_defects_paired_unit_transform_verified.sum()))
        for cap in (1,3,5,10):row['fixed_endpoint_maxscale_le_'+str(cap)]=int(g['fixed_endpoint_maxscale_le_'+str(cap)].sum())
        summary.append(row)
    comparison=pd.DataFrame(summary);comparison.to_csv(out/'method_comparison.csv',index=False)
    overall=[]
    for include_optional in (False,True):
        sub=frame if include_optional else frame[frame.role!='sensitivity']
        for (seed,method),g in sub.groupby(['seed','method']):
            per=g.groupby(['source','target']).agg(target_rate=('has_target_improvement','mean'),B_rate=('style_b_same_direction','mean'),gain=('distance_gain','mean'),relative_gain=('relative_distance_gain','mean'))
            overall.append(dict(scope='four_pairs_with_sensitivity' if include_optional else 'three_primary_pairs',seed=int(seed),method=method,n_pair_source_instances=len(g),n_unique_source_beers=g.beer.nunique(),n_pairs=len(per),macro_target_rate=float(per.target_rate.mean()),source_weighted_target_rate=float(g.has_target_improvement.mean()),macro_B_rate=float(per.B_rate.mean()),source_weighted_B_rate=float(g.style_b_same_direction.mean()),macro_raw_gain=float(per.gain.mean()),source_weighted_raw_gain=float(g.distance_gain.mean()),macro_relative_gain=float(per.relative_gain.mean()),source_weighted_relative_gain=float(g.relative_distance_gain.mean()),raw_distance_units='target-specific regularized Mahalanobis, relative gain supplied for comparison',caveat='reused source across target pairs; seeds repeated designs, not independent subjects'))
    pd.DataFrame(overall).to_csv(out/'macro_weighted_comparison.csv',index=False)
    consistency=[]
    # 在同一源样本上比较种子间成功集合和增益差异。
    for (source,target,method),g in frame.groupby(['source','target','method']):
        aa=g[g.seed==protocol['seeds'][0]].set_index('beer');bb=g[g.seed==protocol['seeds'][1]].set_index('beer');assert set(aa.index)==set(bb.index);sa=set(aa[aa.has_target_improvement].index);sb=set(bb[bb.has_target_improvement].index);both=sa&sb;consistency.append(dict(source=source,target=target,method=method,n_sources=len(aa),seed0_success=len(sa),seed1_success=len(sb),both_success=len(both),success_jaccard=len(both)/len(sa|sb) if sa|sb else None,classification_agreement=float((aa.has_target_improvement==bb.has_target_improvement).mean()),mean_abs_gain_difference=float(np.mean(abs(aa.distance_gain-bb.distance_gain))),seed0_all_mean_gain=float(aa.distance_gain.mean()),seed1_all_mean_gain=float(bb.distance_gain.mean()),both_B_supported=int((aa.style_b_same_direction&bb.style_b_same_direction).sum())))
    pd.DataFrame(consistency).to_csv(out/'seed_consistency.csv',index=False)
    # Training geometry once per pair/fold; all comparisons use saved fitted
    # states and these quantities never return to proposal selection.
    seen=set()
    for meta in manifest['jobs_detail']:
        key=(*meta['pair'],meta['fold'])
        if key in seen:continue
        seen.add(key);ctx=states[meta['fold_state_path']];train=ctx['train'];st=styles[ctx['tr']];pair=meta['pair'];pcs=ctx['pca'].transform(ctx['scaler'].transform(train[:,ctx['transfer']]));src=pcs[st==pair[0]];tgt=pcs[st==pair[1]];ca=LedoitWolf().fit(src).covariance_;cb=LedoitWolf().fit(tgt).covariance_;pooled=(ca+cb)/2;delta=src.mean(0)-tgt.mean(0);maha=float(delta@np.linalg.solve(pooled,delta));ld=np.linalg.slogdet(pooled)[1]-.5*(np.linalg.slogdet(ca)[1]+np.linalg.slogdet(cb)[1]);bhatt=max(.125*maha+.5*ld,0);ev,u=np.linalg.eigh(ca);sq=(u*np.sqrt(np.maximum(ev,1e-10)))@u.T;ev2=np.linalg.eigvalsh(sq@cb@sq);w2=np.sqrt(max(float(delta@delta+np.trace(ca)+np.trace(cb)-2*np.sqrt(np.maximum(ev2,0)).sum()),0));pairpc=np.vstack([src,tgt]);label=np.r_[np.zeros(len(src)),np.ones(len(tgt))];nearest=NearestNeighbors(n_neighbors=2).fit(pairpc).kneighbors(pairpc)[1][:,1];opposite=(label[nearest]!=label);overlap=.5*(opposite[:len(src)].mean()+opposite[len(src):].mean());row=dict(source=pair[0],target=pair[1],fold=meta['fold'],n_source_train=len(src),n_target_train=len(tgt),gaussian_W2_PC10=float(w2),pooled_centroid_mahalanobis=np.sqrt(max(maha,0)),gaussian_bhattacharyya_affinity=float(np.exp(-bhatt)),balanced_LOO_crossstyle_neighbor_fraction=float(overlap),interpretation='training low-dimensional distribution proxies, not independently measured probability overlap')
        for field,j in zip(q3.DEFECTS,ctx['chemical_indices']):row['target_minus_source_train_median_scaled_'+field]=float((np.median(train[st==pair[1],j])-np.median(train[st==pair[0],j]))/ctx['scale'][j])
        geometry.append(row)
    pd.DataFrame(geometry).to_csv(out/'training_style_geometry.csv',index=False)
    pd.DataFrame(source_errors).groupby(['source','target','target_rating'],as_index=False).agg(n_source=('beer','size'),source_MAE=('absolute_error','mean'),source_upper_coverage=('observed_below_upper','mean')).to_csv(out/'source_risk_OOF_summary.csv',index=False)
    freeze=pd.DataFrame([dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.glob('*.csv'))]);freeze.to_csv(out/'numeric_output_hashes.csv',index=False)
    report={'status':'computed_pending_independent_aggregate_verification','n_jobs':len(frame),'n_search_Q1_rows':int(frame.q1_actual_rows.sum()),'n_native_geometry_replays':len(native),'additional_Q1_rows_in_analysis':0,'methods':list(frame.method.unique()),'raw_subjects':int(frame.beer.nunique()),'source_style_instances_per_seed':43,'scope':'exploratory repeated original folds; no new blind test','protocol_sha256':sha(HERE/'protocol_final.json'),'analysis_code_sha256':sha(__file__),'units_caveat':'unknown-unit feature modifications remain model-coordinate changes; chemical/internal model numerical thresholds do not certify physical safety','files':freeze.path.tolist()};(out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(comparison[['source','target','seed','method','n_target_improving','n_B_supported','mean_gain_all_sources']].to_string(index=False))
if __name__=='__main__':main()
