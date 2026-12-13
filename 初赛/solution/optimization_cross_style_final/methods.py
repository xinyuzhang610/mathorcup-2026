"""Three fixed candidate-generators: pure numerical proposals, never Q1 calls."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import qmc
import q3
from q3_feasible_design import _generate_candidates

METHODS=('A_sparse_copula','B_conditional_ot','C_legacy_sparse')

# 只保留允许调整的坐标，再归一化方向。
def _norm_direction(v,mask):
 v=np.asarray(v,float).copy();v[~mask]=0.;n=np.linalg.norm(v)
 return v/n if n>1e-10 else np.zeros_like(v)

# 以源样本为锚点映射回原始坐标，避免不变坐标产生插值漂移。
def _latent_to_raw(z,source,ctx,z_source,allowed):
 # Empirical rank/quantile transforms do not form an exact inverse for ties.
 # Restore unchanged latent coordinates exactly to the source rather than
 # introducing interpolation drift into fields the proposal did not move.
 out=np.repeat(source[None,:],len(z),axis=0);raw=q3._gaussian_to_empirical(z,ctx['xref']);raw_source=q3._gaussian_to_empirical(z_source[None,:],ctx['xref'])[0];changed=(np.abs(z-z_source[None,:])>1e-12)&allowed[None,:]
 for k,j in enumerate(ctx['transfer']):out[changed[:,k],j]=source[j]+raw[changed[:,k],k]-raw_source[k]
 return out

# 生成固定数量的候选，源样本锚点由评估器单独加入。
def proposals(method,source,ctx,seed):
 """Return 599 proposals; source anchor is scored separately as candidate 0."""
 rng=np.random.default_rng(seed);zf=q3._empirical_to_gaussian(source[ctx['transfer']][None,:],ctx['xref'])[0];p=ctx['params'];ot=p['mu_target']+(zf-p['mu_source'])@p['transport'].T;mask=ctx['transfer_free'];diag={'method':method,'seed':int(seed)}
 if method=='C_legacy_sparse':
  sparse,info=q3._sparse_latent_optimize(zf[None,:],ot[None,:],p['cov_target'],l1=q3.TRANSFER_L1,target_weight=q3.TRANSFER_TARGET_WEIGHT,iterations=q3.TRANSFER_ITERATIONS)
  rawot=source.copy();rawot[ctx['transfer']]=q3._gaussian_to_empirical(ot[None,:],ctx['xref'])[0];rawsp=source.copy();rawsp[ctx['transfer']]=q3._gaussian_to_empirical(sparse,ctx['xref'])[0];rawmean=q3._sparse_mean_transfer(source[None,:],ctx['target_train'])[0];rawmean[ctx['internal']]=source[ctx['internal']];directions=np.array([rawot-source,rawsp-source,rawmean-source]);arr,metadata=_generate_candidates(source,directions,np.flatnonzero(ctx['free']),rng,599,int(ctx['beer']));diag['legacy_sparse_optimizer']=info
  return arr,metadata,diag
 if method=='A_sparse_copula':
  # Explicit sparse, source-specific coordinate support derived only from
  # the held-out source features and the training target median.
  raw_importance=np.abs((np.median(ctx['target_train'],axis=0)-source)/ctx['scale']);raw_importance[~ctx['free']]=-np.inf
  support=np.argsort(-raw_importance,kind='stable')[:min(64,int(ctx['free'].sum()))];sparse_mask=np.isin(ctx['transfer'],support)&ctx['transfer_free'];mask=sparse_mask
  # Fixed fold-local subspace; SLSQP sees only smooth latent objective.
  candidates=[ot-zf,p['mu_target']-zf];cov=p['cov_target'];eig,vec=np.linalg.eigh((cov+cov.T)/2)
  for i in np.argsort(eig)[-6:][::-1]:candidates.append(vec[:,i]*np.sqrt(max(float(eig[i]),1e-8)))
  basis=[]
  for direction in candidates:
   v=_norm_direction(direction,mask)
   for b in basis:v-=np.dot(v,b)*b
   n=np.linalg.norm(v)
   if n>1e-8:basis.append(v/n)
  if not basis:raise ValueError('no free latent basis')
  B=np.asarray(basis)*3.;Q=q3._matrix_power_spd(cov,-1.);delta=zf-p['mu_target']
  def objective(a):
   step=a@B;r=delta+step;return float(r@Q@r/max(len(r),1)+.02*np.sum(np.sqrt(step*step+1e-6))+.02*np.dot(step,step)+.01*np.sum(step*step/(step*step+.1**2)))
  bounds=[(-1.5,1.5)]*len(B);opts=[minimize(objective,np.zeros(len(B)),method=m,bounds=bounds,options=options) for m,options in [('SLSQP',{'maxiter':150,'ftol':1e-9}),('Powell',{'maxiter':150,'ftol':1e-9})]];eligible=[o for o in opts if np.isfinite(o.x).all() and np.isfinite(o.fun)];center=np.clip(min(eligible,key=lambda o:o.fun).x if eligible else np.zeros(len(B)),-1.5,1.5)
  u=qmc.Sobol(d=len(B),scramble=True,seed=seed).random_base2(9);v=3*u-1.5;local=np.clip(center+rng.normal(0,.3,size=(87,len(B))),-1.5,1.5);alpha=np.vstack([v,local]);step=alpha@B;step[np.abs(step)<.05]=0.;z=zf+step;z[:,~mask]=zf[~mask];diag.update({'solvers':[{'method':m,'success':bool(o.success),'status':int(o.status),'message':str(o.message),'nfev':int(o.nfev),'objective':float(o.fun)} for m,o in zip(['SLSQP','Powell'],opts)],'basis_dimensions':len(B),'sparse_support_count':len(support),'sparse_support_indices':support.tolist(),'selection_uses':'fold target median, fold robust scale, held-out source input only','optimizer_q1_evaluations':0,'l0_tau':.1,'l0_weight':.01,'l1_weight':.02,'magnitude_weight':.02,'latent_hard_threshold':.05,'inverse_mapping':'source anchored empirical quantile delta, not exact pushforward'})
  return _latent_to_raw(z,source,ctx,zf,mask),[{'phase':'sobol512' if k<512 else 'slsqp_local87','coefficients_json':str(alpha[k].tolist())} for k in range(599)],diag
 if method=='B_conditional_ot':
  # Conditional Gaussian under target covariance, conditioning fixed coordinates.
  cov=(p['cov_target']+p['cov_target'].T)/2;fixed0=np.flatnonzero(~mask);chem=np.flatnonzero(np.isin(ctx['transfer'],ctx['chemical_indices']));active=chem[(ot[chem]>zf[chem])&mask[chem]];fixed=np.union1d(fixed0,active);u=np.setdiff1d(np.flatnonzero(mask),active);mu=p['mu_target'];eigen=np.linalg.eigvalsh(cov)
  if eigen.min()<=0:raise ValueError('target covariance not SPD')
  if not len(u):raise ValueError('no free conditional coordinates')
  if len(fixed):
   ff=cov[np.ix_(fixed,fixed)];ff_eigen=np.linalg.eigvalsh((ff+ff.T)/2);ff_min=float(ff_eigen.min());ff_condition=float(ff_eigen.max()/ff_eigen.min());uf=cov[np.ix_(u,fixed)];L=np.linalg.cholesky(ff);solve=lambda b:np.linalg.solve(L.T,np.linalg.solve(L,b));cm=mu[u]+uf@solve(zf[fixed]-mu[fixed]);cc=cov[np.ix_(u,u)]-uf@solve(uf.T);adjusted_ot=zf.copy();adjusted_ot[u]=ot[u]+uf@solve(zf[fixed]-ot[fixed])
  else:cm=mu[u];cc=cov[np.ix_(u,u)];ff_min=None;ff_condition=None;adjusted_ot=ot.copy()
  cc=(cc+cc.T)/2;vals,V=np.linalg.eigh(cc);min_before=float(vals.min());vals=np.maximum(vals,1e-7);
  if not np.isfinite(cm).all() or not np.isfinite(vals).all():raise ValueError('nonfinite conditional Gaussian')
  Q=(V*(1/vals))@V.T;anchors=[]
  for lam in [.25,1.,4.]:
   cond=np.linalg.solve(np.eye(len(u))+lam*Q,zf[u]+lam*(Q@cm));v=zf.copy();v[u]=cond;anchors.append(v)
  # Include bounded continuous OT/conditional mixtures and conditional modes.
  sob=qmc.Sobol(d=5,scramble=True,seed=seed).random_base2(9);extra=rng.random((87,5));U=np.vstack([sob,extra]);alpha=U[:,0];beta=U[:,1];k=np.minimum((3*U[:,2]).astype(int),2);z=np.repeat(zf[None,:],599,axis=0)
  for i in range(599):z[i,u]=zf[u]+alpha[i]*((1-beta[i])*(adjusted_ot[u]-zf[u])+beta[i]*(anchors[k[i]][u]-zf[u]))
  diag.update({'active_chemical_transfer_indices':active.tolist(),'active_chemical_feature_indices':ctx['transfer'][active].tolist(),'source_anchored_ot_conditioning':True,'inverse_mapping':'source anchored empirical quantile delta, not exact pushforward'})
  diag.update({'target_cov_min_eigenvalue':float(eigen.min()),'conditional_cov_min_eigenvalue_before_floor':min_before,'conditional_cov_eigen_floor':1e-7,'conditional_cov_min_eigenvalue_after_floor':float(vals.min()),'fixed_block_min_eigenvalue':ff_min,'fixed_block_condition_number':ff_condition,'sobol_generated_dimensions':5,'sobol_used_dimensions':3,'fixed_latent_count':len(fixed),'conditional_constraints_source':'source input; training covariance only','slsqp_q1_evaluations':0})
  return _latent_to_raw(z,source,ctx,zf,mask),[{'phase':'conditional_sobol512' if i<512 else 'conditional_random87','ot_fraction':float(1-beta[i]),'step':float(alpha[i]),'lambda_index':int(k[i])} for i in range(599)],diag
 raise ValueError(method)
