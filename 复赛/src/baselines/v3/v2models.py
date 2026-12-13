"""Observation-space inference and a kernel mean embedding for masked chemistry."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from sklearn.linear_model import Ridge

from v1src.data import RISK_THRESHOLDS
from v1src.models import masked


def clean_prob(prob):
    prob = np.maximum(np.asarray(prob, dtype=float), 1e-8)
    return prob / prob.sum(axis=1, keepdims=True)


class FactorChemistry:
    """Fold-specific D + F F' covariance with winsorized observed chemistry."""

    def __init__(self, x, rank=24):
        self.low, self.high = np.nanquantile(x, [.015, .985], axis=0)
        clipped = np.clip(x, self.low, self.high)
        self.mean = np.nanmean(clipped, axis=0)
        self.scale = np.nanstd(clipped, axis=0).clip(.05, None)
        z = np.nan_to_num(self.transform(x))
        _, values, load = np.linalg.svd(z, full_matrices=False)
        eig = values[:rank] ** 2 / max(len(x) - 1, 1)
        strength = np.sqrt(np.maximum(.92 * eig - .20, 0))
        self.factor = load[:len(strength)].T * strength
        self.noise = np.maximum(np.var(z, axis=0) - np.sum(self.factor ** 2, axis=1), .19)

    def transform(self, x):
        return (np.clip(x, self.low, self.high) - self.mean) / self.scale

    def posterior(self, x):
        """Return observed-preserving posterior means and marginal variances."""
        z = self.transform(x)
        estimates = np.nan_to_num(z)
        uncertainty = np.zeros_like(z)
        latent = np.eye(self.factor.shape[1])
        for i, row in enumerate(z):
            obs = np.isfinite(row)
            miss = ~obs
            if not miss.any():
                continue
            observed = self.factor[obs]
            solve = cho_factor(latent + (observed.T / self.noise[obs]) @ observed)
            posterior_mean = cho_solve(solve, observed.T @ (row[obs] / self.noise[obs]))
            other = self.factor[miss]
            estimates[i, miss] = other @ posterior_mean
            uncertainty[i, miss] = self.noise[miss] + (other * cho_solve(solve, other.T).T).sum(axis=1)
        return estimates, uncertainty


def scaled_class_signal(x, labels, classes):
    med = []
    for k in range(classes):
        mask = labels == k
        if mask.any():
            med.append(x[mask].mean(axis=0) * len(x[mask])/(len(x[mask])+3))
    weight = np.var(np.stack(med), axis=0)
    return np.clip(.43 + .57 * weight / max(weight.mean(), .025), .45, 3.5)


def sensory_signal(x, target):
    scale = np.std(target, axis=0).clip(.18, None)
    y = (target - target.mean(axis=0)) / scale
    score = np.mean((x.T @ y / len(x)) ** 2, axis=1)
    return np.clip(.45 + .55 * score / max(score.mean(), 1e-4), .45, 3.5)


def mean_kernel(a, b, weights, bandwidth=.8, integrate=True):
    """PSD kernel of independent-diagonal Gaussian embeddings at fixed weights."""
    xm, xv = a
    ym, yv = b
    unit = bandwidth * len(weights) / weights
    s = (xv[:, None, :] + yv[None, :, :]) / unit if integrate else 0
    diff = (xm[:, None, :] - ym[None, :, :]) ** 2 / unit
    log_k = -.5 * np.sum(np.log1p(s) + diff/(1+s), axis=2)
    if integrate:
        # Unit-length normalization in the kernel feature space.
        a_norm = -.25 * np.log1p(2*xv/unit).sum(axis=1)
        b_norm = -.25 * np.log1p(2*yv/unit).sum(axis=1)
        log_k = log_k - a_norm[:, None] - b_norm[None, :]
    return np.exp(log_k)


class KernelHead:
    def __init__(self, clouds, a, y, sample_weight, decay, integrate, bandwidth=.7):
        self.clouds, self.weights, self.integrate, self.bandwidth = clouds, a, integrate, bandwidth
        K = self.gram(clouds)
        n = len(K)
        self.offset = np.average(y, weights=sample_weight, axis=0)
        K[np.diag_indices(n)] += decay/sample_weight
        self.coef = cho_solve(cho_factor(K), y-self.offset)

    def gram(self, clouds):
        k = mean_kernel(clouds,self.clouds,self.weights,self.bandwidth,self.integrate)
        return k*.72 + mean_kernel(clouds,self.clouds,self.weights,2.9,self.integrate)*.28

    def predict(self, clouds):
        return self.offset + self.gram(clouds) @ self.coef


class ObservedGaussian:
    """Shrinkage class likelihood, with exact covariance restriction to O."""

    def __init__(self, chemistry, z, labels, classes, weights):
        self.chemistry=chemistry
        counts=np.bincount(labels,minlength=classes)
        sums=np.zeros((classes,z.shape[1]))
        np.add.at(sums,labels,z)
        self.centers=sums/(counts[:,None]+2.5)
        self.factor=chemistry.factor*.92
        self.noise=(chemistry.noise+.45)/np.sqrt(weights)
        self.prior=(counts+.5)/(len(z)+.5*classes)
        self.latent=np.eye(self.factor.shape[1])
        self.temperature=10.0

    def predict(self,x):
        z=self.chemistry.transform(x)
        out=np.empty((len(z),len(self.prior)))
        for j,r in enumerate(z):
            ok=np.isfinite(r)
            if not ok.any():
                out[j]=np.log(self.prior)
                continue
            delta=r[ok]-self.centers[:,ok]
            F=self.factor[ok]
            noise=self.noise[ok]
            v=(delta/noise)@F
            precision=cho_factor(self.latent+(F.T/noise)@F)
            q=np.sum(delta**2/noise,axis=1)-np.sum(v*cho_solve(precision,v.T).T,axis=1)
            out[j]=-.5*q/self.temperature+.42*np.log(self.prior)
        return softmax(out,axis=1)


@dataclass
class Route:
    name: str
    chemistry: FactorChemistry | None
    style: object
    sensory: object
    risk: object
    class_prior: np.ndarray
    y_mean: np.ndarray
    risk_mean: np.ndarray
    blend: float = 0.

    def predict(self, x, clouds=None, transformed=None):
        if self.name=='prior':
            return tuple(np.repeat(x0[None,:],len(x),axis=0) for x0 in
                         (self.class_prior,self.y_mean,self.risk_mean))
        if clouds is None:
            clouds=self.chemistry.posterior(x)
        if self.name=='boost':
            scores=self.style.predict_proba(x)
            p=np.zeros((len(x),len(self.class_prior)))+1e-8
            p[:,self.boost_classes]=scores
            feature=np.column_stack((clouds[0],np.log1p(clouds[1])))
            return clean_prob(p),self.sensory.predict(feature), self.risk.predict(feature).clip(.01,.99)
        else:
            if self.name=='gaussian':
                p=self.style.predict(x)
            elif self.name=='overlap':
                values=transformed if transformed is not None else self.chemistry.transform(x)
                common=np.isfinite(values[:,None,:]) & np.isfinite(self.library[None,:,:])
                delta=np.nan_to_num(values[:,None,:]-self.library[None,:,:])
                w=self.overlap_weights
                denom=np.maximum(common @ w,1e-10)
                distance=(delta**2 @ w)/denom
                sim=np.exp(-distance/.78)*(denom/w.sum())**.35
                k=self.target_codes
                p=clean_prob((sim@k)/np.sqrt(k.sum(axis=0)+2)+.035*self.class_prior)
            else:
                pred=self.style.predict(clouds)
                p=softmax(np.clip(pred,-.35,1.3)/.23+.18*np.log(self.class_prior),axis=1)
            y=self.sensory.predict(clouds)
            risk=self.risk.predict(clouds).clip(.01,.99)
        return p,y,risk


def fit_routes(x, labels, y, severity, classes, masks, names):
    prior=(np.bincount(labels,minlength=classes)+.5)/(len(x)+.5*classes)
    risk=(severity[:,None]>np.asarray(RISK_THRESHOLDS)[None,:]).astype(float)
    chem=FactorChemistry(x)
    cloud=chem.posterior(x)
    wz=scaled_class_signal(cloud[0],labels,classes)
    wy=sensory_signal(cloud[0],y)
    z_codes=np.eye(classes)[labels]
    sample_w=(prior[labels]/(1/classes))**(-.46)
    sample_w/=sample_w.mean()
    unit=np.ones(len(x))
    routes={}
    shared={}
    def heads(integrate, weighted):
        key=(integrate,weighted)
        if key not in shared:
            a=wz if weighted else np.ones(x.shape[1])
            b=wy if weighted else np.ones(x.shape[1])
            # Thresholds share a kernel and its smoother, so fit jointly.
            wr=(.65*b+.35*a)
            shared[key] = (
                KernelHead(cloud,a,z_codes,sample_w,.38,integrate),
                KernelHead(cloud,b,y,unit,.56,integrate,.90),
                KernelHead(cloud,wr,risk,unit,1.05,integrate,.95),
            )
        return shared[key]
    for name in names:
        if name=='prior':
            estimators=(None,None,None)
        elif name=='boost':
            from xgboost import XGBClassifier
            seq=[masked(x,masks[r]) for r in (0.0,.3,.5,.7)]
            aug=np.concatenate(seq)
            prob=np.tile(labels,4)
            use, coded=np.unique(prob,return_inverse=True)
            classifier=XGBClassifier(n_estimators=145,max_depth=3,learning_rate=.09,subsample=.87,
                                     colsample_bytree=.48,min_child_weight=1.8,reg_lambda=2.2,
                                     tree_method='hist',n_jobs=2,random_state=5822)
            classifier.fit(aug,coded,sample_weight=np.tile(sample_w,4))
            c=chem.posterior(aug)
            f=np.column_stack((c[0],np.log1p(c[1])))
            estimators=(classifier, Ridge(alpha=180.).fit(f,np.tile(y,(4,1))),
                        Ridge(alpha=270.).fit(f,np.tile(risk,(4,1))))
        elif name in ('gaussian','overlap'):
            _,sens,ris=heads(True,True)
            core=ObservedGaussian(chem,cloud[0],labels,classes,wz) if name=='gaussian' else None
            estimators=(core,sens,ris)
        else:
            estimators=heads(name!='mean_kernel',name!='flat_kernel')
        routes[name]=Route(name,chem,*estimators,prior,y.mean(axis=0),risk.mean(axis=0))
        if name=='boost':
            routes[name].boost_classes=use
        if name=='overlap':
            routes[name].library=chem.transform(x)
            routes[name].overlap_weights=wz
            routes[name].target_codes=z_codes
    return routes

