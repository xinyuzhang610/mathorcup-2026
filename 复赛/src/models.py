"""Fold-only supervised chemical geometry, pairwise evidence and predictive residual atoms."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtri, softmax, expit
from scipy.spatial.distance import cdist
from sklearn.svm import SVC

from common import THRESH, rule_project
from v2models import FactorChemistry


class RankChemistry:
    """A training empirical copula and a low-rank Gaussian conditional representation."""
    def __init__(self, x):
        self.grid = []
        for col in x.T:
            v, n = np.unique(col[np.isfinite(col)], return_counts=True)
            if len(v) == 0:
                v, n = np.array([0.]),np.array([1])
            self.grid.append((v, ndtri(np.clip((np.cumsum(n)-.5*n)/n.sum(), .006, .994))))
        self.factor = FactorChemistry(self.ranks(x),rank=28)

    def ranks(self,x):
        return np.column_stack([np.interp(col, knots, z) for col,(knots,z) in zip(x.T,self.grid,strict=True)])

    def encode(self,x):
        return self.factor.posterior(self.ranks(x))[0]


def radial(x, y, w, scale):
    v = np.sqrt(w/w.sum())
    return np.exp(-cdist(x*v,y*v,"sqeuclidean")/(2*scale))


def weighted_quantile(atoms, weight, tau):
    """Return per-output empirical inverse CDF for several queries sharing residual atoms."""
    order=np.argsort(atoms,axis=0)
    sorted_atoms=np.take_along_axis(atoms,order,axis=0)
    answer=np.empty((len(weight),atoms.shape[1]))
    for j in range(atoms.shape[1]):
        c=np.cumsum(weight[:,order[:,j]],axis=1)
        k=(c<tau).sum(axis=1).clip(max=len(atoms)-1)
        answer[:,j]=sorted_atoms[k,j]
    return answer


class DecisionLaw:
    def __init__(self, x, y, labels, soft_events, groups, risk_idx, rules, seed, chemistry=None):
        self.chem = RankChemistry(x) if chemistry is None else chemistry
        self.train = z = self.chem.encode(x)
        self.groups = np.asarray(groups)
        self.risk_idx, self.rules = risk_idx, rules
        self.c = int(soft_events.shape[1])
        self.y, self.labels = y, labels
        nclass=22
        self.count=np.bincount(labels,minlength=nclass)
        self.class_prior=(self.count+.4)/(len(z)+.4*nclass)
        centers=np.zeros((nclass,z.shape[1]))
        np.add.at(centers,labels,z)
        centers=(centers+1.5*z.mean(0))/(self.count[:,None]+1.5)
        within=(z-centers[labels]).var(0)+.30
        self.contrast=(centers-centers.mean(0))/np.sqrt(within)
        score=np.sort(abs(self.contrast),axis=0)[-4:].mean(0)**2
        self.ws=np.clip(.16+score/max(score.mean(),.01),.18,8.)
        y0=(y-y.mean(0))/y.std(0).clip(.20)
        signal=((z.T@y0/len(z))**2).mean(1)
        self.wy=.25+np.clip(signal/max(signal.mean(),.001),0,5)
        self.spec=[]
        for g in np.unique(self.groups):
            pick=self.groups==g
            if pick.sum()>=5:
                self.spec.append(pick)
        self.kernel_train=self.style_kernel(z,z)
        self.classifier=SVC(C=3.5,kernel="precomputed",class_weight="balanced",decision_function_shape="ovr")
        self.classifier.fit(self.kernel_train,labels)
        rng=np.random.default_rng(seed)
        aug_x=x.copy()
        aug_x[rng.random(x.shape)<rng.uniform(.35,.72,(len(x),1))]=np.nan
        aug=self.chem.encode(aug_x)
        train_aug=np.vstack([z,aug])
        self.aug=train_aug
        ak=self.style_kernel(train_aug,train_aug)
        self.aug_svm=SVC(C=3.,kernel="precomputed",class_weight="balanced",decision_function_shape="ovr")
        self.aug_svm.fit(ak,np.tile(labels,2),sample_weight=np.r_[np.ones(len(z)),np.full(len(z),.60)])
        a,b=np.triu_indices(nclass,k=1)
        self.a,self.b=a,b
        differences=centers[a]-centers[b]
        standardized=abs(differences)/np.sqrt(within)
        cut=np.quantile(standardized,.72,axis=1,keepdims=True)
        weight=np.sign(differences)*np.maximum(standardized-.65*cut,0)/np.sqrt(within)
        self.loading=weight/np.sqrt((weight**2*within).sum(1,keepdims=True)).clip(.1)
        self.intercept=-((centers[a]+centers[b])*.5*self.loading).sum(1)
        self.present=self.count>0
        self.K=self.target_kernel(z,z)
        A=cho_solve(cho_factor(self.K+.58*np.eye(len(z))),np.eye(len(z)))
        intercept_weights=A.sum(axis=1)
        normalizer=intercept_weights.sum()
        precision=A-np.outer(intercept_weights,intercept_weights)/normalizer
        self.y_base=intercept_weights@y/normalizer
        self.y_coef=precision@y
        self.residual=self.y_coef/np.diag(precision)[:,None]
        self.hard=(y[:,risk_idx].max(1)[:,None]>THRESH).astype(float)
        self.soft=soft_events
        self.prior=self.hard.mean(0)
        self.risk_coef=cho_solve(cho_factor(self.K+1.5*np.eye(len(z))),(.50*self.hard+.50*self.soft)-self.prior)
        self.spread=np.std(self.residual,axis=0).clip(.15)
        self.y_std=y.std(0).clip(.15)
        self.interval_scale=np.sqrt(self.y_std)

    def style_kernel(self,z,train):
        global_r=radial(z,train,self.ws,.62)
        linear=(z*self.ws)@train.T/self.ws.sum()
        local=np.mean([radial(z[:,pick],train[:,pick],self.ws[pick],.42) for pick in self.spec],axis=0)
        return .42*global_r+.33*local+.25*linear

    def target_kernel(self,z,train):
        return .59*radial(z,train,self.wy,.86)+.24*radial(z,train,self.wy,.26)+.17*((z*self.wy)@train.T/self.wy.sum())

    def svm_scores(self,model,kernel):
        score=np.full((len(kernel),len(self.count)),-50.)
        score[:,model.classes_]=model.decision_function(kernel)
        return softmax(score/2.5,axis=1)

    def pair_probs(self,z):
        signed=z@self.loading.T+self.intercept
        p=expit(signed/1.4)
        good=self.present[self.a]&self.present[self.b]
        a,b=self.a[good],self.b[good]
        q=p[:,good]
        # Penalised Bradley-Terry reconciliation of the pair probabilities.
        theta=np.tile(.3*np.log(self.class_prior),(len(z),1))
        for _ in range(16):
            diff=q-expit(theta[:,a]-theta[:,b])
            grad=np.zeros_like(theta)
            for k in np.flatnonzero(self.present):
                grad[:,k]=diff[:,a==k].sum(1)-diff[:,b==k].sum(1)
            grad-=.55*(theta-.30*np.log(self.class_prior))
            theta+=grad/(.5*len(self.count)+.55)
        theta[:,~self.present]=-35
        return softmax(theta,axis=1)

    def predict(self,x):
        z=self.chem.encode(x)
        style=self.svm_scores(self.classifier,self.style_kernel(z,self.train))
        aug=self.svm_scores(self.aug_svm,self.style_kernel(z,self.aug))
        paired=self.pair_probs(z)
        K=self.target_kernel(z,self.train)
        mu=K@self.y_coef+self.y_base
        dist=cdist(z*np.sqrt(self.wy/self.wy.sum()),self.train*np.sqrt(self.wy/self.wy.sum()),"sqeuclidean")
        # Entropic weights put mass on whole training beers, preserving joint residuals.
        bandwidth=np.maximum(np.partition(dist,min(14,len(self.y)-1),axis=1)[:,min(14,len(self.y)-1)],.03)
        weights=.80*softmax(-3.6*dist/bandwidth[:,None],axis=1)+.20/len(self.y)
        median=rule_project(mu+weighted_quantile(self.residual,weights,.5),self.rules)
        point=rule_project(mu,self.rules)
        low=mu+weighted_quantile(self.residual,weights,.055)
        high=mu+weighted_quantile(self.residual,weights,.945)
        sev=(mu[:,None,self.risk_idx]+self.residual[None,:,self.risk_idx]).max(2)
        empirical=(weights[:,:,None]*(sev[:,:,None]>THRESH)).sum(1)
        soft=(self.prior+K@self.risk_coef).clip(.005,.995)
        smooth=.58*empirical+.42*self.prior
        return {"style":{"group_svm":style,"augmented":aug,"pair":paired,
                         "fusion":.52*aug+.30*style+.18*paired},
                "sensory":{"mean":point,"median":median,"blend":.30*point+.70*median},
                "risk":{"prior":np.broadcast_to(self.prior,(len(z),len(THRESH))),
                        "soft_kernel":soft,"joint_atoms":smooth,"risk_pool":.48*smooth+.37*soft+.15*self.prior},
                "lo_shape":low,"hi_shape":high}
