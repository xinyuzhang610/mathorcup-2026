"""Joint directional conformal regions, intersected with exact card inequalities."""

from dataclasses import dataclass
import numpy as np


def order_statistic(score, miscoverage=.1):
    rank=int(np.ceil((len(score)+1)*(1-miscoverage)))
    if not 1 <= rank <= len(score):
        return np.inf
    return np.partition(np.asarray(score),rank-1,axis=0)[rank-1]


def differences(values, edges):
    return np.column_stack([values[:, i] - values[:, j] for i, j in edges])


def close_constraints(lo, hi, edges, gap_lo=None, gap_hi=None):
    """Project a feasible difference-constraint region onto each coordinate."""
    lo, hi = lo.copy(), hi.copy()
    if gap_lo is None:
        for _ in range(len(edges)+1):
            last_lo,last_hi=lo.copy(),hi.copy()
            for parent,child in edges:
                lo[:,parent]=np.maximum(lo[:,parent],lo[:,child])
                hi[:,child]=np.minimum(hi[:,child],hi[:,parent])
            if np.array_equal(lo,last_lo) and np.array_equal(hi,last_hi):
                break
        return lo,hi
    n,d=lo.shape
    # Entry D[u,v] is an upper bound for y_v-y_u. Node d is fixed at zero.
    matrix=np.full((n,d+1,d+1),np.inf)
    ids=np.arange(d+1)
    matrix[:,ids,ids]=0.
    matrix[:,d,:d]=hi
    matrix[:,:d,d]=-lo
    for k,(p,c) in enumerate(edges):
        matrix[:,c,p]=gap_hi[:,k]
        matrix[:,p,c]=-gap_lo[:,k]
    for k in range(d+1):
        matrix=np.minimum(matrix,matrix[:,:,k,None]+matrix[:,None,k,:])
    if np.any(np.diagonal(matrix,axis1=1,axis2=2)<-1e-9):
        raise ValueError('infeasible sensory card constraints')
    return -matrix[:,:d,d],matrix[:,d,:d]


@dataclass
class Shape:
    plus: np.ndarray
    minus: np.ndarray
    gap_scale: np.ndarray
    edges: tuple

    @classmethod
    def fit(cls, y, prediction, edges, variance):
        # The shape fold is separate from the final calibration fold.
        factor = (prediction+.22)**.34 * (1.+.40*variance[:,None])
        residual = (y-prediction)/factor
        # Shrink asymmetric scales toward a per-attribute absolute-deviation prior.
        anchor=np.quantile(np.abs(residual),.75,axis=0)
        plus=.78*np.quantile(np.maximum(residual,0),.85,axis=0)+.22*anchor
        minus=.78*np.quantile(np.maximum(-residual,0),.85,axis=0)+.22*anchor
        delta = differences(y,edges)-differences(prediction,edges)
        gap=np.quantile(np.abs(delta),.82,axis=0).clip(.14,None)
        return cls(plus.clip(.085,None),minus.clip(.085,None),gap,edges)

    def scales(self,point,variance):
        factor=(point+.22)**.34 * (1.+.40*variance[:,None])
        return factor*self.plus,factor*self.minus

    def score(self, truth, point, variance, consider_gaps):
        up,down=self.scales(point,variance)
        e=truth-point
        variables=np.maximum(e/up,-e/down).max(axis=1)
        if consider_gaps:
            gap = np.abs(differences(truth,self.edges)-differences(point,self.edges))/self.gap_scale
            return np.maximum(variables,gap.max(axis=1))
        return variables

    def construct(self, prediction, variance, score, mode):
        up,down=self.scales(prediction,variance)
        lo=np.maximum(0,prediction-score*down)
        hi=np.minimum(6,prediction+score*up)
        if mode=='asym_box':
            return lo,hi
        if mode=='card':
            return close_constraints(lo,hi,self.edges)
        gaps=differences(prediction,self.edges)
        return close_constraints(lo,hi,self.edges,np.maximum(0,gaps-score*self.gap_scale),gaps+score*self.gap_scale)


def regions(ycal, pcal, vcal, point, var, train_y, shape):
    scales=train_y.std(axis=0).clip(.15,None)
    abs_e=np.abs(ycal-pcal)
    q0=order_statistic((abs_e/scales).max(axis=1))
    qm=order_statistic(abs_e)
    output = {
        'symmetric':(np.maximum(0,point-q0*scales),np.minimum(6,point+q0*scales)),
        'marginal':(np.maximum(0,point-qm),np.minimum(6,point+qm)),
    }
    q = order_statistic(shape.score(ycal,pcal,vcal,False))
    qg = order_statistic(shape.score(ycal,pcal,vcal,True))
    for name in ('asym_box','card','gap_card'):
        output[name]=shape.construct(point,var,qg if name=='gap_card' else q,name)
    return output, {'base':float(q0),'card':float(q),'gap_card':float(qg),
                    'symmetric_scale':scales,'marginal_cut':qm}

