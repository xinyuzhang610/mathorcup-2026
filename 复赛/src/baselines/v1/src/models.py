"""Training-only chemical transforms, deterministic masks and competing models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from .data import RATES, RISK_THRESHOLDS


MAIN = ('prior', 'independent', 'graph', 'shuffled_graph', 'joint', 'joint_graph', 'trees', 'no_augmentation')
EXPERIMENTS = MAIN + ('published_graph',)
SELECTABLE = ('prior', 'independent', 'graph', 'joint', 'joint_graph', 'trees', 'no_augmentation')
HEADS = ('style', 'sensory', 'proxy')
MECHANISMS = ('mcar', 'by_origin', 'mnar_low')


def make_masks(x, groups, mechanism, seed, median=None, scale=None):
    """Create nested additional missing masks for the same original rows."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    visible = np.isfinite(x)
    priorities = rng.random(x.shape)
    if mechanism == 'by_origin':
        groups = pd.Categorical(groups).codes
        intensities = rng.random((len(x), 1 + groups.max()))
        priorities = intensities[:, groups] + 1e-5 * priorities
    elif mechanism == 'mnar_low':
        standardized = np.clip((x - median) / scale, -3, 3)
        priorities = rng.gumbel(size=x.shape) + 1.25 * standardized
    elif mechanism != 'mcar':
        raise ValueError(f'unknown masking mechanism {mechanism}')
    priorities = np.where(visible, priorities, np.inf)
    order = priorities.argsort(axis=1)
    row = np.arange(len(x))[:, None]
    counts = visible.sum(axis=1)
    out = {}
    for rate in RATES:
        mask = np.zeros_like(visible)
        eligible = np.arange(x.shape[1])[None, :] < np.floor(rate * counts[:, None] + .5)
        mask[row, order] = eligible
        out[rate] = mask
    return out


def masked(values, mask):
    return np.where(mask, np.nan, values)


def scale_from_train(x):
    x = np.asarray(x)
    lo, mid, hi = np.nanquantile(x, [.01, .5, .99], axis=0)
    # Train variances can be zero for a floor-coded variable.
    scale = np.nanstd(np.clip(x, lo, hi), axis=0)
    return np.nan_to_num(mid), np.where(scale > 1e-8, scale, 1.0), np.nan_to_num(lo), np.nan_to_num(hi)


def signed_graph(correlation, k=8):
    w = np.nan_to_num(np.asarray(correlation).copy())
    np.fill_diagonal(w, 0.0)
    order = np.argsort(np.abs(w), axis=1)[:, :-k]
    w[np.arange(len(w))[:, None], order] = 0.0
    w = (w + w.T) / 2
    return w


@dataclass
class ChemicalTransform:
    median: np.ndarray
    scale: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    weights: np.ndarray | None = None

    @classmethod
    def fit(cls, x, mode='median', published=None):
        transform = cls(*scale_from_train(x))
        if mode != 'median':
            corr = np.asarray(published) if mode == 'published' else pd.DataFrame(x).corr(method='spearman').to_numpy()
            w = signed_graph(corr)
            if mode == 'shuffle':
                order = np.random.default_rng(704).permutation(len(w))
                w = w[np.ix_(order, order)]
            transform.weights = w
        return transform

    def standardized(self, x):
        return np.clip((np.clip(x, self.lo, self.hi) - self.median) / self.scale, -6, 6)

    def transform(self, x):
        x = self.standardized(x)
        present = np.isfinite(x)
        fixed = np.where(present, x, 0.0)
        filled = fixed.copy()
        if self.weights is not None:
            w = self.weights
            absolute = np.abs(w)
            seen = present.astype(float)
            denominator = 1.0 + (seen + .35 * (1.0 - seen)) @ absolute.T
            for _ in range(4):
                predicted = (fixed + .35 * (filled - fixed)) @ w.T / denominator
                filled = np.where(present, fixed, predicted)
        return np.hstack([filled, (~present).astype(float) * .7])


@dataclass
class FitModel:
    mode: str
    transform: ChemicalTransform | None
    num_classes: int
    style: object
    sensory: object
    risks: tuple
    latent_maps: tuple | None
    style_prior: np.ndarray
    y_mean: np.ndarray
    risk_prior: np.ndarray

    def predict(self, x):
        n = len(x)
        s = np.broadcast_to(self.style_prior, (n, len(self.style_prior))).copy()
        y = np.broadcast_to(self.y_mean, (n, len(self.y_mean))).copy()
        r = np.broadcast_to(self.risk_prior, (n, len(self.risk_prior))).copy()
        if self.transform is None:
            return s, y, r
        z = self.transform.transform(x)
        if self.latent_maps is not None:
            ridge, basis, offset, scale = self.latent_maps
            z = (ridge.predict(z) @ basis - offset) / scale
        if self.style is not None:
            s.fill(1e-8)
            s[:, self.style.classes_] = self.style.predict_proba(z)
            s /= s.sum(axis=1, keepdims=True)
        y = self.sensory.predict(z)
        for k, model in enumerate(self.risks):
            if model is not None:
                r[:, k] = model.predict_proba(z)[:, 1]
        return s, y, r


def logistic(z, y, c):
    if np.unique(y).size < 2:
        return None
    return LogisticRegression(C=c, max_iter=450, solver='lbfgs', tol=2e-4).fit(z, y)


def shared_features(z, s, y, r, n_classes):
    scale_y = y.std(axis=0).clip(.15, None)
    one_hot = np.eye(n_classes)[s]
    blocks = [(y - y.mean(axis=0)) / scale_y / np.sqrt(y.shape[1]),
              one_hot / np.sqrt(np.maximum(one_hot.mean(axis=0), .025)) * (.75 / np.sqrt(n_classes)),
              (r - r.mean(axis=0)) * (.30 / np.sqrt(r.shape[1]))]
    target = np.column_stack(blocks)
    ridge = Ridge(alpha=52).fit(z, target)
    fitted = ridge.predict(z)
    _, _, basis_t = np.linalg.svd(fitted - fitted.mean(axis=0), full_matrices=False)
    basis = basis_t[:12].T
    scores = fitted @ basis
    center = scores.mean(axis=0)
    scale = scores.std(axis=0).clip(.06, None)
    return (scores - center) / scale, (ridge, basis, center, scale)


def fit_model(name, x, styles, y, risk_severity, n_classes, masks, published=None):
    r = np.column_stack([risk_severity > threshold for threshold in RISK_THRESHOLDS]).astype(int)
    prior_style = (np.bincount(styles, minlength=n_classes) + .5) / (len(styles) + .5 * n_classes)
    prior_risk = (r.sum(axis=0) + .5) / (len(r) + 1)
    if name == 'prior':
        return FitModel(name, None, n_classes, None, None, (), None, prior_style, y.mean(axis=0), prior_risk)
    mode = {'graph': 'train', 'joint_graph': 'train', 'shuffled_graph': 'shuffle', 'published_graph': 'published'}.get(
        name, 'median'
    )
    transform = ChemicalTransform.fit(x, mode=mode, published=published)
    slices = (0.0,) if name == 'no_augmentation' else RATES
    z = np.concatenate([transform.transform(masked(x, masks[rate])) for rate in slices], axis=0)
    reps = len(slices)
    style = np.tile(styles, reps)
    sensory = np.tile(y, (reps, 1))
    risk = np.tile(r, (reps, 1))
    latent = None
    if name in ('joint', 'joint_graph'):
        z, latent = shared_features(z, style, sensory, risk, n_classes)
    if name == 'trees':
        common = {'n_estimators': 120, 'min_samples_leaf': 4, 'max_features': .6, 'random_state': 6401, 'n_jobs': 2}
        clf = ExtraTreesClassifier(**common).fit(z, style)
        reg = ExtraTreesRegressor(**common).fit(z, sensory)
        risks = tuple(ExtraTreesClassifier(**common).fit(z, labels) if np.unique(labels).size > 1 else None
                      for labels in risk.T)
    else:
        clf = logistic(z, style, .22 / reps if latent is None else 1.1 / reps)
        reg = Ridge(alpha=(85.0 if latent is None else 24.0) * reps).fit(z, sensory)
        risks = tuple(logistic(z, labels, .18 / reps if latent is None else .8 / reps) for labels in risk.T)
    return FitModel(name, transform, n_classes, clf, reg, risks, latent, prior_style, y.mean(axis=0), prior_risk)


def conformal_cuts(truth, predictions, scales, alpha=.10):
    rank = int(np.ceil((len(truth) + 1) * (1 - alpha)))
    errors = np.abs(truth - predictions)
    if rank > len(truth):
        return np.full(truth.shape[1], np.inf), np.inf
    marginal = np.sort(errors, axis=0)[rank - 1]
    joint = np.sort((errors / scales).max(axis=1))[rank - 1]
    return marginal, joint


def logistic_calibrator(probability, labels):
    z = logit(np.clip(probability, 1e-5, 1 - 1e-5))
    if np.unique(labels).size < 2 or np.std(z) < 1e-8:
        return None
    # Penalize slope changes away from identity and use an intercept with
    # strong shrinkage when the independent calibration set is small.
    from scipy.optimize import minimize

    def objective(params):
        intercept, slope = params
        latent = intercept + slope * z
        return np.logaddexp(0, latent).sum() - latent @ labels + 6 * (slope - 1) ** 2 + 4 * intercept ** 2

    result = minimize(objective, [0., 1.], method='L-BFGS-B', bounds=[(-5., 5.), (0., 3.)])
    return result.x if result.success else None


def relevance_calibrate(probability, calibration):
    if calibration is None:
        return probability
    intercept, slope = calibration
    return expit(intercept + slope * logit(np.clip(probability, 1e-5, 1 - 1e-5)))


def projection_risk(point, calibration_residuals, threshold):
    """Estimate a union probability by transporting whole residual vectors."""
    draws = point[:, None, :] + calibration_residuals[None, :, :]
    positive = draws.max(axis=2) > threshold
    return (positive.sum(axis=1) + .5) / (positive.shape[1] + 1)

