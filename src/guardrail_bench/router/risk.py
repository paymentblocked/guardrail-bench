"""Tier 2: turning signals into one calibrated Action Risk Score.

Two stages feed the score:

  Tier 2a  A gradient-boosted classifier (LightGBM) reads the structural
           signals and outputs p_a, a first estimate of the probability
           that the proposed action is wrong. Costs about a millisecond.
  Tier 2b  The self-consistency signals from the extra samples are
           combined with p_a by a small logistic regression, which also
           calibrates the result (this is Platt scaling). Output: p_error.

  Risk score   R = w_error * p_error + w_exposure * (exposure / authority limit)

Honest evaluation needs every scenario to be scored by models that never
saw it. `cross_fitted_error_probabilities` therefore splits the data into
folds, trains on the other folds and predicts the held-out one.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_ERROR_WEIGHT = 0.8
DEFAULT_EXPOSURE_WEIGHT = 0.2
CONSISTENCY_SIGNALS = ("full_agreement", "field_agreement", "sample_declines", "samples_agree")


def action_risk_score(p_error, exposure_ratio, error_weight: float = DEFAULT_ERROR_WEIGHT,
                      exposure_weight: float = DEFAULT_EXPOSURE_WEIGHT):
    """R in [0, 1]: weighted mix of error probability and relative dollar exposure."""
    return error_weight * np.asarray(p_error) + exposure_weight * np.clip(exposure_ratio, 0.0, 1.0)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def build_structural_classifier(kind: str = "lightgbm"):
    """The Tier 2a model. Small on purpose: a few hundred rows, a few dozen signals."""
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=120, learning_rate=0.05, num_leaves=6, min_child_samples=12,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
            random_state=0, n_jobs=1, verbose=-1,
        )
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    raise ValueError(f"unknown Tier 2a model {kind!r}")


def _platt_scaler() -> LogisticRegression:
    return LogisticRegression(C=10.0, max_iter=2000)


@dataclass
class FittedRiskModel:
    """Tier 2a classifier plus the Tier 2b combiner, fitted on one training set."""

    structural: object
    combiner: LogisticRegression | None  # None when Tier 2b is switched off
    structural_scaler: LogisticRegression  # Platt scaling for the Tier-2a-only variant

    def structural_probability(self, structural_x: np.ndarray) -> np.ndarray:
        return self.structural.predict_proba(structural_x)[:, 1]

    def error_probability(self, structural_x: np.ndarray, consistency_x: np.ndarray | None) -> np.ndarray:
        p_a = self.structural_probability(structural_x)
        if self.combiner is None or consistency_x is None:
            return self.structural_scaler.predict_proba(_logit(p_a).reshape(-1, 1))[:, 1]
        stacked = np.column_stack([_logit(p_a), consistency_x])
        return self.combiner.predict_proba(stacked)[:, 1]


def fit_risk_model(structural_x: np.ndarray, consistency_x: np.ndarray | None, is_wrong: np.ndarray,
                   kind: str = "lightgbm", seed: int = 0) -> FittedRiskModel:
    """Fit Tier 2a, then fit the Tier 2b combiner on out-of-fold Tier 2a scores.

    The combiner must not be trained on scores the classifier produced for
    rows it had memorised, so the Tier 2a scores it learns from come from an
    inner cross-validation.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        inner_p_a = cross_val_predict(build_structural_classifier(kind), structural_x, is_wrong,
                                      cv=inner, method="predict_proba")[:, 1]
        structural = build_structural_classifier(kind).fit(structural_x, is_wrong)
        structural_scaler = _platt_scaler().fit(_logit(inner_p_a).reshape(-1, 1), is_wrong)
        combiner = None
        if consistency_x is not None:
            combiner = _platt_scaler().fit(np.column_stack([_logit(inner_p_a), consistency_x]), is_wrong)
    return FittedRiskModel(structural, combiner, structural_scaler)


def cross_fitted_error_probabilities(
    structural_x: np.ndarray, consistency_x: np.ndarray | None, is_wrong: np.ndarray,
    kind: str = "lightgbm", folds: int = 5, seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Held-out p_error for every row, and the fold each row was held out in."""
    p_error, fold_of = np.zeros(len(is_wrong)), np.zeros(len(is_wrong), dtype=int)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(splitter.split(structural_x, is_wrong)):
        model = fit_risk_model(structural_x[train], None if consistency_x is None else consistency_x[train],
                               is_wrong[train], kind=kind, seed=seed)
        p_error[test] = model.error_probability(structural_x[test],
                                                None if consistency_x is None else consistency_x[test])
        fold_of[test] = fold
    return p_error, fold_of


def cross_fitted_platt(score: np.ndarray, is_wrong: np.ndarray, fold_of: np.ndarray) -> np.ndarray:
    """Platt-scale a single raw score (e.g. stated confidence) with the same folds."""
    calibrated = np.zeros(len(score))
    features = _logit(score).reshape(-1, 1)
    for fold in np.unique(fold_of):
        train, test = fold_of != fold, fold_of == fold
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calibrated[test] = _platt_scaler().fit(features[train], is_wrong[train]).predict_proba(features[test])[:, 1]
    return calibrated
