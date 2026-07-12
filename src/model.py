"""Suitability models.

Methods (config `scoring.method`), all producing `composite_score` in [0, 1] + rank:

  - weighted  : transparent weighted sum (see score.weighted_score); no labels.
  - ml        : weak-supervised Gradient Boosting using National Waterways as
                positive labels (PU learning). Score = out-of-fold P(suitable).
  - bayesian  : Bayesian logistic regression (Laplace approx) on National Waterways
                labels. Score = posterior P(suitable) WITH uncertainty.
  - multitask : HIERARCHICAL, NONLINEAR, multi-task Bayesian model. A single shared
                nonlinear representation (Random Fourier Features ~ RBF-kernel GP) feeds
                three tasks - "start a boat here?" (on any official waterway), "freight"
                (National Waterways) and "passenger" (ferry/steamer). Per-task weights
                are w_t = mu + delta_t (shared mu + task deviation) under Gaussian priors,
                i.e. partial pooling so tasks borrow statistical strength. All tasks are
                fit JOINTLY with one Laplace posterior, giving calibrated per-task
                probabilities WITH uncertainty and a recommended kind.
"""
from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from .score import engineer_features, proximity_flags, weighted_score
from .utils import get_logger

log = get_logger(__name__)


def score_candidates(candidates: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """Engineer features, run the configured model, and return a ranked frame."""
    method = cfg["scoring"]["method"]
    df = engineer_features(candidates, cfg)
    log.info("Modeling method: %s", method)

    if method == "weighted":
        df = weighted_score(df, cfg)
    elif method == "ml":
        df = _supervised_ml(df, cfg)
    elif method == "bayesian":
        df = _bayesian(df, cfg)
    elif method == "multitask":
        df = _multitask(df, cfg)
    else:
        raise ValueError(f"Unknown scoring.method '{method}' (weighted|ml|bayesian|multitask).")

    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    df["model_method"] = method
    df = _annotate(df)
    return df


def _annotate(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add novelty (confirmed vs new) and a trust flag from Bayesian uncertainty."""
    on_nw = df["on_national_waterway"] if "on_national_waterway" in df else False
    on_ferry = df["on_ferry"] if "on_ferry" in df else False
    confirmed = np.asarray(on_nw) | np.asarray(on_ferry)
    df["novelty"] = np.where(confirmed, "confirmed", "new")
    if "score_std" in df.columns and df["score_std"].notna().any():
        std = df["score_std"].fillna(1.0)
        df["trust"] = np.where(std < 0.10, "high", np.where(std < 0.20, "medium", "low"))
    return df


def _cols(df: gpd.GeoDataFrame, names: list[str]) -> np.ndarray:
    cols = [f"{n}_score" for n in names if f"{n}_score" in df.columns]
    return df[cols].astype(float).fillna(0.0).to_numpy()


def _feature_matrix(df: gpd.GeoDataFrame, cfg: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    cols = [f"{c}_score" for c in cfg["model"]["feature_columns"] if f"{c}_score" in df.columns]
    return df[cols].astype(float).fillna(0.0).to_numpy(), cols


def _check_labels(y: np.ndarray, name: str) -> bool:
    n_pos, n = int(y.sum()), len(y)
    log.info("  %s labels: %d positive / %d total.", name, n_pos, n)
    return 0 < n_pos < n


# --------------------------------------------------------------------------- #
# Bayesian logistic regression (Laplace approximation)                        #
# --------------------------------------------------------------------------- #
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def _fit_map(Xd: np.ndarray, y: np.ndarray, A: np.ndarray, iters: int = 200) -> np.ndarray:
    w = np.zeros(Xd.shape[1])
    for _ in range(iters):
        p = _sigmoid(Xd @ w)
        grad = Xd.T @ (p - y) + A @ w
        s = np.clip(p * (1.0 - p), 1e-8, None)
        H = Xd.T @ (Xd * s[:, None]) + A
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return w


def _laplace_blr(X: np.ndarray, y: np.ndarray, bcfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Fit Bayesian logistic regression; return posterior-predictive probabilities."""
    Xs = StandardScaler().fit_transform(X)
    n, d = Xs.shape
    Xd = np.hstack([np.ones((n, 1)), Xs])
    prior_var = np.full(d + 1, bcfg["prior_std"] ** 2)
    prior_var[0] = (bcfg["prior_std"] * 5.0) ** 2
    A = np.diag(1.0 / prior_var)

    w = _fit_map(Xd, y, A)
    p = _sigmoid(Xd @ w)
    s = np.clip(p * (1.0 - p), 1e-8, None)
    H = Xd.T @ (Xd * s[:, None]) + A
    cov = np.linalg.inv(H)
    cov = (cov + cov.T) / 2.0 + 1e-9 * np.eye(d + 1)

    rng = np.random.default_rng(bcfg["random_state"])
    L = np.linalg.cholesky(cov)
    samples = w[:, None] + L @ rng.standard_normal((d + 1, bcfg["n_posterior_samples"]))
    probs = _sigmoid(Xd @ samples)
    return {
        "mean": probs.mean(axis=1),
        "std": probs.std(axis=1),
        "lower": np.percentile(probs, 5, axis=1),
        "upper": np.percentile(probs, 95, axis=1),
        "coef": w[1:],
    }


# --------------------------------------------------------------------------- #
# Hierarchical, nonlinear, multi-task Bayesian logistic regression            #
# --------------------------------------------------------------------------- #
def _union(*groups: list[str]) -> list[str]:
    """Ordered union of feature-group name lists (dedup, preserve first-seen order)."""
    seen: dict[str, None] = {}
    for g in groups:
        for name in g:
            seen.setdefault(name, None)
    return list(seen)


def _rff_features(Xs: np.ndarray, mt: dict[str, Any]) -> np.ndarray:
    """Random Fourier Features approximating an RBF kernel (Rahimi & Recht, 2007).

    Maps standardized inputs to a nonlinear feature space so the downstream Bayesian
    logistic model can learn curved decision surfaces / feature interactions. Returns
    the standardized inputs unchanged when n_random_features <= 0 (linear model).
    """
    d = int(mt.get("n_random_features", 0))
    if d <= 0:
        return Xs
    ell = float(mt.get("rff_lengthscale", 1.0))
    rng = np.random.default_rng(int(mt["random_state"]))
    omega = rng.standard_normal((Xs.shape[1], d)) / ell
    phase = rng.uniform(0.0, 2.0 * np.pi, size=d)
    return np.sqrt(2.0 / d) * np.cos(Xs @ omega + phase)


def _fit_multitask_hier(
    X: np.ndarray, ys: dict[str, np.ndarray], mt: dict[str, Any]
) -> dict[str, dict[str, np.ndarray]]:
    """Joint Laplace posterior over a hierarchical multi-task logistic model.

    Shared nonlinear features Phi = [1, RFF(standardized X)]. For task t the logit is
    Phi @ (mu + delta_t); mu ~ N(0, prior_shared) is shared across tasks and delta_t ~
    N(0, prior_task) are task deviations (partial pooling). We find the joint MAP over
    theta = [mu, delta_1..T] by damped Newton, take the Laplace posterior N(theta*, H^-1)
    from the exact Hessian, and Monte-Carlo the posterior-predictive P(y=1) per task.
    """
    tasks = list(ys.keys())
    n_tasks = len(tasks)

    Xs = StandardScaler().fit_transform(X)
    Z = _rff_features(Xs, mt)
    n = Z.shape[0]
    Phi = np.hstack([np.ones((n, 1)), Z])
    m = Phi.shape[1]
    Y = np.column_stack([ys[t].astype(float) for t in tasks])

    # Prior precisions; the bias term (index 0) gets a much looser prior.
    prior_shared, prior_task = float(mt["prior_shared_std"]), float(mt["prior_task_std"])
    prec_mu = np.full(m, 1.0 / prior_shared**2)
    prec_mu[0] = 1.0 / (prior_shared * 5.0) ** 2
    prec_dt = np.full(m, 1.0 / prior_task**2)
    prec_dt[0] = 1.0 / (prior_task * 5.0) ** 2

    p_dim = m * (1 + n_tasks)
    theta = np.zeros(p_dim)
    sl_mu = slice(0, m)
    sl_dt = [slice((1 + t) * m, (2 + t) * m) for t in range(n_tasks)]

    for _ in range(100):
        mu = theta[sl_mu]
        grad = np.zeros(p_dim)
        H = np.zeros((p_dim, p_dim))
        for t in range(n_tasks):
            w_t = mu + theta[sl_dt[t]]
            p = _sigmoid(Phi @ w_t)
            s = np.clip(p * (1.0 - p), 1e-8, None)
            resid = Phi.T @ (p - Y[:, t])
            block = Phi.T @ (Phi * s[:, None])

            grad[sl_mu] += resid
            grad[sl_dt[t]] += resid + prec_dt * theta[sl_dt[t]]
            H[sl_mu, sl_mu] += block
            H[sl_dt[t], sl_dt[t]] += block + np.diag(prec_dt)
            H[sl_mu, sl_dt[t]] += block
            H[sl_dt[t], sl_mu] += block
        grad[sl_mu] += prec_mu * mu
        H[sl_mu, sl_mu] += np.diag(prec_mu)

        H += 1e-6 * np.eye(p_dim)
        step = np.linalg.solve(H, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-5:
            break

    cov = np.linalg.inv(H)
    cov = (cov + cov.T) / 2.0 + 1e-8 * np.eye(p_dim)
    rng = np.random.default_rng(int(mt["random_state"]) + 1)
    chol = np.linalg.cholesky(cov)
    n_samples = int(mt["n_posterior_samples"])
    draws = theta[:, None] + chol @ rng.standard_normal((p_dim, n_samples))

    mu_draws = draws[sl_mu, :]
    out: dict[str, dict[str, np.ndarray]] = {}
    for t, task in enumerate(tasks):
        probs = _sigmoid(Phi @ (mu_draws + draws[sl_dt[t], :]))
        out[task] = {
            "mean": probs.mean(axis=1),
            "std": probs.std(axis=1),
            "lower": np.percentile(probs, 5, axis=1),
            "upper": np.percentile(probs, 95, axis=1),
        }
    return out


# --------------------------------------------------------------------------- #
# Methods                                                                      #
# --------------------------------------------------------------------------- #
def _labels_freight(df: gpd.GeoDataFrame, cfg: dict[str, Any]) -> np.ndarray:
    buf = cfg["model"]["label_buffer_m"]
    flags = proximity_flags(df, cfg["model"]["freight_label_paths"], buf)
    df["on_national_waterway"] = flags.values
    return flags.astype(int).to_numpy()


def _labels_passenger(df: gpd.GeoDataFrame, cfg: dict[str, Any]) -> np.ndarray:
    buf = cfg["model"]["label_buffer_m"]
    flags = proximity_flags(df, cfg["model"]["passenger_label_paths"], buf)
    df["on_ferry"] = flags.values
    return flags.astype(int).to_numpy()


def _supervised_ml(df: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    ml = cfg["model"]["ml"]
    X, cols = _feature_matrix(df, cfg)
    y = _labels_freight(df, cfg)
    if not _check_labels(y, "freight"):
        raise RuntimeError("ML needs both positive and unlabeled candidates; use method: weighted.")
    Xs = StandardScaler().fit_transform(X)

    clf = GradientBoostingClassifier(
        n_estimators=ml["n_estimators"], max_depth=ml["max_depth"],
        learning_rate=ml["learning_rate"], random_state=ml["random_state"],
    )
    n_splits = max(2, int(min(ml["cv_folds"], y.sum(), len(y) - y.sum())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=ml["random_state"])
    oof = cross_val_predict(clf, Xs, y, cv=cv, method="predict_proba")[:, 1]
    try:
        log.info("ML out-of-fold ROC-AUC: %.3f (%d folds)", roc_auc_score(y, oof), n_splits)
    except ValueError:
        pass
    clf.fit(Xs, y)
    imp = sorted(zip(cols, clf.feature_importances_), key=lambda t: -t[1])
    log.info("ML top features: %s", [(c, round(float(i), 3)) for c, i in imp[:5]])

    df["composite_score"] = oof
    df["score_std"] = np.nan
    return df


def _bayesian(df: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    X, cols = _feature_matrix(df, cfg)
    y = _labels_freight(df, cfg)
    if not _check_labels(y, "freight"):
        raise RuntimeError("Bayesian needs both classes; use method: weighted or widen the AOI.")
    out = _laplace_blr(X, y.astype(float), cfg["model"]["bayesian"])
    df["composite_score"] = out["mean"]
    df["score_std"] = out["std"]
    df["score_lower"], df["score_upper"] = out["lower"], out["upper"]
    log.info("Bayesian coefficients: %s",
             [(c, round(float(v), 3)) for c, v in sorted(zip(cols, out["coef"]), key=lambda t: -abs(t[1]))])
    try:
        log.info("Bayesian in-sample ROC-AUC: %.3f", roc_auc_score(y, out["mean"]))
    except ValueError:
        pass
    return df


def _multitask(df: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    groups = cfg["model"]["feature_groups"]
    mt = cfg["model"]["multitask"]
    tau = cfg["model"]["thresholds"]

    y_freight = _labels_freight(df, cfg)
    y_passenger = _labels_passenger(df, cfg)
    y_start = ((y_freight + y_passenger) > 0).astype(int)

    for y, name in ((y_start, "start"), (y_freight, "freight"), (y_passenger, "passenger")):
        _check_labels(y, name)
    if not 0 < int(y_start.sum()) < len(y_start):
        raise RuntimeError(
            "Multitask 'start' task needs candidates both on and off official waterways. "
            "Widen the AOI, or use method: weighted."
        )

    # One shared representation over ALL task features (partial pooling handles
    # which dimensions matter per task), rather than three separate models.
    feats = _union(groups["base"], groups["freight"], groups["passenger"])
    X = _cols(df, feats)
    ys = {"start": y_start, "freight": y_freight, "passenger": y_passenger}
    res = _fit_multitask_hier(X, ys, mt)

    n_rff = int(mt.get("n_random_features", 0))
    log.info(
        "Multitask (hierarchical Bayesian, %s): shared representation over %d features, "
        "%d posterior samples.",
        f"{n_rff} RFF nonlinear" if n_rff > 0 else "linear", len(feats),
        int(mt["n_posterior_samples"]),
    )
    for name in ("start", "freight", "passenger"):
        try:
            log.info("  %s task in-sample ROC-AUC: %.3f", name, roc_auc_score(ys[name], res[name]["mean"]))
        except ValueError:
            pass

    start, freight, passenger = res["start"], res["freight"], res["passenger"]
    df["composite_score"] = start["mean"]
    df["score_std"] = start["std"]
    df["score_lower"], df["score_upper"] = start["lower"], start["upper"]
    df["start_score"] = start["mean"]
    df["freight_score"], df["freight_std"] = freight["mean"], freight["std"]
    df["passenger_score"], df["passenger_std"] = passenger["mean"], passenger["std"]

    start_ok = start["mean"] >= tau["start"]
    f_ok = df["freight_score"].to_numpy() >= tau["freight"]
    p_ok = df["passenger_score"].to_numpy() >= tau["passenger"]
    kind = np.where(
        ~start_ok, "none",
        np.where(f_ok & p_ok, "both",
                 np.where(f_ok, "freight",
                          np.where(p_ok, "passenger", "marginal"))),
    )
    df["recommended_kind"] = kind
    log.info("Recommended kinds: %s", pd.Series(kind).value_counts().to_dict())
    return df
