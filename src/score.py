"""Feature engineering, the transparent weighted-sum model, and the National
Waterways prior/labels. The ML and Bayesian models live in `model.py` and consume
the engineered `<name>_score` features produced here.
"""
from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from .utils import INDIA_EQ_CRS, get_logger, resolve_path

log = get_logger(__name__)

_DIST_COLS = [
    "dist_highway_m",
    "dist_railway_m",
    "dist_station_m",
    "dist_airport_m",
    "dist_industrial_m",
]

# Engineered feature names (each becomes a "<name>_score" column in [0, 1]).
FEATURE_NAMES = [
    "water_permanence",
    "water_trend",
    "water_size",
    "width",
    "discharge",
    "freight_access",
    "population",
    "income",
    "nightlights",
    "builtup",
    "cropland",
    "terrain",
]


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Return a numeric column, or zeros if the column is absent."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.zeros(len(df)), index=df.index)


def _normalize(series: pd.Series, method: str) -> pd.Series:
    s = series.astype(float)
    if method == "percentile":
        return s.rank(pct=True).fillna(0.0)
    lo, hi = s.min(), s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return ((s - lo) / (hi - lo)).fillna(0.0)


def _accessibility(dist: pd.Series, method: str) -> pd.Series:
    """Closer/lower => higher score (0-1). All-NaN layer => all zeros."""
    filled = dist.astype(float)
    max_dist = filled.max()
    if not np.isfinite(max_dist):
        return pd.Series(np.zeros(len(filled)), index=filled.index)
    return 1.0 - _normalize(filled.fillna(max_dist), method)


def engineer_features(df: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """Add normalized 0-1 `<name>_score` columns for every engineered feature."""
    method = cfg["scoring"]["normalize"]
    out = df.copy()

    out["water_permanence_score"] = (
        _normalize(_col(out, "mean_seasonality"), method)
        + _normalize(_col(out, "mean_occurrence"), method)
        + _normalize(_col(out, "mean_recurrence"), method)
    ) / 3.0
    out["water_trend_score"] = _normalize(_col(out, "water_change"), method)
    out["water_size_score"] = _normalize(_col(out, "water_area_sqkm"), method)
    out["width_score"] = _normalize(_col(out, "width_m"), method)
    out["discharge_score"] = _normalize(_col(out, "discharge_cms"), method)

    acc = [_accessibility(_col(out, c), method) for c in _DIST_COLS]
    n_ind_score = _normalize(_col(out, "n_industrial").fillna(0), method)
    out["freight_access_score"] = (sum(acc) + n_ind_score) / (len(acc) + 1)

    out["population_score"] = _normalize(_col(out, "population").fillna(0), method)

    income = _col(out, "income_rwi")
    out["income_score"] = _normalize(income.fillna(income.median()), method)

    out["nightlights_score"] = _normalize(_col(out, "nightlights").fillna(0), method)
    out["builtup_score"] = _normalize(_col(out, "builtup_frac").fillna(0), method)
    out["cropland_score"] = _normalize(_col(out, "cropland_frac").fillna(0), method)
    out["terrain_score"] = 1.0 - _normalize(_col(out, "slope").fillna(0), method)
    return out


def weighted_score(df: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """Transparent weighted sum of engineered feature scores, plus NW prior boost."""
    out = df.copy()
    weights = cfg["scoring"]["weights"]
    total_w = sum(weights.values())

    score = pd.Series(np.zeros(len(out)), index=out.index)
    for key, w in weights.items():
        col = f"{key}_score"
        if col not in out.columns:
            log.warning("weighted: no engineered feature '%s'; skipping.", col)
            continue
        score += (w / total_w) * out[col]
    out["composite_score"] = score

    out = apply_national_waterway_prior(out, cfg)
    return out


def _read_lines(paths: list[str]) -> "gpd.GeoDataFrame | None":
    frames = []
    for p in paths:
        path = resolve_path(p)
        if not path.exists():
            log.info("Label file not found (%s); skipping.", path)
            continue
        gdf = gpd.read_parquet(path) if path.suffix == ".parquet" else gpd.read_file(path)
        frames.append(gdf[["geometry"]].set_crs(gdf.crs or 4326, allow_override=True))
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True).set_geometry("geometry").to_crs(INDIA_EQ_CRS)


def proximity_flags(df: gpd.GeoDataFrame, paths: list[str], buffer_m: float) -> pd.Series:
    """Boolean series: is each candidate within `buffer_m` of any feature in `paths`?"""
    ref = _read_lines(paths)
    if ref is None or ref.empty:
        return pd.Series(False, index=df.index)
    pts = gpd.GeoDataFrame(
        {"_i": range(len(df))},
        geometry=gpd.points_from_xy(df["lon"], df["lat"], crs=4326).to_crs(INDIA_EQ_CRS),
        crs=INDIA_EQ_CRS,
    )
    near = gpd.sjoin_nearest(pts, ref, how="left", distance_col="_d")
    near = near.drop_duplicates(subset="_i").set_index("_i")["_d"]
    dist = pd.Series(near.values, index=df.index)
    return (dist <= buffer_m).fillna(False)


def national_waterway_flags(df: gpd.GeoDataFrame, cfg: dict[str, Any], buffer_m: float) -> pd.Series:
    """Boolean series: is each candidate within `buffer_m` of a National Waterway?"""
    return proximity_flags(df, [cfg["priors"]["national_waterways_path"]], buffer_m)


def apply_national_waterway_prior(
    df: gpd.GeoDataFrame, cfg: dict[str, Any]
) -> gpd.GeoDataFrame:
    """Flag candidates on National Waterways and boost their weighted score."""
    priors = cfg["priors"]
    on_nw = national_waterway_flags(df, cfg, priors["national_waterway_buffer_m"])
    df["on_national_waterway"] = on_nw
    if "composite_score" in df.columns:
        boost = priors["national_waterway_boost"]
        df.loc[on_nw, "composite_score"] *= 1.0 + boost
    log.info("National Waterway: %d/%d candidates flagged.", int(on_nw.sum()), len(df))
    return df
