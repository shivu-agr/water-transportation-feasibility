"""Income-per-capita proxy from Meta's Relative Wealth Index (RWI).

Downloads the India RWI grid (2.4 km) once, then attaches the mean RWI of points
within income.join_radius_m of each candidate centroid.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import requests

from .utils import INDIA_EQ_CRS, get_logger, resolve_path

log = get_logger(__name__)


def ensure_rwi_csv(cfg: dict[str, Any]) -> Path:
    """Download the RWI CSV to data/ if not already present."""
    local = resolve_path(cfg["income"]["rwi_local_csv"])
    if local.exists():
        log.info("RWI CSV already present: %s", local)
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    url = cfg["income"]["rwi_download_url"]
    log.info("Downloading RWI CSV from %s", url)
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    local.write_bytes(resp.content)
    log.info("Saved RWI CSV -> %s (%d bytes)", local, local.stat().st_size)
    return local


def load_rwi_points(cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """Load RWI CSV as a projected GeoDataFrame of points."""
    csv_path = ensure_rwi_csv(cfg)
    df = pd.read_csv(csv_path)
    lon_col = "longitude" if "longitude" in df.columns else "long"
    gdf = gpd.GeoDataFrame(
        df[["rwi"]],
        geometry=gpd.points_from_xy(df[lon_col], df["latitude"]),
        crs=4326,
    )
    return gdf.to_crs(INDIA_EQ_CRS)


def attach_income(candidates: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """Attach mean RWI within join_radius_m of each candidate centroid."""
    radius = cfg["income"]["join_radius_m"]
    rwi = load_rwi_points(cfg)

    centroids = gpd.GeoDataFrame(
        {"h3": candidates["h3"].values},
        geometry=gpd.points_from_xy(candidates["lon"], candidates["lat"], crs=4326).to_crs(
            INDIA_EQ_CRS
        ),
        crs=INDIA_EQ_CRS,
    )
    buffers = gpd.GeoDataFrame(
        {"h3": centroids["h3"].values},
        geometry=centroids.geometry.buffer(radius),
        crs=INDIA_EQ_CRS,
    )
    joined = gpd.sjoin(buffers, rwi, how="left", predicate="intersects")
    mean_rwi = joined.groupby("h3")["rwi"].mean()

    out = candidates.copy()
    out["income_rwi"] = out["h3"].map(mean_rwi)
    return out
