"""Goods/freight infrastructure from curated official local datasets.

Instead of parsing a multi-GB raw OSM extract, this loads small, official,
pre-processed layers (auto-downloaded once to data/infra/):
  - highway     : National Highways (MoRTH GatiShakti)
  - railway     : Railway tracks (GatiShakti)
  - station     : Railway stations (GatiShakti)
  - industrial  : Railway goods sheds = freight-handling nodes (goods proxy)
  - airport     : OurAirports (India, large + medium)

It then attaches per-candidate proximity and counts:
  - dist_highway_m, dist_railway_m, dist_station_m, dist_airport_m
  - dist_industrial_m, n_industrial (goods sheds within infra.search_radius_m)

Fully offline after the first download; no Overpass API.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import base as shp_base

from .utils import INDIA_EQ_CRS, get_logger, resolve_path

log = get_logger(__name__)


def _download(url: str, path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s", url.split("/")[-1], path)
    with requests.get(url, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    return path


def _empty() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[], crs=INDIA_EQ_CRS)


def _clip_project(gdf: gpd.GeoDataFrame, bounds: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Clip to AOI bbox (lon/lat) then project to the India metric CRS."""
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    else:
        gdf = gdf.to_crs(4326)
    minx, miny, maxx, maxy = bounds
    clipped = gdf.cx[minx:maxx, miny:maxy]
    if clipped.empty:
        return _empty()
    return clipped[["geometry"]].reset_index(drop=True).to_crs(INDIA_EQ_CRS)


def fetch_infra(
    cfg: dict[str, Any], aoi_polygon: shp_base.BaseGeometry
) -> dict[str, gpd.GeoDataFrame]:
    """Load and clip all freight-infrastructure layers for the AOI (metric CRS)."""
    infra_cfg = cfg["infra"]
    data_dir = resolve_path(infra_cfg["data_dir"])
    bounds = aoi_polygon.bounds  # (minx, miny, maxx, maxy) in lon/lat

    layers: dict[str, gpd.GeoDataFrame] = {}
    src = infra_cfg["sources"]
    file_map = {
        "highway": "highway.parquet",
        "railway": "railway.parquet",
        "station": "station.parquet",
        "industrial": "goods_shed.parquet",
    }
    url_map = {
        "highway": src["highway"],
        "railway": src["railway"],
        "station": src["station"],
        "industrial": src["goods_shed"],
    }
    for key, fname in file_map.items():
        path = _download(url_map[key], data_dir / fname)
        gdf = gpd.read_parquet(path)
        layers[key] = _clip_project(gdf, bounds)

    layers["airport"] = _load_airports(infra_cfg, data_dir, bounds)
    layers["industrial"] = _augment_industrial(layers["industrial"], infra_cfg, bounds)

    for name, gdf in layers.items():
        log.info("  %s: %d features", name, len(gdf))
    return layers


def _augment_industrial(
    base: gpd.GeoDataFrame, infra_cfg: dict[str, Any], bounds: tuple[float, float, float, float]
) -> gpd.GeoDataFrame:
    """Optionally merge OSM industrial and/or official terminals into the freight-node layer."""
    parts = [base] if not base.empty else []

    if infra_cfg.get("use_osm_industrial"):
        osm_path = resolve_path(infra_cfg["osm_industrial_path"])
        if not osm_path.exists():
            raise FileNotFoundError(
                f"infra.use_osm_industrial is on but {osm_path} is missing. "
                f"Run: python scripts/extract_osm_industrial.py"
            )
        parts.append(_clip_project(gpd.read_parquet(osm_path), bounds))

    if infra_cfg.get("use_waterway_facilities"):
        for p in infra_cfg["waterway_facilities_paths"]:
            path = resolve_path(p)
            if path.exists():
                parts.append(_clip_project(gpd.read_parquet(path), bounds))

    parts = [p for p in parts if not p.empty]
    if not parts:
        return _empty()
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=INDIA_EQ_CRS)


def _load_airports(
    infra_cfg: dict[str, Any], data_dir: Path, bounds: tuple[float, float, float, float]
) -> gpd.GeoDataFrame:
    path = _download(infra_cfg["airports_csv_url"], data_dir / "airports.csv")
    df = pd.read_csv(path)
    df = df[(df["iso_country"] == "IN") & (df["type"].isin(infra_cfg["airport_types"]))]
    if df.empty:
        return _empty()
    gdf = gpd.GeoDataFrame(
        df[["type"]],
        geometry=gpd.points_from_xy(df["longitude_deg"], df["latitude_deg"]),
        crs=4326,
    )
    return _clip_project(gdf, bounds)


def _nearest_distance(
    points: gpd.GeoDataFrame, features: gpd.GeoDataFrame, col: str
) -> gpd.GeoDataFrame:
    """Distance (m) from each candidate point to the nearest feature."""
    if features.empty:
        points[col] = float("nan")
        return points
    joined = gpd.sjoin_nearest(
        points[["h3", "geometry"]], features, how="left", distance_col=col
    )
    joined = joined.drop_duplicates(subset="h3").set_index("h3")
    points[col] = points["h3"].map(joined[col])
    return points


def attach_infra(
    candidates: gpd.GeoDataFrame,
    infra: dict[str, gpd.GeoDataFrame],
    cfg: dict[str, Any],
) -> gpd.GeoDataFrame:
    """Attach freight proximity/count features to each candidate cell."""
    radius = cfg["infra"]["search_radius_m"]

    pts_proj = gpd.points_from_xy(candidates["lon"], candidates["lat"], crs=4326).to_crs(
        INDIA_EQ_CRS
    )
    work = gpd.GeoDataFrame(
        {"h3": candidates["h3"].values}, geometry=pts_proj, crs=INDIA_EQ_CRS
    )

    work = _nearest_distance(work, infra["highway"], "dist_highway_m")
    work = _nearest_distance(work, infra["railway"], "dist_railway_m")
    work = _nearest_distance(work, infra["station"], "dist_station_m")
    work = _nearest_distance(work, infra["airport"], "dist_airport_m")
    work = _nearest_distance(work, infra["industrial"], "dist_industrial_m")

    ind = infra["industrial"]
    if ind.empty:
        work["n_industrial"] = 0
    else:
        buffers = gpd.GeoDataFrame(
            {"h3": work["h3"].values},
            geometry=work.geometry.buffer(radius),
            crs=INDIA_EQ_CRS,
        )
        counts = gpd.sjoin(buffers, ind, how="inner", predicate="intersects")
        n = counts.groupby("h3").size()
        work["n_industrial"] = work["h3"].map(n).fillna(0).astype(int)

    dist_cols = [
        "dist_highway_m",
        "dist_railway_m",
        "dist_station_m",
        "dist_airport_m",
        "dist_industrial_m",
        "n_industrial",
    ]
    return candidates.merge(work[["h3", *dist_cols]], on="h3", how="left")
