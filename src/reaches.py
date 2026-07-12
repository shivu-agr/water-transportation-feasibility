"""River-reach candidate generation.

Boat routes are linear, so the candidate unit is a *river reach* (a fixed-length
segment of a real river centerline) rather than a hexagon. Reaches come from
HydroSHEDS Free-Flowing Rivers (centerlines + long-term discharge + river order),
are filtered to navigable-scale rivers, merged into continuous strands, then cut
into `reach_length_km` segments. Downstream, each reach gets a channel-width gate
(min_channel_width_m) and a length bonus.
"""
from __future__ import annotations

from typing import Any

import ee
import geemap
import geopandas as gpd
import numpy as np
from shapely.geometry import LineString
from shapely.ops import linemerge, substring, unary_union

from .utils import INDIA_EQ_CRS, get_logger

log = get_logger(__name__)

_FFR_PROPS = ["DIS_AV_CMS", "RIV_ORD", "UPLAND_SKM", "LENGTH_KM"]


def _load_ffr(cfg: dict[str, Any], aoi: ee.Geometry) -> gpd.GeoDataFrame:
    """Fetch navigable-scale Free-Flowing River reaches within the AOI."""
    asset = cfg["river"]["ffr_asset"]
    min_dis = cfg["candidates"]["min_discharge_cms"]
    fc = (
        ee.FeatureCollection(asset)
        .filterBounds(aoi)
        .filter(ee.Filter.gte("DIS_AV_CMS", min_dis))
        .select(_FFR_PROPS)
    )
    gdf = geemap.ee_to_gdf(fc)
    log.info("  %d Free-Flowing River reaches (discharge >= %s m3/s)", len(gdf), min_dis)
    if gdf.empty:
        return gdf
    return gdf.set_crs(4326).to_crs(INDIA_EQ_CRS)


def _segment(line: LineString, seg_len: float) -> list[LineString]:
    """Split a line into near-equal segments of length <= seg_len (metres)."""
    length = line.length
    if length <= seg_len:
        return [line]
    n = int(np.ceil(length / seg_len))
    step = length / n
    return [substring(line, i * step, (i + 1) * step) for i in range(n)]


def build_reaches(cfg: dict[str, Any], aoi: ee.Geometry) -> gpd.GeoDataFrame:
    """Return candidate river reaches (metric CRS) with discharge/order attributes."""
    rivers = _load_ffr(cfg, aoi)
    if rivers.empty:
        return gpd.GeoDataFrame(
            columns=["reach_id", "geometry", "lon", "lat", "length_m",
                     "discharge_cms", "riv_ord", "upland_skm"],
            geometry="geometry", crs=INDIA_EQ_CRS,
        )

    seg_len = cfg["candidates"]["reach_length_km"] * 1000.0

    # Merge touching reaches into continuous strands, then cut to fixed length.
    merged = linemerge(unary_union(rivers.geometry.values))
    strands = list(merged.geoms) if merged.geom_type == "MultiLineString" else [merged]
    segments: list[LineString] = []
    for strand in strands:
        if isinstance(strand, LineString) and strand.length > 0:
            segments.extend(_segment(strand, seg_len))

    reaches = gpd.GeoDataFrame(geometry=segments, crs=INDIA_EQ_CRS)
    reaches["reach_id"] = [f"r{i:06d}" for i in range(len(reaches))]
    reaches["length_m"] = reaches.geometry.length

    # Carry local discharge / order / catchment from the nearest source reach.
    mids = reaches.geometry.interpolate(0.5, normalized=True)
    mid_gdf = gpd.GeoDataFrame(
        {"reach_id": reaches["reach_id"].values}, geometry=mids.values, crs=INDIA_EQ_CRS
    )
    joined = gpd.sjoin_nearest(mid_gdf, rivers, how="left").drop_duplicates("reach_id")
    joined = joined.set_index("reach_id")
    reaches["discharge_cms"] = reaches["reach_id"].map(joined["DIS_AV_CMS"])
    reaches["riv_ord"] = reaches["reach_id"].map(joined["RIV_ORD"])
    reaches["upland_skm"] = reaches["reach_id"].map(joined["UPLAND_SKM"])

    mids_ll = gpd.GeoSeries(mids.values, crs=INDIA_EQ_CRS).to_crs(4326)
    reaches["lon"] = mids_ll.x.values
    reaches["lat"] = mids_ll.y.values

    log.info("  Built %d reaches (~%.0f km each) from %d river strands.",
             len(reaches), cfg["candidates"]["reach_length_km"], len(strands))
    return reaches
