"""Google Earth Engine access: auth/init, India AOI, permanent-water corridors,
population, and server-side per-cell reductions for water + population features.
"""
from __future__ import annotations

from typing import Any, Callable

import ee

from .utils import get_logger

log = get_logger(__name__)

# Feature columns produced by reduce_cells / reduce_reaches (order matters for merges).
FEATURE_COLS = [
    "h3",
    "mean_seasonality",
    "mean_occurrence",
    "mean_recurrence",
    "water_change",
    "water_area_sqkm",
    "population",
    "nightlights",
    "builtup_frac",
    "cropland_frac",
    "slope",
]


def init_ee(project: str) -> None:
    """Initialize Earth Engine.

    One-time setup (see README):
      1. `earthengine authenticate` (stores a token), and
      2. register `project` for Earth Engine at
         https://console.cloud.google.com/earth-engine/configuration

    Authentication and registration are separate: a valid token does not help if
    the Cloud project is not registered for Earth Engine.
    """
    if not project or project in {"REPLACE_WITH_YOUR_GEE_PROJECT_ID", ""}:
        raise ValueError(
            "Set gee.project in config.yaml to your Earth Engine Cloud project id."
        )

    try:
        ee.Initialize(project=project)
        log.info("Earth Engine initialized (project=%s).", project)
        return
    except ee.EEException as exc:
        msg = str(exc)
        if _is_registration_error(msg):
            raise RuntimeError(
                f"Earth Engine project '{project}' is not usable: {msg}\n"
                f"Register it (one-time) at "
                f"https://console.cloud.google.com/earth-engine/configuration?project={project}\n"
                f"then re-run. If you have a different registered project, set it in "
                f"config.yaml (gee.project)."
            ) from exc
        # Otherwise assume credentials are missing/expired and (re)authenticate.
        log.info("Earth Engine not authenticated; starting authentication flow.")

    ee.Authenticate()
    ee.Initialize(project=project)
    log.info("Earth Engine initialized (project=%s).", project)


def _is_registration_error(message: str) -> bool:
    needles = ("not registered", "not found or deleted", "USER_PROJECT_DENIED", "permission")
    return any(n.lower() in message.lower() for n in needles)


def india_aoi(cfg: dict[str, Any]) -> ee.Geometry:
    """Return the India boundary geometry, optionally clipped to a bbox."""
    country = cfg["aoi"]["country_name"]
    fc = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(
        ee.Filter.eq("ADM0_NAME", country)
    )
    geom = fc.geometry()
    bbox = cfg["aoi"].get("bbox")
    if bbox:
        rect = ee.Geometry.Rectangle(bbox)
        geom = geom.intersection(rect, maxError=1000)
    return geom


def permanent_water_mask(cfg: dict[str, Any]) -> ee.Image:
    """Binary mask (1) of navigable, year-round, non-drying water.

    Uses JRC Global Surface Water bands:
      - seasonality (0-12 months present)
      - occurrence (% of record present)
      - recurrence (% year-to-year return)
      - change_norm (drying trend between epochs)
    """
    w = cfg["water"]
    gsw = ee.Image(w["gsw_asset"])
    seasonality = gsw.select("seasonality")
    occurrence = gsw.select("occurrence")
    recurrence = gsw.select("recurrence")
    change_norm = gsw.select("change_norm").unmask(0)

    mask = (
        seasonality.gte(w["min_seasonality"])
        .And(occurrence.gte(w["min_occurrence"]))
        .And(recurrence.gte(w["min_recurrence"]))
        .And(change_norm.gte(w["min_change_norm"]))
    )
    return mask.selfMask().rename("permanent_water")


def population_image(cfg: dict[str, Any], aoi: ee.Geometry) -> ee.Image:
    """WorldPop population count image (persons per ~100 m pixel) for the AOI year."""
    p = cfg["population"]
    coll = (
        ee.ImageCollection(p["worldpop_collection"])
        .filter(ee.Filter.eq("year", p["year"]))
        .filterBounds(aoi)
    )
    return coll.mosaic().rename("population").unmask(0)


def water_quality_image(cfg: dict[str, Any]) -> ee.Image:
    """Continuous water bands (seasonality, occurrence, recurrence, change_norm)
    for reductions, masked to permanent water so averages reflect the channel only.
    `change_norm` is a drying/wetting trend proxy (positive => wetter over time)."""
    gsw = ee.Image(cfg["water"]["gsw_asset"])
    mask = permanent_water_mask(cfg)
    bands = gsw.select(["seasonality", "occurrence", "recurrence"])
    change = gsw.select("change_norm").unmask(0).rename("change_norm")
    return bands.addBands(change).updateMask(mask)


def context_feature_image(cfg: dict[str, Any], aoi: ee.Geometry) -> ee.Image:
    """Multi-band image of context features reduced over a buffer around each cell:
      - nightlights  (VIIRS avg radiance; economic activity)
      - builtup_frac (GHSL built-up surface fraction; development)
      - cropland_frac (ESA WorldCover cropland fraction; agri goods)
      - slope        (SRTM terrain slope in degrees; terminal suitability)
    """
    f = cfg["features"]

    viirs = (
        ee.ImageCollection(f["nightlights_collection"])
        .filter(ee.Filter.calendarRange(f["nightlights_year"], f["nightlights_year"], "year"))
        .filterBounds(aoi)
        .select("avg_rad")
        .mean()
        .unmask(0)
        .rename("nightlights")
    )

    built = ee.Image(f["ghsl_builtup_asset"]).select("built_surface")
    # GHS_BUILT_S is m2 of built surface per 100 m pixel (max 10000 m2).
    builtup_frac = built.divide(10000).clamp(0, 1).unmask(0).rename("builtup_frac")

    worldcover = ee.ImageCollection(f["worldcover_asset"]).first().select("Map")
    cropland_frac = worldcover.eq(40).unmask(0).rename("cropland_frac")

    slope = ee.Terrain.slope(ee.Image(f["dem_asset"])).unmask(0).rename("slope")

    return viirs.addBands([builtup_frac, cropland_frac, slope])


def water_area_image() -> ee.Image:
    """Per-pixel area in square kilometres, used to sum permanent-water area."""
    return ee.Image.pixelArea().divide(1e6).rename("area_sqkm")


def reduce_cells(
    cells_fc: ee.FeatureCollection,
    cfg: dict[str, Any],
    aoi: ee.Geometry,
) -> ee.FeatureCollection:
    """Attach water-permanence, permanent-water area, and population to each cell.

    Water metrics are reduced over the cell (channel pixels only); population is
    summed within a context buffer around the cell centroid.
    """
    scale = cfg["water"]["scale_m"]
    buffer_m = cfg["candidates"]["context_buffer_m"]

    pw_mask = permanent_water_mask(cfg)
    wq = water_quality_image(cfg)
    area = water_area_image().updateMask(pw_mask)
    pop = population_image(cfg, aoi)
    ctx = context_feature_image(cfg, aoi)

    def per_cell(feat: ee.Feature) -> ee.Feature:
        geom = feat.geometry()
        centroid_buf = geom.centroid(maxError=100).buffer(buffer_m)

        water_stats = wq.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geom,
            scale=scale,
            maxPixels=1e9,
            bestEffort=True,
        )
        area_stat = area.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=geom,
            scale=scale,
            maxPixels=1e9,
            bestEffort=True,
        )
        pop_stat = pop.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=centroid_buf,
            scale=100,
            maxPixels=1e9,
            bestEffort=True,
        )
        ctx_stats = ctx.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=centroid_buf,
            scale=scale,
            maxPixels=1e9,
            bestEffort=True,
        )
        return feat.set(
            {
                "mean_seasonality": water_stats.get("seasonality"),
                "mean_occurrence": water_stats.get("occurrence"),
                "mean_recurrence": water_stats.get("recurrence"),
                "water_change": water_stats.get("change_norm"),
                "water_area_sqkm": area_stat.get("area_sqkm"),
                "population": pop_stat.get("population"),
                "nightlights": ctx_stats.get("nightlights"),
                "builtup_frac": ctx_stats.get("builtup_frac"),
                "cropland_frac": ctx_stats.get("cropland_frac"),
                "slope": ctx_stats.get("slope"),
            }
        )

    return cells_fc.map(per_cell)


def reduce_reaches(
    reaches_fc: ee.FeatureCollection,
    cfg: dict[str, Any],
    aoi: ee.Geometry,
) -> ee.FeatureCollection:
    """Attach water permanence/area, population, and context features to each reach.

    Water metrics + area are reduced over a corridor buffer around the reach
    centerline (so channel width can be derived); population and economic/terrain
    context are reduced over a wider buffer along the whole reach.
    """
    scale = cfg["water"]["scale_m"]
    corridor_m = cfg["candidates"]["reach_buffer_m"]
    context_m = cfg["candidates"]["context_buffer_m"]

    pw_mask = permanent_water_mask(cfg)
    wq = water_quality_image(cfg)
    area = water_area_image().updateMask(pw_mask)
    pop = population_image(cfg, aoi)
    ctx = context_feature_image(cfg, aoi)

    def per_reach(feat: ee.Feature) -> ee.Feature:
        line = feat.geometry()
        corridor = line.buffer(corridor_m)
        context = line.buffer(context_m)

        water_stats = wq.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=corridor, scale=scale,
            maxPixels=1e9, bestEffort=True,
        )
        area_stat = area.reduceRegion(
            reducer=ee.Reducer.sum(), geometry=corridor, scale=scale,
            maxPixels=1e9, bestEffort=True,
        )
        pop_stat = pop.reduceRegion(
            reducer=ee.Reducer.sum(), geometry=context, scale=100,
            maxPixels=1e9, bestEffort=True,
        )
        ctx_stats = ctx.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=context, scale=scale,
            maxPixels=1e9, bestEffort=True,
        )
        return feat.set(
            {
                "mean_seasonality": water_stats.get("seasonality"),
                "mean_occurrence": water_stats.get("occurrence"),
                "mean_recurrence": water_stats.get("recurrence"),
                "water_change": water_stats.get("change_norm"),
                "water_area_sqkm": area_stat.get("area_sqkm"),
                "population": pop_stat.get("population"),
                "nightlights": ctx_stats.get("nightlights"),
                "builtup_frac": ctx_stats.get("builtup_frac"),
                "cropland_frac": ctx_stats.get("cropland_frac"),
                "slope": ctx_stats.get("slope"),
            }
        )

    return reaches_fc.map(per_reach)


def reduce_in_batches(
    candidates,
    cfg: dict[str, Any],
    aoi: ee.Geometry,
    reduce_fn: Callable[[ee.FeatureCollection, dict[str, Any], ee.Geometry], ee.FeatureCollection],
    batch_size: int | None = None,
):
    """Run an Earth Engine per-candidate reduction in batches and return a DataFrame.

    Sending every candidate in one `computeFeatures` request makes Earth Engine
    exceed its computation-time limit for country-scale inputs (raises
    "Computation timed out."). Splitting into batches keeps each request small.

    Args:
        candidates: GeoDataFrame with an "h3" id column and geometry.
        reduce_fn:  reduce_cells or reduce_reaches.
        batch_size: candidates per Earth Engine request (defaults to gee.batch_size).
    """
    import geemap
    import pandas as pd

    if batch_size is None:
        batch_size = int(cfg.get("gee", {}).get("batch_size", 300))

    send = candidates[["h3", "geometry"]]
    if send.crs is not None and send.crs.to_epsg() != 4326:
        send = send.to_crs(4326)

    n = len(send)
    frames = []
    for start in range(0, n, batch_size):
        chunk = send.iloc[start : start + batch_size]
        log.info("  Earth Engine reduction batch %d-%d / %d", start, start + len(chunk), n)
        fc = geemap.geopandas_to_ee(chunk)
        gdf = geemap.ee_to_gdf(reduce_fn(fc, cfg, aoi))
        frames.append(pd.DataFrame(gdf.drop(columns="geometry"))[FEATURE_COLS])
    return pd.concat(frames, ignore_index=True)


def water_corridor_geometry(cfg: dict[str, Any], aoi: ee.Geometry) -> ee.FeatureCollection:
    """Vectorize the permanent-water mask within the AOI into corridor polygons.

    Used to restrict candidate H3 cells to those that actually contain water.
    """
    mask = permanent_water_mask(cfg).clip(aoi)
    scale = cfg["water"].get("vectorize_scale_m", cfg["water"]["scale_m"])
    vectors = mask.reduceToVectors(
        geometry=aoi,
        scale=scale,
        geometryType="polygon",
        eightConnected=True,
        maxPixels=1e10,
        bestEffort=True,
    )
    return vectors
