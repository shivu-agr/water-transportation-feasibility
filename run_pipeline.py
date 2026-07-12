"""End-to-end pipeline: find and rank India's best river/canal boat-transport sites.

Stages:
  1. Init Earth Engine and build the India AOI.
  2. Build candidates: river reaches (HydroSHEDS centerlines) or legacy H3 cells.
  3. Attach water-permanence + population + economic/terrain features (Earth Engine)
     and apply the navigability gate (channel width for reaches / water area for hex).
  4. Attach freight infrastructure (curated official datasets) and income (Meta RWI).
  5. Model (weighted | ml | bayesian | multitask), rank, and export CSV/GeoJSON/map.

Run:  python run_pipeline.py [--config config.yaml]
"""
from __future__ import annotations

import argparse

import geemap
import geopandas as gpd

from src.candidates import build_candidate_cells
from src.gee_water import (
    india_aoi,
    init_ee,
    reduce_cells,
    reduce_in_batches,
    reduce_reaches,
    water_corridor_geometry,
)
from src.income_rwi import attach_income
from src.infra import attach_infra, fetch_infra
from src.model import score_candidates
from src.reaches import build_reaches
from src.report import export_outputs
from src.utils import INDIA_EQ_CRS, get_logger, load_config

log = get_logger("pipeline")


def _build_reach_candidates(cfg, aoi) -> gpd.GeoDataFrame:
    log.info("Stage 2: build river-reach candidates (HydroSHEDS Free-Flowing Rivers)")
    reaches = build_reaches(cfg, aoi)
    if reaches.empty:
        raise RuntimeError("No river reaches found in the AOI (check min_discharge_cms).")
    reaches["h3"] = reaches["reach_id"]

    log.info("Stage 3: attach water + population + context; apply width gate")
    feats = reduce_in_batches(reaches, cfg, aoi, reduce_reaches)
    cand = reaches.merge(feats, on="h3", how="left")
    cand["width_m"] = (cand["water_area_sqkm"].fillna(0) * 1e6) / cand["length_m"]

    min_w = cfg["candidates"]["min_channel_width_m"]
    before = len(cand)
    cand = cand[cand["width_m"] >= min_w].copy()
    log.info("  kept %d/%d reaches with mean channel width >= %.0f m", len(cand), before, min_w)
    return cand.to_crs(4326)


def _build_hex_candidates(cfg, aoi) -> gpd.GeoDataFrame:
    log.info("Stage 2: extract + vectorize permanent water corridors")
    corridors = geemap.ee_to_gdf(water_corridor_geometry(cfg, aoi))
    log.info("  %d corridor polygons", len(corridors))

    log.info("Stage 3: build H3 candidate cells + attach water/population")
    cand = build_candidate_cells(corridors, cfg)
    feats = reduce_in_batches(cand, cfg, aoi, reduce_cells)
    cand = cand.merge(feats, on="h3", how="left")
    min_area = cfg["candidates"]["min_water_area_sqkm"]
    before = len(cand)
    cand = cand[cand["water_area_sqkm"].fillna(0) >= min_area].copy()
    log.info("  kept %d/%d cells with >= %.2f sqkm water", len(cand), before, min_area)
    return cand


def run(config_path: str) -> None:
    cfg = load_config(config_path)

    log.info("Stage 1: Earth Engine init + AOI")
    init_ee(cfg["gee"]["project"])
    aoi = india_aoi(cfg)

    method = cfg["candidates"].get("method", "reaches")
    if method == "reaches":
        candidates = _build_reach_candidates(cfg, aoi)
    elif method == "hexagons":
        candidates = _build_hex_candidates(cfg, aoi)
    else:
        raise ValueError(f"Unknown candidates.method '{method}' (reaches|hexagons).")

    log.info("Stage 4a: attach freight infrastructure (curated official datasets)")
    infra = fetch_infra(cfg, _infra_aoi(candidates, cfg))
    candidates = attach_infra(candidates, infra, cfg)

    log.info("Stage 4b: attach income (Meta RWI)")
    candidates = attach_income(candidates, cfg)

    log.info("Stage 5: model, rank, export")
    ranked = score_candidates(candidates, cfg)
    paths = export_outputs(ranked, cfg)

    log.info("Done. Top %d candidates:", min(10, len(ranked)))
    cols = ["rank", "lat", "lon", "composite_score"]
    for extra in ("recommended_kind", "score_std", "on_national_waterway"):
        if extra in ranked.columns:
            cols.append(extra)
    log.info("\n%s", ranked[cols].head(10).to_string(index=False))
    log.info("Outputs: %s", {k: str(v) for k, v in paths.items()})


def _infra_aoi(candidates: gpd.GeoDataFrame, cfg):
    """Buffer candidates to scope the infra clip to river neighbourhoods."""
    radius = cfg["infra"]["search_radius_m"]
    proj = candidates.to_crs(INDIA_EQ_CRS)
    union = proj.buffer(radius).union_all().simplify(1000)
    return gpd.GeoSeries([union], crs=INDIA_EQ_CRS).to_crs(4326).iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
