"""Headless, all-India run of the river/canal boat-transport siting flow.

Script twin of `notebooks/explore_india.ipynb`: same stages, but runnable end to
end without Jupyter (e.g. on a remote box / in the background). Earth Engine
reductions are batched (see gee.batch_size) so country-scale runs do not hit the
"Computation timed out." limit.

Run:  python explore_india.py [--config config.yaml] [--bbox min_lon min_lat max_lon max_lat]
"""
from __future__ import annotations

import argparse

from src.gee_water import india_aoi, init_ee, reduce_in_batches, reduce_reaches
from src.income_rwi import attach_income
from src.infra import attach_infra, fetch_infra
from src.reaches import build_reaches
from src.report import export_outputs
from src.utils import INDIA_EQ_CRS, get_logger, load_config

log = get_logger("explore_india")


def _infra_aoi(candidates, cfg):
    """Buffer candidates so the infra clip only spans river neighbourhoods."""
    import geopandas as gpd

    radius = cfg["infra"]["search_radius_m"]
    union = candidates.to_crs(INDIA_EQ_CRS).buffer(radius).union_all().simplify(1000)
    return gpd.GeoSeries([union], crs=INDIA_EQ_CRS).to_crs(4326).iloc[0]


def run(config_path: str, bbox: list[float] | None) -> None:
    cfg = load_config(config_path)
    if bbox is not None:
        cfg["aoi"]["bbox"] = bbox  # None/omit => full India

    log.info("Stage 1: Earth Engine init + AOI (%s)", cfg["aoi"]["bbox"] or "all India")
    init_ee(cfg["gee"]["project"])
    aoi = india_aoi(cfg)

    log.info("Stage 2: river-reach candidates (HydroSHEDS Free-Flowing Rivers)")
    reaches = build_reaches(cfg, aoi)
    if reaches.empty:
        raise RuntimeError("No river reaches in the AOI (check candidates.min_discharge_cms).")
    reaches["h3"] = reaches["reach_id"]

    log.info("Stage 3: Earth Engine features (batched) + width gate")
    feats = reduce_in_batches(reaches, cfg, aoi, reduce_reaches)
    cand = reaches.merge(feats, on="h3", how="left")
    cand["width_m"] = (cand["water_area_sqkm"].fillna(0) * 1e6) / cand["length_m"]
    min_w = cfg["candidates"]["min_channel_width_m"]
    before = len(cand)
    cand = cand[cand["width_m"] >= min_w].to_crs(4326).copy()
    log.info("  %d/%d reaches passed the >= %.0f m width gate", len(cand), before, min_w)

    log.info("Stage 4: freight infrastructure + income (Meta RWI)")
    infra = fetch_infra(cfg, _infra_aoi(cand, cfg))
    cand = attach_infra(cand, infra, cfg)
    cand = attach_income(cand, cfg)

    log.info("Stage 5: model (%s), rank, export", cfg["scoring"]["method"])
    from src.model import score_candidates

    ranked = score_candidates(cand, cfg)
    paths = export_outputs(ranked, cfg)

    cols = [c for c in ("rank", "recommended_kind", "trust", "composite_score",
                        "freight_score", "passenger_score", "width_m", "discharge_cms",
                        "lat", "lon") if c in ranked.columns]
    log.info("Top %d candidates:\n%s", min(10, len(ranked)),
             ranked[cols].head(10).to_string(index=False))
    log.info("Outputs: %s", {k: str(v) for k, v in paths.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--bbox", type=float, nargs=4, default=None,
                        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
                        help="Optional region override; omit for all-India.")
    args = parser.parse_args()
    run(args.config, args.bbox)


if __name__ == "__main__":
    main()
