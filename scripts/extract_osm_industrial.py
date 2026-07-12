"""One-time OFFLINE extraction of OSM industrial land use for India.

Parses a Geofabrik India `.osm.pbf` (downloaded if missing) for
`landuse=industrial` features and writes their representative points to
`data/infra/osm_industrial.parquet`. The main pipeline loads this cache only when
`infra.use_osm_industrial: true`, so you can A/B test whether OSM factory data
improves predictions - without ever parsing the PBF inline.

Memory-safe by design: it uses `pyosmium`, a *streaming* parser with a
**disk-backed node-location index**, so RAM stays bounded no matter how large the
file is (the previous pyrosm approach loaded the whole country at once and OOM'd).
Progress is logged as it streams.

Run once (slow, ~10-20 min for India):

    python scripts/extract_osm_industrial.py

Requires the optional dependency: pip install osmium
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
import osmium
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import get_logger, load_config, resolve_path  # noqa: E402

log = get_logger("extract_osm_industrial")

PBF_URL = "https://download.geofabrik.de/asia/india-latest.osm.pbf"
PBF_PATH = "data/india-latest.osm.pbf"
LOG_EVERY = 10_000_000


def _ensure_pbf() -> Path:
    path = resolve_path(PBF_PATH)
    if path.exists() and path.stat().st_size > 0:
        log.info("PBF present: %s (%.0f MB)", path, path.stat().st_size / 1e6)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading India PBF (~1.6 GB) from %s ...", PBF_URL)
    with requests.get(PBF_URL, stream=True, timeout=3600) as r:
        r.raise_for_status()
        with path.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    log.info("Saved %s (%.0f MB)", path, path.stat().st_size / 1e6)
    return path


class _IndustrialHandler(osmium.SimpleHandler):
    """Stream nodes/ways, keep centroids of landuse=industrial (bounded memory)."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0
        self.hits = 0
        self.lons: list[float] = []
        self.lats: list[float] = []
        self._t0 = time.time()

    def _tick(self) -> None:
        self.count += 1
        if self.count % LOG_EVERY == 0:
            rate = self.count / max(time.time() - self._t0, 1e-6)
            log.info("  streamed %d M objects (%d industrial) @ %.1f M/s",
                     self.count // 1_000_000, self.hits, rate / 1e6)

    def node(self, n) -> None:  # noqa: ANN001 - osmium object
        # Bare counter only: keeps per-node overhead minimal while showing progress
        # during the (large) node-indexing phase.
        self._tick()

    def way(self, w) -> None:  # noqa: ANN001 - osmium object
        self._tick()
        if w.tags.get("landuse") != "industrial" or not w.is_closed():
            return
        try:
            pts = [(c.location.lon, c.location.lat) for c in w.nodes if c.location.valid()]
        except osmium.InvalidLocationError:
            return
        if pts:
            self.lons.append(sum(p[0] for p in pts) / len(pts))
            self.lats.append(sum(p[1] for p in pts) / len(pts))
            self.hits += 1


def main() -> None:
    cfg = load_config("config.yaml")
    out_path = resolve_path(cfg["infra"]["osm_industrial_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pbf = _ensure_pbf()
    cache = out_path.parent / "_node_locations.cache"
    if cache.exists():
        cache.unlink()

    log.info("Streaming landuse=industrial from %s (disk-backed index, low RAM)...", pbf)
    handler = _IndustrialHandler()
    try:
        handler.apply_file(str(pbf), locations=True, idx=f"sparse_file_array,{cache}")
    finally:
        if cache.exists():
            cache.unlink()

    log.info("Done streaming: %d objects, %d industrial areas found.", handler.count, handler.hits)
    if not handler.lons:
        log.warning("No industrial land use found; nothing written.")
        return

    gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(handler.lons, handler.lats), crs=4326
    )
    gdf.to_parquet(out_path)
    log.info("Wrote %d industrial points -> %s", len(gdf), out_path)


if __name__ == "__main__":
    main()
