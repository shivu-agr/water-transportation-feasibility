"""Turn permanent-water corridor polygons into discrete H3 candidate cells.

Each candidate is a hexagon (with a centroid lat/lon) that overlaps a navigable
water corridor. Downstream modules attach population, income, and freight metrics
to these cells and score them.
"""
from __future__ import annotations

from typing import Any

import geopandas as gpd
import h3
import pandas as pd
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from .utils import get_logger

log = get_logger(__name__)


# Boundary densification spacing (degrees). ~0.005 deg ~= 550 m, well below an
# H3 res-7 hexagon (~5 km edge), so every cell a thin river passes through is hit.
_DENSIFY_DEG = 0.005


def _polygon_to_cells(poly: Polygon, resolution: int) -> set[str]:
    """H3 cells covering a single shapely polygon (lon/lat coords).

    Combines centroid-in-polygon coverage with cells hit by densified boundary
    vertices, so narrow river/canal polygons (whose width is smaller than a hex)
    still map onto the cells they traverse.
    """
    exterior = [(lat, lng) for lng, lat in poly.exterior.coords]
    holes = [[(lat, lng) for lng, lat in ring.coords] for ring in poly.interiors]
    cells = set(h3.polygon_to_cells(h3.LatLngPoly(exterior, *holes), resolution))

    dense = poly.exterior.segmentize(_DENSIFY_DEG)
    for lng, lat in dense.coords:
        cells.add(h3.latlng_to_cell(lat, lng, resolution))
    rep = poly.representative_point()
    cells.add(h3.latlng_to_cell(rep.y, rep.x, resolution))
    return cells


def _cells_covering(geom: BaseGeometry, resolution: int) -> set[str]:
    cells: set[str] = set()
    if geom.geom_type == "Polygon":
        cells |= _polygon_to_cells(geom, resolution)
    elif geom.geom_type == "MultiPolygon":
        for part in geom.geoms:
            cells |= _polygon_to_cells(part, resolution)
    return cells


def _cell_polygon(cell: str) -> Polygon:
    boundary = h3.cell_to_boundary(cell)  # list of (lat, lng)
    return Polygon([(lng, lat) for lat, lng in boundary])


def build_candidate_cells(
    corridors: gpd.GeoDataFrame, cfg: dict[str, Any]
) -> gpd.GeoDataFrame:
    """Cover water corridors with H3 hexagons and return unique candidate cells.

    Returns a GeoDataFrame (EPSG:4326) with columns: h3, lat, lon, geometry.
    """
    resolution = cfg["candidates"]["h3_resolution"]
    if corridors.crs is None:
        corridors = corridors.set_crs(4326)
    else:
        corridors = corridors.to_crs(4326)

    cells: set[str] = set()
    for geom in corridors.geometry:
        if geom is None or geom.is_empty:
            continue
        cells |= _cells_covering(geom, resolution)

    log.info("Generated %d unique H3 candidate cells at res %d.", len(cells), resolution)

    records = []
    for cell in cells:
        lat, lon = h3.cell_to_latlng(cell)
        records.append({"h3": cell, "lat": lat, "lon": lon, "geometry": _cell_polygon(cell)})

    gdf = gpd.GeoDataFrame(pd.DataFrame(records), geometry="geometry", crs=4326)
    return gdf
