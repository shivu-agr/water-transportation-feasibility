"""Export ranked candidates to CSV + GeoJSON and build an interactive HTML map."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd

from .utils import ensure_dir, get_logger, resolve_path

log = get_logger(__name__)

_POPUP_FIELDS = [
    "rank",
    "model_method",
    "recommended_kind",
    "novelty",
    "trust",
    "composite_score",
    "score_std",
    "score_lower",
    "score_upper",
    "start_score",
    "freight_score",
    "freight_std",
    "passenger_score",
    "passenger_std",
    "width_m",
    "discharge_cms",
    "water_permanence_score",
    "freight_access_score",
    "population_score",
    "income_score",
    "nightlights_score",
    "population",
    "income_rwi",
    "water_area_sqkm",
    "on_national_waterway",
    "on_ferry",
]

# Colours for the recommended boat kind.
_KIND_COLORS = {
    "freight": "#e6550d",
    "passenger": "#3182bd",
    "both": "#756bb1",
    "marginal": "#969696",
    "none": "#d9d9d9",
}


def export_outputs(ranked: gpd.GeoDataFrame, cfg: dict[str, Any]) -> dict[str, Path]:
    out_cfg = cfg["output"]
    out_dir = ensure_dir(resolve_path(out_cfg["dir"]))

    csv_path = out_dir / out_cfg["ranked_csv"]
    geojson_path = out_dir / out_cfg["geojson"]
    map_path = out_dir / out_cfg["map_html"]

    ranked.drop(columns="geometry").to_csv(csv_path, index=False)
    log.info("Wrote %s", csv_path)

    ranked.to_file(geojson_path, driver="GeoJSON")
    log.info("Wrote %s", geojson_path)

    build_map(ranked, cfg).save(str(map_path))
    log.info("Wrote %s", map_path)

    return {"csv": csv_path, "geojson": geojson_path, "map": map_path}


def build_map(ranked: gpd.GeoDataFrame, cfg: dict[str, Any]) -> "folium.Map":
    """Build (and return) the interactive folium map of ranked candidates.

    A slider (default = scoring.top_n) controls how many top-ranked candidates are
    highlighted; presets jump to 25 / 100 / 500 / all. A faint static layer shows the
    full river-reach network for context. Renders inline in Jupyter; `.save(path)` too.
    """
    default_n = int(cfg["scoring"]["top_n"])
    fields = [f for f in _POPUP_FIELDS if f in ranked.columns]

    fmap = folium.Map(location=[22.0, 79.0], zoom_start=5, tiles="CartoDB positron")

    context = folium.FeatureGroup(name="All river reaches (context)", show=True)
    for _, row in ranked.iterrows():
        folium.GeoJson(
            row.geometry.__geo_interface__,
            style_function=lambda _f: {"color": "#bdbdbd", "weight": 1.0, "opacity": 0.5},
        ).add_to(context)
    context.add_to(fmap)

    cands = []
    for _, row in ranked.iterrows():
        kind = row.get("recommended_kind", None)
        color = _KIND_COLORS.get(kind, "#e6550d")
        cands.append(
            {
                "rank": int(row["rank"]),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "color": color,
                "kind": kind or "",
                "score": _fmt(row.get("composite_score")),
                "coords": _line_coords(row.geometry),
                "popup": "<br>".join(f"<b>{f}</b>: {_fmt(row.get(f))}" for f in fields),
            }
        )

    _add_legend(fmap, ranked)
    folium.LayerControl(collapsed=False).add_to(fmap)
    _add_topn_slider(fmap, cands, default_n)
    return fmap


def _add_topn_slider(fmap: "folium.Map", cands: list[dict], default_n: int) -> None:
    """Inject a JS-driven range slider that highlights the top-N ranked candidates."""
    n = len(cands)
    default_n = max(1, min(default_n, n))
    map_var = fmap.get_name()

    panel = (
        '<div style="position:fixed;top:12px;right:12px;z-index:9999;background:white;'
        'padding:10px 12px;border:1px solid #999;border-radius:6px;font-size:13px;'
        'box-shadow:0 1px 4px rgba(0,0,0,.3);font-family:sans-serif;">'
        '<b>Show top </b><span id="topn-val">' + str(default_n) + '</span> of ' + str(n)
        + ' candidates<br>'
        '<input type="range" id="topn-slider" min="1" max="' + str(n) + '" value="'
        + str(default_n) + '" style="width:240px;margin-top:6px;">'
        '<div style="margin-top:6px;display:flex;gap:4px;">'
        '<button type="button" onclick="window._setTopN(25)">25</button>'
        '<button type="button" onclick="window._setTopN(100)">100</button>'
        '<button type="button" onclick="window._setTopN(500)">500</button>'
        '<button type="button" onclick="window._setTopN(' + str(n) + ')">All</button>'
        '</div></div>'
    )
    fmap.get_root().html.add_child(folium.Element(panel))

    js = """
(function() {
  var cands = __CANDS__;
  var total = cands.length;
  var map = __MAP__;
  var layer = L.layerGroup().addTo(map);
  function render(maxRank) {
    layer.clearLayers();
    for (var i = 0; i < cands.length; i++) {
      var c = cands[i];
      if (c.rank > maxRank) continue;
      if (c.coords && c.coords.length > 1) {
        L.polyline(c.coords, {color: c.color, weight: 5, opacity: 0.9}).addTo(layer);
      }
      L.circleMarker([c.lat, c.lon], {
        radius: 7, color: '#252525', weight: 1, fill: true,
        fillColor: c.color, fillOpacity: 0.95
      }).bindPopup(c.popup, {maxWidth: 340})
        .bindTooltip('#' + c.rank + ' ' + c.kind + ' score=' + c.score)
        .addTo(layer);
    }
    var label = document.getElementById('topn-val');
    if (label) { label.innerText = (maxRank >= total) ? ('all (' + total + ')') : maxRank; }
  }
  window._setTopN = function(v) {
    v = Math.max(1, Math.min(v, total));
    var s = document.getElementById('topn-slider');
    if (s) { s.value = v; }
    render(v);
  };
  var slider = document.getElementById('topn-slider');
  if (slider) { slider.addEventListener('input', function() { render(parseInt(this.value, 10)); }); }
  render(__DEFAULT__);
})();
"""
    js = (
        js.replace("__CANDS__", json.dumps(cands))
        .replace("__MAP__", map_var)
        .replace("__DEFAULT__", str(default_n))
    )
    fmap.get_root().script.add_child(folium.Element(js))


def _line_coords(geom) -> list[list[float]]:
    """Return [[lat, lon], ...] for a (Multi)LineString geometry (empty otherwise)."""
    if geom is None:
        return []
    if geom.geom_type == "LineString":
        return [[y, x] for x, y in geom.coords]
    if geom.geom_type == "MultiLineString":
        out: list[list[float]] = []
        for part in geom.geoms:
            out.extend([[y, x] for x, y in part.coords])
        return out
    return []


def _add_legend(fmap: "folium.Map", ranked: gpd.GeoDataFrame) -> None:
    if "recommended_kind" not in ranked.columns:
        return
    rows = "".join(
        f'<div><span style="background:{c};width:12px;height:12px;'
        f'display:inline-block;margin-right:6px;"></span>{k}</div>'
        for k, c in _KIND_COLORS.items()
    )
    html = (
        '<div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:white;'
        'padding:8px 10px;border:1px solid #999;border-radius:4px;font-size:12px;">'
        f'<b>Recommended kind</b>{rows}</div>'
    )
    fmap.get_root().html.add_child(folium.Element(html))


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
