# India River/Canal Boat Transport Siting

Estimate the top places in India to start **boat-based transport on rivers/canals**,
by combining multi-year water permanence with population, income, and goods-movement
infrastructure into a single ranked shortlist.

The pipeline does **not** hand-classify satellite tiles. It uses Google Earth Engine's
validated datasets, most importantly the **JRC Global Surface Water** record
(Landsat, 1984-2021), whose `seasonality` (months of water per year) and `recurrence`
(year-to-year return) bands directly answer "is there navigable water here, all year,
every year?".

## What it produces

In `outputs/`:
- `candidates_ranked.csv` - every candidate reach with all features and scores.
- `candidates.geojson` - same, with the reach **line** geometry (QGIS/kepler.gl).
- `map.html` - interactive map coloured by recommended kind, with a **slider** to
  choose how many top-ranked reaches to show (25 / 100 / 500 / all) over a faint
  layer of the full river network. The slider starts at `scoring.top_n`.

Each candidate is a **river reach** (a fixed-length segment of a real river
centerline) with a midpoint lat/lon, a `composite_score` ("should we start a boat
here?"), per-kind scores (`freight_score`, `passenger_score`) with uncertainty, and
a `recommended_kind` (freight / passenger / both).

## Data sources (all free)

- **River network** - HydroSHEDS **Free-Flowing Rivers** (`WWF/HydroSHEDS/v1/
  FreeFlowingRivers`): centerlines + long-term **discharge** (`DIS_AV_CMS`) + river
  order. These define the candidate reaches.
- **Water permanence** - `JRC/GSW1_4/GlobalSurfaceWater` (`occurrence`,
  `seasonality`, `recurrence`, `change_norm`), 30 m, via Earth Engine.
- **Population** - `WorldPop/GP/100m/pop`, via Earth Engine.
- **Income per capita (proxy)** - Meta **Relative Wealth Index** for India (2.4 km),
  auto-downloaded from HDX on first run.
- **Economic activity** - VIIRS **night-time lights** (`NOAA/VIIRS/DNB/MONTHLY_V1`).
- **Development** - **GHSL built-up surface** fraction (`JRC/GHSL/P2023A`).
- **Agricultural goods** - **ESA WorldCover** cropland fraction (`ESA/WorldCover/v200`).
- **Terrain** - **SRTM** slope (`USGS/SRTMGL1_003`) - flatter land favours terminals.
- **Goods/freight infrastructure** - small **curated official** GeoParquet
  (auto-downloaded, loaded offline): MoRTH/GatiShakti **National Highways**, Indian
  Railways **tracks + stations + goods sheds** (freight nodes), and **OurAirports**.
  Optionally augmentable with OSM `landuse=industrial` (see below).
- **Labels** - **National Waterways** (WRIS, cargo) as *freight* positives, and
  **ferry + steamer routes** (Survey of India) as *passenger* positives.

## Setup

```bash
cd water-transport-siting-india
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### One-time Google Earth Engine setup

Earth Engine is free for non-commercial use. There are TWO separate steps, and
both are required - a valid token alone is not enough:

1. **Authenticate** (stores a credential token on this machine):

```bash
earthengine authenticate
```

2. **Register your Cloud project for Earth Engine** (one-time, web console only):

Open, for your project id:

```
https://console.cloud.google.com/earth-engine/configuration?project=YOUR_PROJECT_ID
```

and register it (choose non-commercial / commercial as applicable). If you skip
this you get: `Project '<id>' is not registered to use Earth Engine`.

3. Put that registered project id in `config.yaml`:

```yaml
gee:
  project: "your-registered-project-id"
```

Notes:
- The Cloud project id uses hyphens (e.g. `ee-yourname`), never underscores.
- To find the project your token defaults to, run:
  `python -c "import ee; ee.Initialize()"` - the error names the project id.

### Automatic downloads (first run)

The pipeline downloads small files into `data/` if missing: Meta RWI CSV (~20 MB),
curated infra GeoParquet + OurAirports (~90 MB total), and ferry/steamer/facility
labels. National Waterways are already provided (`data/national_waterways.geojson`).
No multi-GB OSM download is needed for a normal run.

## Run

```bash
python run_pipeline.py --config config.yaml
```

Or explore interactively in `notebooks/explore.ipynb`.

## Candidate generation - river reaches

Boat routes are linear, so the candidate unit is a **river reach**, not a hexagon:

1. Take HydroSHEDS river centerlines, keep rivers with discharge >=
   `candidates.min_discharge_cms`.
2. Merge touching reaches into strands, cut into `candidates.reach_length_km` segments.
3. Measure mean **channel width** (permanent-water area in a corridor / reach length)
   and drop reaches below `candidates.min_channel_width_m` - a hard **navigability
   gate**. Longer/wider, higher-discharge reaches score better.

`reach_length_km` and `min_channel_width_m` are deliberately configurable for
experimentation. (Legacy H3 hexagons remain available via `candidates.method: hexagons`.)

## Features (engineered, normalized 0-1)

Shared navigability: `water_permanence`, `water_trend`, `water_size`, `width`,
`discharge`. Freight: `freight_access` (highways/railways/stations/goods-sheds/
airports), `cropland`, `builtup`, `nightlights`, `terrain`. Passenger/travel:
`population`, `income`, `builtup`, `nightlights`, `terrain`.

## Modeling (`scoring.method`)

- **`weighted`** - transparent weighted sum (`scoring.weights`); no labels; small
  National Waterways boost. Best for full transparency / what-if weighting.
- **`ml`** - weak-supervised **Gradient Boosting** on National Waterways labels (PU
  learning); out-of-fold P(suitable) + cross-validated ROC-AUC.
- **`bayesian`** - **Bayesian logistic regression** (Laplace approx) on the same
  labels; posterior probability **with uncertainty** (`score_std`, 90% CI).
- **`multitask`** (default) - a **hierarchical, nonlinear, multi-task Bayesian** model.
  A single **shared nonlinear representation** (Random Fourier Features approximating an
  RBF-kernel GP) feeds three tasks: **"start a boat here?"** (label = on *any* official
  waterway), **freight** (National Waterways) and **passenger** (ferry/steamer). Per-task
  weights are `w_t = μ + δ_t` (a shared `μ` + task deviation `δ_t`) under Gaussian priors,
  i.e. **partial pooling** so tasks borrow statistical strength; all tasks are fit
  **jointly** with one Laplace posterior. This is a genuine Bayesian multi-task model, not
  three independent heads. Outputs `composite_score` (= start probability),
  `freight_score`/`passenger_score` with uncertainty, a `recommended_kind` (freight /
  passenger / both / marginal / none), plus `novelty` (confirmed on official data vs
  **new**) and `trust` (from posterior uncertainty).

  The nonlinearity is controlled by `model.multitask.n_random_features` (0 => linear) and
  `rff_lengthscale`. Defaults (300 features, lengthscale 4) were chosen by **5-fold
  cross-validation**: a smooth nonlinearity lifts out-of-sample start/passenger AUC
  without overfitting. Re-run a CV sweep if you change the feature set.

Switch models with one line: `scoring.method: multitask  # or bayesian | ml | weighted`.

## Key tunables (`config.yaml`)

- `candidates.reach_length_km`, `candidates.min_channel_width_m`,
  `candidates.min_discharge_cms`, `candidates.reach_buffer_m` - reach unit + gate.
- `candidates.method` - `reaches` | `hexagons`.
- `water.min_seasonality` / `min_occurrence` / `min_recurrence` / `min_change_norm`.
- `scoring.method`, `scoring.weights`, `scoring.top_n` (also the map slider's start value).
- `model.feature_groups` / `model.thresholds` (start/freight/passenger),
  `model.label_buffer_m`, `model.*_label_paths`.
- `model.multitask.n_random_features` / `rff_lengthscale` (nonlinearity/capacity),
  `prior_shared_std` / `prior_task_std` (cross-task pooling strength).
- `gee.batch_size` - candidates per Earth Engine request (avoids computation timeouts).
- `infra.use_osm_industrial` / `infra.use_waterway_facilities` - toggle optional
  freight-node sources to A/B test whether they help (see below).
- `aoi.bbox` - `[min_lon, min_lat, max_lon, max_lat]` for a quick regional test.

## Optional: OSM industrial + ports (A/B testing)

The curated infra covers road/rail/air well but lacks actual factory polygons. To
test whether OSM `landuse=industrial` helps, run the one-time **offline** parser
(slow, ~10 min; parses the ~1.6 GB India PBF once and caches the result):

```bash
python scripts/extract_osm_industrial.py     # needs: pip install osmium
```

It streams the PBF with `pyosmium` using a **disk-backed node index**, so RAM stays
bounded (~200 MB) regardless of file size, and logs progress as it runs. The temporary
node cache is written next to the output and removed on completion.

then set `infra.use_osm_industrial: true` and re-run. Compare against a run with it
`false` to see whether it improves or adds noise. `infra.use_waterway_facilities`
similarly merges official jetties/terminals (off by default - it can leak label info).

## Pipeline architecture

```
HydroSHEDS rivers -> river reaches (segment + width gate)
        |
        v  Earth Engine: JRC water + WorldPop + VIIRS + GHSL + WorldCover + SRTM
   per-reach features  +  curated freight infra (+ optional OSM) + Meta RWI income
        |
        v  multitask model
   shared "start?" head  ->  freight head (National Waterways labels)
                             passenger head (ferry/steamer labels)
        |
        v
   ranked reaches: start prob + kind + uncertainty + novelty/trust
   -> CSV + line GeoJSON + kind-coloured map.html
```

## Notes and caveats

- The models use official waterways/ferries as **weak positive labels**; scores
  estimate "how similar is this reach to India's proven navigable/ferry routes" - a
  strong signal, but a proxy, not an operational feasibility guarantee.
- Passenger labels (ferries) can be sparse in some regions; that head is then
  low-confidence and correctly flagged via `trust`.
- The channel-width figure is a proxy (water area / reach length), best for a
  relative gate rather than an exact navigable width.
- The Relative Wealth Index is a modelled proxy for relative income.
- Reach length, width gate, features, model choice, and optional data sources are all
  explicit and tunable; the defaults are a starting point, not a recommendation.
