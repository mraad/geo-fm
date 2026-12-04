"""Datasets with known truth.

`gwr_grid` is the 25 x 25 design of Fotheringham, Yang & Kang (2017, MGWR paper):
beta0 = 3, beta1 = 1 + (u + v) / 12, beta2 = 1 + (36 - (6 - u/2)^2)(36 - (6 - v/2)^2) / 324.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"


def source_hashes():
  """SHA-256 of every geofm/*.py: the provenance stamp written into each metrics.json."""
  return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).resolve().parent.glob("*.py"))}


def gwr_betas(n: int = 25):
  u, v = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float), indexing="xy")
  u, v = u.ravel(), v.ravel()
  b0 = np.full_like(u, 3.0)
  b1 = 1 + (u + v) / 12
  b2 = 1 + (36 - (6 - u / 2) ** 2) * (36 - (6 - v / 2) ** 2) / 324
  return np.column_stack([u, v]), np.column_stack([b0, b1, b2])


def gwr_grid(n: int = 25, noise: float = 0.5, seed: int = 0):
  """Continuous target. Returns xy, X (2 cols), y, true betas (intercept, b1, b2)."""
  rng = np.random.default_rng(seed)
  xy, B = gwr_betas(n)
  X = rng.standard_normal((len(xy), 2))
  y = B[:, 0] + (B[:, 1:] * X).sum(axis=1) + rng.normal(0, noise, len(xy))
  return xy, X, y, B


def gw_logistic_grid(n: int = 25, seed: int = 0):
  """Binary target through a logit link on the same surfaces, intercept 0.

  True logit coefficients are (0, b1, b2); they are comparable with GWR Binary output.
  """
  rng = np.random.default_rng(seed)
  xy, B = gwr_betas(n)
  B = B.copy()
  B[:, 0] = 0.0
  X = rng.standard_normal((len(xy), 2))
  eta = (B[:, 1:] * X).sum(axis=1)
  y = (rng.random(len(xy)) < 1 / (1 + np.exp(-eta))).astype(int)
  return xy, X, y, B


def block_folds(xy: np.ndarray, blocks: int = 5, seed: int = 0) -> np.ndarray:
  """Spatial block CV: a blocks x blocks grid of cells, cells assigned to folds at random.

  Returns a fold id per row (0 .. blocks - 1).
  """
  lo, hi = xy.min(axis=0), xy.max(axis=0)
  cell = np.minimum(((xy - lo) / (hi - lo + 1e-12) * blocks).astype(int), blocks - 1)
  cid = cell[:, 0] * blocks + cell[:, 1]
  perm = np.random.default_rng(seed).permutation(blocks * blocks)
  return perm[cid] % blocks


def hotspot_cube(nx: int = 12, ny: int = 12, T: int = 20, seed: int = 0):
  """Poisson space-time cube with injected patterns at known places.

  Returns xy (L, 2), counts (L, T), and a dict pattern -> location indices of the
  block centre (cells far enough inside each block that Gi* sees the whole block).
  """
  rng = np.random.default_rng(seed)
  gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
  xy = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
  lam = np.full((len(xy), T), 5.0)
  t = np.arange(T)

  def block(x0, y0):
    return np.flatnonzero((np.abs(xy[:, 0] - x0) <= 1) & (np.abs(xy[:, 1] - y0) <= 1))

  def centre(x0, y0):
    return np.flatnonzero((xy[:, 0] == x0) & (xy[:, 1] == y0))

  patterns = {}
  # Hot all the time and rising.
  lam[block(2, 2)] = 15 + 1.5 * t
  patterns["intensifying_hot"] = centre(2, 2)
  # Hot only in the last step.
  lam[block(9, 2), -1] = 30
  patterns["new_hot"] = centre(9, 2)
  # Cold all the time, flat.
  lam[block(2, 9)] = 0.5
  patterns["persistent_cold"] = centre(2, 9)
  # Hot all the time except the last steps.
  lam[block(9, 9), :-2] = 20
  patterns["historical_hot"] = centre(9, 9)
  return xy, rng.poisson(lam).astype(float), patterns


CHICAGO_CRIMES = ("burglary", "robbery", "motor_vehicle_theft", "assault", "battery", "theft")


def chicago_cube(cache: str | None = None, crime: str = "burglary"):
  """Monthly counts of one crime type (CHICAGO_CRIMES) per Chicago police beat, 2016-01 .. 2024-12
  (City of Chicago open data).

  Files in data/cache come from the Socrata API (see README). Returns xy in km
  (Illinois State Plane East feet * 0.0003048), cube (beats x 108 months, zeros
  where a beat had no burglary), beat ids and month labels.
  """
  import pandas as pd

  d = Path(cache) if cache else CACHE
  counts = pd.read_csv(d / f"chicago_{crime}_beat_month.csv", dtype={"beat": str})
  cents = pd.read_csv(d / "chicago_beat_centroids.csv", dtype={"beat": str})
  counts["beat"] = counts.beat.str.zfill(4)
  cents["beat"] = cents.beat.str.zfill(4)
  counts["month"] = counts.month.str[:7]
  cube = counts.pivot_table(index="beat", columns="month", values="n", aggfunc="sum", fill_value=0)
  months = pd.period_range("2016-01", "2024-12", freq="M").astype(str)
  cube = cube.reindex(columns=months, fill_value=0)
  beats = sorted(set(cube.index) & set(cents.beat))
  cube = cube.loc[beats]
  xy = cents.set_index("beat").loc[beats, ["x", "y"]].to_numpy(float) * 0.0003048
  return xy, cube.to_numpy(float), np.array(beats), list(months)


def georgia(binary: bool = False, cache: str | None = None):
  """Georgia counties (159), the GWR / MGWR benchmark: PctBach ~ PctFB + PctBlack + PctRural.

  data/cache/georgia_GData_utm.csv is libpysal's examples/georgia/GData_utm.csv.
  xy in km (UTM metres / 1000). binary=True gives PctBach above its median.
  Returns xy, X, y, None (no true coefficients).
  """
  import pandas as pd

  d = Path(cache) if cache else CACHE
  g = pd.read_csv(d / "georgia_GData_utm.csv")
  xy = g[["X", "Y"]].to_numpy(float) / 1000
  X = g[["PctFB", "PctBlack", "PctRural"]].to_numpy(float)
  y = g.PctBach.to_numpy(float)
  if binary:
    y = (y > np.median(y)).astype(int)
  return xy, X, y, None


# ---------- Phase 5 step 2: real datasets (files in data/cache/real; sources in docs/datasets.md)

REAL = {  # name: native task
    "tokyo": "count", "clearwater": "binary", "seattle": "continuous", "pm25": "continuous",
    "sdoh": "continuous", "places": "continuous", "election": "binary"}
REAL_EXPOSURE = {"tokyo": "log_expected"}  # count sets: log-exposure column, for the rate variant
MAX_ROWS = 10_000  # shortcut: larger sets are a fixed random sample of 10k rows; lift it once GWR runs on GPU


def albers_km(lon, lat):
  """CONUS Albers equal-area (EPSG:5070 parameters) on a sphere, in km."""
  R, l0, p0, p1, p2 = 6371.0, np.radians(-96.0), np.radians(23.0), np.radians(29.5), np.radians(45.5)
  lam, phi = np.radians(lon), np.radians(lat)
  n = (np.sin(p1) + np.sin(p2)) / 2
  C = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
  rho = lambda p: R * np.sqrt(C - 2 * n * np.sin(p)) / n
  t = n * (lam - l0)
  return np.column_stack([rho(phi) * np.sin(t), rho(p0) - rho(phi) * np.cos(t)])


def _conus(lon, lat):
  return (lon > -125) & (lon < -66) & (lat > 24) & (lat < 50)


def real(name: str, cache: str | None = None, lonlat: bool = False, ids: bool = False):
  """One real dataset in its native task. Returns xy (km, planar), X, y, task, feature names
  (+ lon/lat in degrees when lonlat=True: an (n, 2) array, or None for sets with only projected coordinates;
  + row ids when ids=True: county FIPS for places / election, else None).

  Feature choices follow each source's own reference model (mgwr examples, GeoAggregator's
  TabDataColumns) so published numbers stay comparable.
  """
  import pandas as pd

  d = (Path(cache) if cache else CACHE) / "real"
  ll = rid = None
  if name == "tokyo":  # mgwr Poisson example: deaths 25-64; log expected deaths as a covariate (no offset in arcpy)
    g = pd.read_csv(d / "Tokyomortality.csv")
    g["log_expected"] = np.log(g.eb2564)
    feats, xy, y = ["OCC_TEC", "OWNH", "POP65", "UNEMP", "log_expected"], g[["X_CENTROID", "Y_CENTROID"]] / 1000, g.db2564
  elif name == "clearwater":  # mgwr logistic example
    g = pd.read_csv(d / "landslides.csv")
    feats, xy, y = ["Elev", "Slope", "SinAspct", "CosAspct", "AbsSouth", "DistStrm"], g[["X", "Y"]] / 1000, g.Landslid
  elif name == "seattle":  # GeoAggregator housing: y = log10 price, UTM 10N
    g = pd.read_csv(d / "seattle_house_price_ds.csv")
    # GeoAggregator's columns minus waterfront and view: rare dummies, constant in most GWR neighborhoods
    # (singular local fits; arcpy GWR rejects them too). Dropped for every method.
    feats = ["bathrooms", "sqft_living", "sqft_lot", "grade", "condition", "age"]
    xy, y = g[["UTM_X", "UTM_Y"]] / 1000, g.y
  elif name == "pm25":  # GeoAggregator PM2.5 stations, China
    g = pd.read_csv(d / "pm25_data_scaled.csv")
    feats = ["dem_scaled", "aod_scaled", "t2m_scaled", "tp_scaled", "dwi_scaled", "r_scaled", "wind_scaled"]
    xy, y = g[["proj_x", "proj_y"]] / 1000, g.pm25
    ll = g[["longitude", "latitude"]].to_numpy(float)
  elif name == "sdoh":  # GeoAggregator US SDOH 2014 tracts: poverty rate; SVI uses -999 for missing
    g = pd.read_csv(d / "us_sdoh_2014.csv")
    feats = ["ep_unem", "ep_pci", "ep_nohs", "ep_sngp", "ep_lime", "ep_crow", "ep_nove", "rent_1", "rntov30p_1",
             "ep_unin", "ep_minrty", "ep_age65", "ep_age17", "ep_disabl"]
    g = g[(g[feats + ["ep_pov"]] >= 0).all(axis=1) & _conus(g.longitude, g.latitude)]
    xy, y = albers_km(g.longitude.to_numpy(), g.latitude.to_numpy()), g.ep_pov
    ll = g[["longitude", "latitude"]].to_numpy(float)
  elif name in ("places", "election"):  # CDC PLACES 2025 county estimates (+ 2024 presidential returns).
    # Core BRFSS measures only: the social-need measures are missing for 11 whole states; KY and PA lack all.
    g = pd.read_csv(d / "places_county_2025.csv")
    ll = g.geolocation.str.extract(r"POINT \(([-\d.]+) ([-\d.]+)\)").astype(float)
    g["lon"], g["lat"] = ll[0], ll[1]
    g = g[_conus(g.lon, g.lat)]
    if name == "places":  # adult obesity prevalence
      feats, y = ["lpa_crudeprev", "csmoking_crudeprev", "access2_crudeprev", "sleep_crudeprev",
                  "binge_crudeprev"], "obesity_crudeprev"
    else:  # county voted Republican in 2024
      e = pd.read_csv(d / "2024_US_County_Level_Presidential_Results.csv")
      g = g.merge(e, left_on="countyfips", right_on="county_fips")
      g["gop_win"] = (g.per_gop > g.per_dem).astype(int)
      g["log_pop"] = np.log(g.totalpopulation)
      feats, y = ["log_pop", "access2_crudeprev", "csmoking_crudeprev", "lpa_crudeprev", "binge_crudeprev",
                  "depression_crudeprev", "checkup_crudeprev"], "gop_win"
    g = g.dropna(subset=feats + [y])
    xy, y = albers_km(g.lon.to_numpy(), g.lat.to_numpy()), g[y]
    ll = g[["lon", "lat"]].to_numpy(float)
    rid = g.countyfips.to_numpy(int)
  else:
    raise ValueError(f"unknown real dataset {name!r}; one of {sorted(REAL)}")
  X, xy, y = g[feats].to_numpy(float), np.asarray(xy, float), np.asarray(y, float)
  if len(y) > MAX_ROWS:
    keep = np.sort(np.random.default_rng(0).choice(len(y), MAX_ROWS, replace=False))
    xy, X, y = xy[keep], X[keep], y[keep]
    ll = None if ll is None else ll[keep]
    rid = None if rid is None else rid[keep]
  out = (xy, X, y, REAL[name], feats) + ((ll,) if lonlat else ()) + ((rid,) if ids else ())
  return out


LOCATION_EMBEDDINGS = ("satclip", "pdfm_lite", "lagx", "outside", "outpc5")


def location_embedding(name: str, kind: str, cache: str | None = None, dims: int = 16):
  """Extra location columns for data.real(name), row-aligned with it.
  satclip: SatCLIP ViT16-L40 (scripts/embed_satclip.py), PCA to `dims` over all rows; lon/lat sets only.
  pdfm_lite: GraphSAGE autoencoder of the covariates over a proximity + similarity graph
    (scripts/embed_pdfm_lite.py, 16 dims).
  lagx: control for pdfm_lite, the plain mean covariates of the 8 nearest locations.
  outside: public county signals (scripts/build_outside_county.py: business mix, urban share, rural-urban code,
    natural amenities, food access, walkability), joined by FIPS; gaps get the state median, then the
    national median. places / election only.
  outpc5: outside, standardized and reduced to 5 principal components (so GWR can fit it).
  All are built from coordinates and covariates only (no target), over all rows."""
  xy, X, _, _, _, ll, rid = real(name, cache, lonlat=True, ids=True)
  xy = np.asarray(xy, float)
  if kind == "outpc5":
    from sklearn.decomposition import PCA
    o = location_embedding(name, "outside", cache)
    return PCA(5, random_state=0).fit_transform((o - o.mean(0)) / (o.std(0) + 1e-12))
  if kind == "outside":
    import pandas as pd
    if rid is None:
      raise ValueError(f"outside signals are county-level; {name} has no county FIPS")
    root = Path(cache) if cache else CACHE
    t = pd.read_csv(root / "outside" / "county_outside.csv", index_col="fips").reindex(rid)
    state = pd.Series(rid // 1000, index=t.index)
    t = t.fillna(t.groupby(state.values).transform("median")).fillna(t.median())
    return t.to_numpy(float)
  if kind == "lagx":
    from sklearn.neighbors import NearestNeighbors
    idx = NearestNeighbors(n_neighbors=9).fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    return np.asarray(X, float)[idx].mean(1)
  d = (Path(cache) if cache else CACHE) / "real"
  f = np.load(d / f"{kind}_{name}.npz")
  key, ref = ("lonlat", ll) if kind == "satclip" else ("xy", xy)
  if ref is None or not np.allclose(f[key], ref):
    raise ValueError(f"{kind}_{name}.npz does not match data.real({name!r}); rebuild it")
  emb = f["emb"]
  if kind == "satclip":
    from sklearn.decomposition import PCA
    emb = PCA(dims, random_state=0).fit_transform(emb)
  return emb
