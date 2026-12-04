"""Outside signals per US county from public files (no Esri subscription), for places / election.

cd ~/GWorkspace/geo-fm && uv run --with pandas --with openpyxl --with xlrd python scripts/build_outside_county.py
Reads data/cache/outside/ (sources in docs/datasets.md), writes data/cache/outside/county_outside.csv
(fips + feature columns); geofm.data.location_embedding(name, "outside") joins it by county FIPS.
Leakage rule: nothing derived from CDC PLACES / BRFSS (obesity) or from election returns.
"""

from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent.parent / "data" / "cache" / "outside"

# Census County Business Patterns 2022: establishment shares (est is never suppressed; emp often is)
c = pd.read_csv(D / "cbp" / "cbp22co.txt", dtype={"fipstate": str, "fipscty": str, "naics": str})
c["fips"] = (c.fipstate + c.fipscty).astype(int)
est = c.pivot_table(index="fips", columns="naics", values="est", aggfunc="sum")
CBP = {"fast_food": "722513", "full_service_rest": "722511", "bars": "722410", "fitness": "713940", "grocery": "445110",
       "convenience": "445120", "religious": "813110", "manufacturing": "31----", "mining": "21----"}
cbp = pd.DataFrame({k: est.get(v, pd.Series(0, index=est.index)).fillna(0) / est["------"] for k, v in CBP.items()})
cbp["establishments"] = est["------"]

# Census 2020 urban / rural by county
u = pd.read_excel(D / "2020_UA_COUNTY.xlsx", dtype={"STATE": str, "COUNTY": str})
u = pd.DataFrame({"fips": (u.STATE + u.COUNTY).astype(int), "pct_urban": u.POPPCT_URB.astype(float),
                  "log_pop_density": np.log1p(u.POPDEN_COU.astype(float)), "pop2020": u.POP_COU.astype(float)}).set_index("fips")

# USDA ERS Rural-Urban Continuum Codes 2023 (long format)
r = pd.read_csv(D / "Ruralurbancontinuumcodes2023.csv", encoding="latin1")
r = r[r.Attribute == "RUCC_2023"].astype({"Value": float}).set_index("FIPS")["Value"].rename("rucc_2023")

# USDA ERS Natural Amenities Scale (lower 48): z-scores of the six components and the scale
n = pd.read_excel(D / "natamenf_1_.xls", header=None, skiprows=105).iloc[:, [0, 14, 15, 16, 17, 18, 19, 20]]
n.columns = ["fips", "jan_temp_z", "jan_sun_z", "jul_temp_z", "jul_hum_z", "topog_z", "water_z", "amenity_scale"]
n = n.dropna(subset=["fips"]).astype(float).astype({"fips": int}).set_index("fips")

# USDA ERS Food Access Research Atlas 2019 (tracts): population-weighted county shares
f = pd.read_csv(D / "fara" / "Food Access Research Atlas.csv", low_memory=False)
f["fips"] = f.CensusTract // 1_000_000
for col in ("lapop1share", "lapop10share", "lahunv1share"):
  f[col] = pd.to_numeric(f[col], errors="coerce")
f["snap_share"] = pd.to_numeric(f.TractSNAP, errors="coerce") / f.OHU2010.replace(0, np.nan)
w = f.Pop2010.astype(float)
fara = f.groupby("fips").apply(lambda g: pd.Series({
    k: np.average(g[k].fillna(0), weights=w[g.index] + 1e-9) for k in ("lapop1share", "lapop10share", "lahunv1share", "snap_share")}),
    include_groups=False)

parts = [cbp, u, r, n, fara]
walk = D / "epa_walkability_county.csv"  # optional: built from the EPA Smart Location service (slow server)
if walk.exists():
  e = pd.read_csv(walk, dtype={"STATEFP": str, "COUNTYFP": str})
  e["fips"] = (e.STATEFP + e.COUNTYFP).astype(int)
  parts.append(e.set_index("fips")[["walk_index", "intersection_density", "employment_mix"]])
out = pd.concat(parts, axis=1)
out["est_per_1k"] = 1000 * out.pop("establishments") / out.pop("pop2020")
out.index.name = "fips"
dead = [c for c in out if out[c].nunique() < 2]
assert not dead, f"constant columns (a NAICS code missing from this CBP vintage?): {dead}"
out.to_csv(D / "county_outside.csv")
print(out.shape, "missing per column:", out.isna().sum().to_dict())
