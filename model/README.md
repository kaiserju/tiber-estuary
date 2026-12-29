# Model-derived time series

Model output of the Tiber estuary simulation (SHYFEM-MPI, Z* vertical coordinate), 1 January 2020 to 31 December 2022, hourly at the points of interest. General conventions (time zone, units, distance definition, coordinates, missing values) are in `../README.md` and apply to every file below.

```
model/
├── README.md
├── water_level/
├── ts_profiles/
└── swi_length/
```

---

## 1. `water_level/`

**Content:** hourly modeled water level at the stations Fiumara, Capo Due Rami and Mezzocammino, and at the virtual stations along the two branches.

**File naming:** `WL_<station>_2020_2022.csv]`

| Column / variable | Description | Unit |
|---|---|---|
| `Time` | Timestamp ([UTC time]) | [%Y%m%d %H:%M:%S] |
| `water_level` | Modeled water level | m 

**Stations**

| Station | Type | Branch | Longitude | Latitude | Distance from mouth (km) |
|---|---|---|---|---|---|
| Fiumara | Observation location | Fiumara | [TO FILL] | [TO FILL] | [TO FILL] |
| Capo Due Rami | Observation location | [TO FILL] | [TO FILL] | [TO FILL] | [TO FILL] |
| Mezzocammino | Observation location | [TO FILL] | [TO FILL] | [TO FILL] | [TO FILL] |
| Virtual stations (Fiumicino branch, Fiumara 1-3) | Model-only | [TO FILL] | [TO FILL] | [TO FILL] | [TO FILL] |

[model values are taken at the node nearest to each station.]

---

## 2. `ts_profiles/`

**Content:** modeled temperature and salinity profiles at the points of interest along the thalweg of each branch.

**File naming:** `[TO FILL: e.g., ts_profile_<branch>_<point>.nc]`

| Variable | Description | Unit | Dimensions |
|---|---|---|---|
| `time` | Timestamp ([TO FILL: time zone]) | [TO FILL] | time |
| `salinity` | Practical salinity | PSU | [TO FILL: time, point, level] |
| `temperature` | Temperature | [°C] | [TO FILL] |
| `level` | Vertical level definition | m |
| `distance` | Distance from the mouth of the branch along the thalweg | [m] | point |
| `lon`, `lat` | Point coordinates | [TO FILL] | point |

**Vertical convention:** Z* coordinate with layers; [TO FILL: layer 0 = surface and the last active layer = bottom]. The bottom value of a profile is the value in the last active (wet) layer at that point and time.

**Points of interest:** [TO FILL: list or table of the points (ID, branch, distance from mouth, longitude, latitude)].

---

## 3. `swi_length/`

**Content:** time series of the salt-wedge intrusion (SWI) length for the Fiumicino and Fiumara branches.

**Definition:** SWI length is the maximum landward extent, measured along the thalweg from the mouth of the branch, at which the bottom salinity exceeds 1 PSU. It is computed with LEALE from the ETICO thalweg (`../geometry/thalweg_*`). Bottom salinity is the maximum salinity in the last active layer.

**File naming:** `[TO FILL: e.g., swi_length_fiumicino_2020_2022.csv, swi_length_fiumara_2020_2022.csv]`

| Column | Description | Unit |
|---|---|---|
| `Latitude` | Latitude of the landward end of the intrusion | [TO FILL: decimal degrees] |
| `Longitude` | Longitude of the landward end of the intrusion | [TO FILL: decimal degrees] |
| `Time` | Timestamp ([TO FILL: time zone]) | [TO FILL: format] |
| `Salinity` | Salinity at that location | PSU |
| `SWI length` | SWI length from the mouth of the branch | m |

[TO FILL: confirm that these column names and units match the delivered files; rename them here if the files differ.]

[TO FILL: sampling interval (hourly?), and how time steps with no salinity above 1 PSU are coded (0, NaN or other).]

---

## 4. Optional: stratification data (only if used in the final paper)

| File | Content |
|---|---|
| `[TO FILL: <branch>_stratification_salinity_2020_2022.csv]` | Surface and bottom salinity, ΔS and mean S at each point (`sal_surface_<id>`, `sal_bottom_<id>`, `delta_S_<id>`, `mean_S_<id>`), in PSU |

---

## 5. Quick-start example

```python
import pandas as pd

# [TO FILL: adjust path, file name and column names]
swi = pd.read_csv("swi_length/swi_length_fiumicino_2020_2022.csv", parse_dates=["Time"])
print(swi["SWI length"].describe())
```
