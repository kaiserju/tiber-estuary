# tiber-estuary
Data and analysis scripts supporting the paper Kaiser, J., Verri, G., Santos da Costa, V., Bonamano, S., Viola, F., Piermattei, V. (2026). Tidal dynamics and their role in stratification and saltwater intrusion in the Tiber estuary. [DOI to be added after publication]

Contact: Júlia Kaiser, CMCC Foundation – Euro-Mediterranean Center on Climate Change (julia.kaiser@cmcc.it)

About the study
The paper uses a 3D unstructured-grid river–sea model of the bifurcated, microtidal Tiber estuary (Traiano Canal/Fiumicino and Fiumara Grande/Fiumara branches, Tyrrhenian Sea, Italy) to investigate tidal propagation, saltwater intrusion (SWI) and water-column stratification. The model is SHYFEM-MPI Z* (Shallow water HYdrodynamic Finite Element Model with MPI parallelization and Z* vertical coordinates). The simulation covers January 2020 to December 2022 and is evaluated against water-level observations and temperature–salinity (T–S) profiles.

This repository contains the derived data series and the scripts used to produce the figures and tables of the paper.

**What is and is not in this repository:**

**Included**
Model-derived time series used in the paper (water level, T–S profiles at the points of interest, SWI length).
The thalweg coordinates of both branches.
The scripts used to generate the figures and tables.

**Not included**
Complete 3D model output - Not stored here because of storage and data-sharing constraints; available from the corresponding author on request.
River discharge and water-level observations - Publicly available in near real time through the AEGIS platform of the Lazio Region: https://temporeale.regione.lazio.it/aegis/map/map2d. Station details are given in Online Resource 1 of the paper.
Coastal and along-river CTD profiles - Presented in Bonamano et al. (2024).
ETICO (EstuarIO Thalweg Identification Code) - https://github.com/CMCC-Foundation/ETICO
LEALE (Lightweight Estuarine sAline Length Estimator) - https://github.com/CMCC-Foundation/LEALE

Repository structure
.
├── README.md
├── environment.yml         # software environment used for the scripts
├── data/
│   ├── README.md           # detailed description of every file (variables, units, time zone)
│   ├── model/
│   │   ├── water_level/    # hourly modeled water level at Fiumara, Capo due Rami,
│   │   │                   # Mezzocammino and at the virtual stations
│   │   ├── ts_profiles/    # modeled temperature and salinity profiles at the points of interest
│   │   └── swi_length/     # SWI length time series for the Fiumicino and Fiumara branches
│   └── geometry/
│       └── thalweg_*       # thalweg coordinates of both branches
├── scripts/                # scripts used per figure/table

**Data description**
Detailed descriptions of the files, including variable names, units, time zone, station coordinates and the period covered, are in data/README.md.

**Key conventions used in the paper and in the data**
The simulation period is January 2020 to December 2022, with hourly output at the points of interest.
Distances from the river mouth are measured along the thalweg from the mouth of each branch.
SWI length is computed with LEALE from the thalweg identified with ETICO (see the paper for the criterion used).
Salinity is expressed in practical salinity units (PSU), as in the paper.

Forcing and model inputs (summary)
Oceanic boundary conditions: MFSeas5 system (Copernicus Marine Service Mediterranean Sea Physics Analysis and Forecast product, MEDSEA_ANALYSISFORECAST_PHY_006_013).
Atmospheric forcing: 0.1° × 0.1° operational analysis of the IFS of ECMWF, as used by the MFS.
Tides: Oregon State University (OSU) Tidal Prediction Software (OTPS).
Upstream boundary: observed hourly river discharge at the Ripetta station, with zero salinity.

**How to cite**
If you use these data or scripts, please cite both the paper and the archived release of this repository:

Kaiser, J., Verri, G., Santos da Costa, V., Bonamano, S., Viola, F., Piermattei, V. (2026). Tidal dynamics and their role in stratification and saltwater intrusion in the Tiber estuary. [DOI to be added after publication]

Kaiser, J. et al. (2026). [tiber-estuary] (Version [v1.0]) [Data set].

**Funding**
This work was supported by the Horizon Europe project FOCCUS (Grant Agreement No. 101133911).

**Acknowledgements and contact**
For questions about the data or scripts, contact julia.kaiser@cmcc.it.
