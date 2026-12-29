"""
Figure 2 - Estuary geometry along the thalweg: exponential (e-folding) fits of depth, width and
cross-sectional area versus distance from the river mouth.
    (A) ln(depth)   (B) ln(width)   (C) ln(area)
Fits: INO branch (black), ARA branch split in three zones (light green, orange, pink).

Original script created by Júlia Kaiser (CMCC Foundation - GOCO Division)

Paper: "Tidal dynamics and their role in stratification and salinity intrusion in the Tiber estuary"

Method
------
1. Cross sections: for each thalweg point, the section defined by two limit points (CROSSSEC_LIMITS_FILE)
   is sampled at 4 points by linear interpolation of the (fixed) model bathymetry. Width = length of the
   section, mean depth = mean of the sampled depths, area = width x mean depth (column 'Area2').
   The table is saved once (CROSS_SECTION_TABLE) and re-used on later runs.
2. For each branch/zone, ln(y) is regressed against distance (km): ln(y) = ln(y0) - x/L, so that the
   e-folding (convergence) length is L = -1/slope (km).
3. The figure shows ln(depth), ln(width) and ln(area) with their fits.

Input files (see CONFIGURATION below)
-------------------------------------
    THALWEG_FILE          thalweg points: columns 'ID', 'Distance_from_rivermouth' (m), ...
                          (rows 0-6 = INO1-INO7, rows 7-24 = ARA1-ARA18)
    CROSSSEC_LIMITS_FILE  end points of each cross section: columns 'ID', 'Longitude', 'Latitude'
    OUS_FILE              any SHYFEM hydrodynamic output file of the run (only the static mesh and
                          bathymetry are read: latitude, longitude, total_depth)
    CROSS_SECTION_TABLE   cross-section table (written by this script if it does not exist)

Requirements
------------
    python >= 3.9, numpy, pandas, scipy, matplotlib
    netCDF4 and pyproj (only needed to build the cross-section table)

Output
------
    <OUT_DIR>/Fig2.eps   (vector EPS, fonts embedded, as requested by the journal)
"""
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib import font_manager as fm
from scipy.stats import linregress


# =============================================================================
# CONFIGURATION  -  edit the paths below
# =============================================================================
THALWEG_FILE = 'path/to/ThalwegPoints.csv'
CROSSSEC_LIMITS_FILE = 'path/to/CrossSec_ThalwegPoints.csv'
OUS_FILE = 'path/to/model/output_ous.nc'
CROSS_SECTION_TABLE = 'path/to/EfoldingLength_CrossSectionalArea_ThalwegPoints.csv'
OUT_DIR = 'path/to/figures'                      # where Fig2.eps is saved

CROSSSEC_IDS = ['INO' + str(i) for i in range(1, 8)] + ['ARA' + str(i) for i in range(1, 19)]
N_SECTION_POINTS = 4                             # points sampled along each cross section
UTM_CRS = 'EPSG:32633'                           # UTM 33N, used to compute distances in metres

# Rows of THALWEG_FILE belonging to each branch
INO_ROWS = list(range(0, 7))
ARA_ROWS = list(range(7, 25))
# Zones of the ARA branch (positions within ARA_ROWS; the point 6 belongs to both zone 1 and zone 2)
ARA_ZONES = {'ARA1': slice(0, 7), 'ARA2': slice(6, 13), 'ARA3': slice(13, None)}

# Variables: name -> (table column, y label, y limits)
VARIABLES = [('Depth', 'AvgBathymetry', 'ln(Depth) [m]', (1.0, 2.5)),
             ('Width', 'ChannelWidth', 'ln(Width) [m]', (3.0, 6.0)),
             ('Area', 'Area2', 'ln(Area) [m²]', (5.0, 8.0))]


# =============================================================================
# HELPERS - CROSS SECTIONS
# =============================================================================
def build_cross_section_interpolated(lon, lat, values, lon1, lat1, lon2, lat2, npoints=100):
    """
    Interpolate `values` (defined at the mesh nodes lon, lat) along the segment A(lon1, lat1) - B(lon2, lat2).

    Returns lon_sec, lat_sec (geographic), x_sec, y_sec (UTM, m), s_dist (distance along the section, m)
    and values_sec (interpolated values; 1-D or 2-D [time, npoints] as `values`).
    """
    from pyproj import Transformer
    from scipy.interpolate import griddata

    # 1. Cartesian coordinates
    transformer = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    x, y = transformer.transform(lon, lat)
    x1, y1 = transformer.transform(lon1, lat1)
    x2, y2 = transformer.transform(lon2, lat2)

    # 2. Segment AB (parametric)
    s = np.linspace(0, 1, npoints)
    x_sec = x1 + s * (x2 - x1)
    y_sec = y1 + s * (y2 - y1)
    lon_sec = lon1 + s * (lon2 - lon1)           # linear interpolation in lon/lat
    lat_sec = lat1 + s * (lat2 - lat1)
    s_dist = s * np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    # 3. Interpolation
    points = np.column_stack((x, y))
    if values.ndim == 1:
        values_sec = griddata(points, values, (x_sec, y_sec), method='linear')
    elif values.ndim == 2:
        values_sec = np.array([griddata(points, values[t], (x_sec, y_sec), method='linear')
                               for t in range(values.shape[0])])
    else:
        raise ValueError("values must be 1D or 2D")
    return lon_sec, lat_sec, x_sec, y_sec, s_dist, values_sec


def compute_cross_section_table():
    """Width, mean depth and cross-sectional area of the section of each thalweg point."""
    import netCDF4 as nc

    limits = pd.read_csv(CROSSSEC_LIMITS_FILE)
    with nc.Dataset(OUS_FILE) as fu:
        latitude = fu.variables['latitude'][:].data
        longitude = fu.variables['longitude'][:].data
        bathymetry = fu.variables['total_depth'][:].data

    trapezoid = getattr(np, 'trapezoid', None) or np.trapz
    rows = []
    for section_id in CROSSSEC_IDS:
        # The two end points of the section are the first two IDs starting with `section_id`
        matches = [s for s in limits['ID'] if s.startswith(section_id)]
        a = limits.loc[limits['ID'] == matches[0]].iloc[0]
        b = limits.loc[limits['ID'] == matches[1]].iloc[0]

        # Only the fixed bathymetry is used here (sea surface height is not added)
        lon_sec, lat_sec, _, _, s_dist, depth_sec = build_cross_section_interpolated(
            longitude, latitude, bathymetry,
            a['Longitude'], a['Latitude'], b['Longitude'], b['Latitude'], npoints=N_SECTION_POINTS)

        rows.append({'ID': section_id,
                     'Longitude': np.nanmean(lon_sec),
                     'Latitude': np.nanmean(lat_sec),
                     'Area': trapezoid(depth_sec, s_dist),               # integral of depth along the section
                     'Area2': s_dist[-1] * np.nanmean(depth_sec),        # width x mean depth (used in the paper)
                     'AvgBathymetry': np.nanmean(depth_sec),
                     'ChannelWidth': s_dist[-1]})                        # total length of the section
    return pd.DataFrame(rows)


def load_cross_section_table():
    if not os.path.exists(CROSS_SECTION_TABLE):
        table = compute_cross_section_table()
        table.to_csv(CROSS_SECTION_TABLE, index=False)
    return pd.read_csv(CROSS_SECTION_TABLE)


# =============================================================================
# HELPERS - E-FOLDING FITS
# =============================================================================
def fit_efolding(distance_km, values):
    """
    Exponential fit  value(x) = value0 * exp(-x/L)   <=>   ln(value) = ln(value0) - x/L
    Returns L (km), slope, intercept and R^2 of the regression of ln(value) on distance.
    """
    distance_km = np.asarray(distance_km)
    values = np.asarray(values)
    mask = np.isfinite(distance_km) & np.isfinite(values) & (values > 0)
    reg = linregress(distance_km[mask], np.log(values[mask]))
    return {'L': -1.0 / reg.slope, 'slope': reg.slope, 'intercept': reg.intercept, 'r2': reg.rvalue ** 2}


# =============================================================================
# MAIN
# =============================================================================
def main():
    # -------------------------------------------------------------------------
    # 1. DATA
    # -------------------------------------------------------------------------
    thalweg = pd.read_csv(THALWEG_FILE)
    del thalweg['Unnamed: 0']
    table = load_cross_section_table()           # rows in the same order as the thalweg points

    dist_km = thalweg['Distance_from_rivermouth'].values / 1000
    values = {name: np.array(table[column]) for name, column, _, _ in VARIABLES}

    ino = np.array(INO_ROWS)
    ara = np.array(ARA_ROWS)
    zones = {'INO': ino, **{name: ara[sl] for name, sl in ARA_ZONES.items()}}

    # -------------------------------------------------------------------------
    # 2. E-FOLDING FITS (distance in km)
    # -------------------------------------------------------------------------
    fits = {(name, zone): fit_efolding(dist_km[rows], values[name][rows])
            for name, _, _, _ in VARIABLES for zone, rows in zones.items()}

    summary = pd.DataFrame(
        [{'variable': name, 'zone': zone, 'L [km]': fit['L'], 'slope': fit['slope'],
          'intercept': fit['intercept'], 'R2': fit['r2']} for (name, zone), fit in fits.items()])
    print('\nE-folding lengths (distance from the river mouth in km)')
    print(summary.round(4).to_string(index=False))

    # -------------------------------------------------------------------------
    # 3. FIGURE
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(8, 8))
    axes = [fig.add_subplot(3, 1, i) for i in (1, 2, 3)]

    # Range of the fitted line of each zone: INO from min to max distance, ARA zones from first to last point
    fit_range = {'INO': (np.min(dist_km[ino]), np.max(dist_km[ino])),
                 **{name: (dist_km[rows][0], dist_km[rows][-1]) for name, rows in zones.items() if name != 'INO'}}
    fit_color = {'INO': 'black', 'ARA1': 'lightgreen', 'ARA2': 'orange', 'ARA3': 'pink'}

    for panel, (ax, (name, _, ylabel, ylim)) in enumerate(zip(axes, VARIABLES)):
        ln_y = np.log(values[name])
        d_ara = dist_km[ara]
        y_ara = ln_y[ara]

        # INO branch: points and fit
        ax.plot(dist_km[ino], ln_y[ino], 'o', color='grey')
        if panel == 2:
            ax.set_xlabel('Distance from river mouth [km]', fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.5, 24)
        ax.grid()
        fit = fits[(name, 'INO')]
        xfit = np.linspace(*fit_range['INO'], 100)
        ax.plot(xfit, fit['intercept'] + fit['slope'] * xfit, '--', color='black')

        # ARA branch: points coloured by zone (the point shared by zones 1 and 2 has an orange halo) ...
        ax.plot(d_ara[0:6], y_ara[0:6], 'o', color='lightgreen')
        ax.plot(d_ara[6:7], y_ara[6:7], 'o', markersize=8, color='orange')
        ax.plot(d_ara[6:7], y_ara[6:7], 'o', markersize=6, color='lightgreen')
        ax.plot(d_ara[7:13], y_ara[7:13], 'o', color='orange')
        ax.plot(d_ara[13:], y_ara[13:], 'o', color='pink')

        # ... and the fit of each zone
        for zone in ARA_ZONES:
            fit = fits[(name, zone)]
            xfit = np.linspace(*fit_range[zone], 100)
            ax.plot(xfit, fit['intercept'] + fit['slope'] * xfit, '--', color=fit_color[zone])

    for ax, letter in zip(axes, ['(A)', '(B)', '(C)']):
        ax.text(0.92, 0.90, letter, fontsize=14, transform=ax.transAxes, va='top', fontweight='bold',
                bbox=dict(facecolor='white'))

    plt.tight_layout()

    # -------------------------------------------------------------------------
    # 4. EXPORT (Ocean Dynamics): vector EPS with embedded fonts
    # -------------------------------------------------------------------------
    # Sans-serif family required by the journal (Helvetica/Arial); use the first one installed
    wanted = ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']
    installed = {f.name for f in fm.fontManager.ttflist}
    fonts = [f for f in wanted if f in installed] or ['DejaVu Sans']
    for t in fig.findobj(mtext.Text):            # text keeps the font it had at creation
        t.set_fontfamily(fonts)

    os.makedirs(OUT_DIR, exist_ok=True)
    with mpl.rc_context({'ps.fonttype': 42, 'pdf.fonttype': 42,
                         'font.family': 'sans-serif', 'font.sans-serif': fonts}):
        # The file name must be "Fig" + number
        fig.savefig(os.path.join(OUT_DIR, 'Fig2.eps'), format='eps', dpi=600,
                    facecolor='w', edgecolor='w', orientation='portrait',
                    transparent=False, bbox_inches=None, pad_inches=0.1)
    plt.close(fig)


if __name__ == '__main__':
    main()
