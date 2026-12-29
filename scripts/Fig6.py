"""
Fig. 6 - Spectral content of the water level, atmospheric forcing and river discharge

    (A, B) Power spectra of the modeled water level along the Fiumara thalweg (diurnal band:
           K1, P1, S1; and O1), colored by distance from the river mouth
    (C)    SHYFEM mesh and ECMWF IFS atmospheric grid points
    (D, E) Mean daily cycle (6-hourly) of wind speed and 2-m temperature (+/- 1 std), 2022
    (F, G) Power spectra of wind speed and 2-m temperature (Welch), 2022
    (H, I) Power spectrum of the river discharge at Ripetta, 2020-2022 (and zoom around 1 cpd)
    (J)    Amplitude of the diurnal harmonics (S1, P1, K1) of the river discharge

Author: Julia Kaiser (CMCC Foundation, GOCO Division), 2026
Output: Fig6.eps (vector EPS, embedded fonts, no transparency)

Inputs (see the CONFIGURATION block; adapt the paths to your own folder structure)
    * <SPEC_DIR>/SpecAnaly_<id>.csv   spectra of the modeled water level at each thalweg point
                                      (columns: Freq. [Hz], Power Spectrum)
    * <THALWEG_FILE>                  thalweg points (columns: ID, Distance_from_rivermouth [m])
    * <MESH_FILE>                     SHYFEM mesh (.grd)
    * <ATMOS_DIR>/<year>/<month>/     ECMWF IFS 0.1 deg 6-hourly analysis files (one file per day)
    * <RUNOFF_FILE>                   hourly river discharge at Ripetta (columns: Year, Month, Day,
                                      Hour, River_discharge(m3/s)); NOT distributed with this repository
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib import font_manager as fm
from matplotlib.collections import Collection, QuadMesh
from matplotlib.colors import Normalize, to_rgba
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch
from matplotlib.tri import Triangulation
from mpl_toolkits.basemap import Basemap
from scipy.signal import welch

# =============================================================================
# CONFIGURATION: edit the paths below
# =============================================================================
SPEC_DIR     = 'path/to/data/model/spectra/'                         # SpecAnaly_<id>.csv files
THALWEG_FILE = 'path/to/data/geometry/ThalwegPoints.csv'
MESH_FILE    = 'path/to/mesh/tiber_mesh.grd'
ATMOS_DIR    = 'path/to/atmospheric_forcing/ECMWF_IFS_010/6h/'
RUNOFF_FILE  = 'path/to/observations/portate_Tevere_2005-2025.csv'
OUT_DIR      = 'path/to/figures/'

ATMOS_YEAR = 2022
ATMOS_FILE_PATTERN = '????????-ECMWF---AM0100-MEDATL-b????????_an-fv11.00.nc'

# Atmospheric grid points (indices in the IFS grid): coastal (P1), beginning of the river (P2),
# very inland (P3). They correspond to lat 41.8 and lon 12.2, 12.3 and 12.4.
IY_LAT, IX_LON = 282, slice(872, 875)
STATIONS = ['P1', 'P2', 'P3']
COLORS   = ['blue', 'orange', 'pink']

RUNOFF_PERIOD = ('2020-01-01', '2022-12-31')

# Amplitude of the diurnal harmonics of the river discharge [m3 s-1]
# (harmonic analysis of the discharge series; periods 24.00, 24.07 and 23.93 h)
AMP_DISCHARGE = {'S1': 8.647215, 'P1': 4.404338, 'K1': 3.496608}


# =============================================================================
# FUNCTIONS
# =============================================================================
def read_grd(file_path):
    """Read a GRD file: nodes {id: (lon, lat)} and triangles [(n1, n2, n3, bathymetry)]."""
    points, triangles = {}, []
    with open(file_path, 'r') as file:
        for line in file:
            elements = line.split()
            try:
                if elements[0] == '1':        # node
                    points[int(elements[1])] = (float(elements[3]), float(elements[4]))
                elif elements[0] == '2':      # element
                    triangles.append((int(elements[4]), int(elements[5]), int(elements[6]),
                                      float(elements[7])))
            except (IndexError, ValueError):  # empty or other lines are skipped
                pass
    return points, triangles


def panel_label(ax, text, x=0.05, y=0.93):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=18, fontweight='bold', va='top',
            bbox=dict(facecolor='white'))


# =============================================================================
# 1. ATMOSPHERIC FORCING (ECMWF IFS)
# =============================================================================
base_dir = Path(ATMOS_DIR)
atmos_files = []
for month in range(1, 13):
    atmos_files.extend(sorted((base_dir / str(ATMOS_YEAR) / f'{month:02d}').glob(ATMOS_FILE_PATTERN)))
atmos_files.extend(sorted((base_dir / str(ATMOS_YEAR) / 'month').glob(ATMOS_FILE_PATTERN)))
atmos_files = [str(f) for f in atmos_files]

# IFS grid points (all of them are shown in panel C)
with xr.open_dataset(atmos_files[0]) as grid:
    lon2d, lat2d = np.meshgrid(grid.lon.values, grid.lat.values)
grid_points = np.column_stack([lon2d.ravel(), lat2d.ravel()])


def preprocess(ds):
    return ds[['U10M', 'V10M', 'T2M', 'MSL']].isel(lat=IY_LAT, lon=IX_LON)


ds = xr.open_mfdataset(atmos_files, preprocess=preprocess, combine='nested', concat_dim='time',
                       engine='h5netcdf')

dfs = []                                              # one dataframe per grid point
for i in range(3):
    df = ds[['U10M', 'V10M', 'MSL', 'T2M']].isel(lon=i).to_dataframe()
    df['wind_speed'] = np.sqrt(df['U10M']**2 + df['V10M']**2)
    df['T2M'] = df['T2M'] - 273.15                    # Kelvin -> Celsius
    dfs.append(df)

# =============================================================================
# 2. SHYFEM MESH
# =============================================================================
points, triangles = read_grd(MESH_FILE)
point_index = {pid: i for i, pid in enumerate(points.keys())}     # node id -> zero-based index
coordinates = np.array(list(points.values()))
triangles_array = np.array([[point_index[p1], point_index[p2], point_index[p3]]
                            for p1, p2, p3, _ in triangles])
triangulation = Triangulation(coordinates[:, 0], coordinates[:, 1], triangles=triangles_array)

# =============================================================================
# 3. SPECTRA OF THE MODELED WATER LEVEL ALONG THE FIUMARA THALWEG
# =============================================================================
spectra = {}
for file in sorted(glob.glob(SPEC_DIR + 'SpecAnaly_*.csv')):
    point_id = os.path.basename(file)[len('SpecAnaly_'):-4]
    spectra[point_id] = pd.read_csv(file).drop(columns='Unnamed: 0')

thalweg = pd.read_csv(THALWEG_FILE).drop(columns='Unnamed: 0')
thalweg_ARA = thalweg.loc[thalweg['ID'].str.startswith('ARA')].reset_index()   # Fiumara points
distances = thalweg_ARA['Distance_from_rivermouth'].values / 1000              # [km]

cmap = plt.get_cmap('plasma_r')
norm = Normalize(vmin=distances.min(), vmax=distances.max())


def plot_water_level_spectra(ax):
    """Spectrum of each thalweg point (period in hours), colored by distance from the river mouth."""
    for i in range(len(thalweg_ARA) - 1, -1, -1):
        point_id = thalweg_ARA['ID'][i]
        distance = thalweg_ARA.loc[thalweg_ARA['ID'] == point_id, 'Distance_from_rivermouth'].iloc[0] / 1000
        ax.plot(1. / spectra[point_id]['Freq. [Hz]'], spectra[point_id]['Power Spectrum'],
                linewidth=4, color=cmap(norm(distance)))


# =============================================================================
# 4. RIVER DISCHARGE SPECTRUM
# =============================================================================
runoff = pd.read_csv(RUNOFF_FILE, skiprows=[62089])          # one corrupted line is skipped
runoff.index = pd.to_datetime(runoff[['Year', 'Month', 'Day', 'Hour']])
runoff = runoff[['River_discharge(m3/s)']][RUNOFF_PERIOD[0]:RUNOFF_PERIOD[1]]

signal = runoff['River_discharge(m3/s)'].values
signal = signal - np.mean(signal)
freq_q, psd_q = welch(signal, fs=24, window='hann', nperseg=2048, detrend='linear', scaling='density')

# =============================================================================
# 5. FIGURE
# =============================================================================
fig = plt.figure(figsize=(16, 14))
gs = fig.add_gridspec(4, 4, hspace=0.30, wspace=0.30)

# --- (A) Diurnal band: K1, P1, S1 --------------------------------------------
ax1 = fig.add_subplot(gs[0, 0:2])
plot_water_level_spectra(ax1)
ax1.set_xlabel('Period [Hours]', fontsize=14)
ax1.set_ylabel('PSD [m$^2$]', fontsize=14)
ax1.set_ylim(0, 7)
ax1.set_xlim(23.75, 24.25)
ax1.axvline(x=23.93, color='darkgreen', linewidth=1.5, linestyle='--', label='K1')
ax1.axvline(x=24.07, color='mediumseagreen', linewidth=1.5, linestyle='--', label='P1')
ax1.axvline(x=24.0, color='purple', linewidth=1.5, linestyle='--', label='S1')
ax1.legend(fontsize=12)
ax1.grid(alpha=.3)
panel_label(ax1, '(A)')

# --- (B) O1 band ---------------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 2:4])
plot_water_level_spectra(ax2)
cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax2)
cbar.set_label('Distance from\nriver mouth [km]', fontsize=14)
ax2.set_xlabel('Period [Hours]', fontsize=14)
ax2.set_ylim(0, 1)
ax2.set_xlim(25.75, 26.0)
ax2.axvline(x=25.82, color='aquamarine', linewidth=1.5, linestyle='--', label='O1')
ax2.grid(alpha=.3)
ax2.legend(fontsize=12)
panel_label(ax2, '(B)')

# --- (C) SHYFEM mesh and atmospheric grid points ------------------------------
ax3 = fig.add_subplot(gs[1:3, 0:2])
bmap = Basemap(llcrnrlat=41.5, urcrnrlat=42.0, llcrnrlon=11.9, urcrnrlon=12.5,
               rsphere=(6378137.00, 6356752.3142), resolution='f', area_thresh=0.05,
               projection='cyl', ax=ax3)
ax3.tripcolor(triangulation, np.full(len(triangles), np.nan), cmap='bwr', edgecolors='k',
              linewidth=0.1)                                                   # SHYFEM mesh
bmap.drawparallels(np.arange(40., 55., 0.2), labels=[1, 0, 0, 0], linewidth=1.5, dashes=[2, 4], fontsize=14)
bmap.drawmeridians(np.arange(10., 15., 0.2), labels=[0, 0, 0, 1], linewidth=1.5, dashes=[2, 4], fontsize=14)

ax3.plot(grid_points[:, 0], grid_points[:, 1], 'o', color='green', markersize=6)   # IFS grid points
for lon, color in zip((12.2, 12.3, 12.4), COLORS):                                 # P1, P2, P3
    ax3.plot(lon, 41.8, 'o', color=color, markersize=8)
ax3.plot(12.418333, 41.808333, '*', markersize=8, color='deepskyblue', label='Mezzocammino')
ax3.plot(12.279166, 41.781944, '*', markersize=8, color='red', label='Capo due Rami')
ax3.plot(12.255555, 41.746388, '*', markersize=8, color='magenta', label='Fiumara')
panel_label(ax3, '(C)')

# --- (D-G) Mean daily cycle and spectra of wind speed and temperature ---------
variables = ['wind_speed', 'T2M']
ylabels = {'wind_speed': r'Wind speed [m s$^{-1}$]', 'T2M': 'Temperature [°C]'}
hours = [0, 6, 12, 18]
fs = 24 / 6                                            # 6-hourly data: 4 samples per day

ax4 = fig.add_subplot(gs[1, 2]); ax5 = fig.add_subplot(gs[1, 3])
ax6 = fig.add_subplot(gs[2, 2]); ax7 = fig.add_subplot(gs[2, 3])

for var, ax_top, ax_bot in zip(variables, (ax4, ax5), (ax6, ax7)):
    # Top: mean +/- standard deviation for each synoptic hour
    for df, label, color in zip(dfs, STATIONS, COLORS):
        means = np.array([df.loc[df.index.hour == h, var].mean() for h in hours])
        stds = np.array([df.loc[df.index.hour == h, var].std() for h in hours])
        ax_top.plot(hours, means, '-o', lw=2, color=color, label=label)
        ax_top.fill_between(hours, means - stds, means + stds, alpha=.2, color=color)
    ax_top.set_ylabel(ylabels[var])
    ax_top.set_xticks(hours)
    ax_top.set_xticklabels(['00', '06', '12', '18'])
    ax_top.grid(alpha=.3)

    # Bottom: Welch power spectrum (the dashed line marks 1 cycle per day)
    ax_bot.axvline(1, color='k', ls='--', lw=1.0)
    for df, label, color in zip(dfs, STATIONS, COLORS):
        signal = df[var].values - np.mean(df[var].values)
        freq, psd = welch(signal, fs=fs, window='hann', nperseg=256, detrend='linear')
        ax_bot.semilogy(freq, psd, lw=2, color=color, label=label)
    ax_bot.set_xlim(0, 2)
    ax_bot.set_ylim(0, 1000)
    ax_bot.grid(alpha=.3)
    ax_bot.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_bot.set_xticklabels(['0', '0.5', '1.0', '1.5', '2.0'])
    if var == 'wind_speed':
        ax_bot.set_ylabel('PSD [(m$^2$/s$^2$)/cpd]', fontsize=14)
    else:
        ax_bot.set_ylabel('PSD [°C$^2$/cpd]', fontsize=14)

# Common x-labels of the 2 x 2 panels
fig.canvas.draw()
for left, right, text in ((ax4, ax5, 'Hour of the day'), (ax6, ax7, 'Frequency (cycles/day)')):
    b0, b1 = left.get_position(), right.get_position()
    fig.text((b0.x0 + b1.x1) / 2, b0.y0 - 0.02, text, ha='center', va='top', fontsize=14)

for ax, text in zip((ax4, ax5, ax6, ax7), ('(D)', '(E)', '(F)', '(G)')):
    panel_label(ax, text)

# --- (H) River discharge spectrum ----------------------------------------------
ax8 = fig.add_subplot(gs[3, 0:2])
ax8.plot(freq_q, psd_q, lw=3, color='magenta', label='River Discharge')
ax8.grid(alpha=.3)
ax8.set_xlabel('Frequency (cycles/day)', fontsize=14)
ax8.set_ylabel('PSD [(m$^6$/s$^2$)/cpd]', fontsize=14)
ax8.legend(fontsize=14, loc='upper right', frameon=True)
ax8.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
ax8.set_ylim(0, 100000)
ax8.set_xlim(0, 2)
panel_label(ax8, '(H)')

# --- (I) Zoom around 1 cycle per day -------------------------------------------
ax9 = fig.add_subplot(gs[3, 2:3])
ax9.plot(freq_q, psd_q, lw=3, color='magenta', label='River Discharge')
ax9.grid(alpha=.3)
ax9.set_xlabel('Frequency (cycles/day)', fontsize=14)
ax9.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
ax9.set_xlim(0.75, 1.25)
ax9.set_ylim(0, 4500)
ax9.legend(fontsize=10, loc='upper right', frameon=True)
panel_label(ax9, '(I)')

# Arrow connecting the peak at 1 cycle per day (H) to the zoom (I)
ypeak = psd_q[np.argmin(np.abs(freq_q - 1.0))]
fig.add_artist(ConnectionPatch(xyA=(1.0 + 0.05, ypeak), coordsA=ax8.transData,
                               xyB=(1.0 - 0.05, ypeak - 500), coordsB=ax9.transData,
                               arrowstyle='->', mutation_scale=18, lw=2, color='k'))

# --- (J) Amplitude of the diurnal harmonics of the river discharge ----------------
ax10 = fig.add_subplot(gs[3, 3:4])
ymax = 10                                              # y-axis limit; axvline heights are axes fractions
ax10.axvline(x=0.9972621, ymin=0, ymax=AMP_DISCHARGE['P1'] / ymax, color='mediumseagreen', linewidth=3.0, label='T = 24.07 h')
ax10.axvline(x=1.0027379, ymin=0, ymax=AMP_DISCHARGE['K1'] / ymax, color='darkgreen', linewidth=3.0, label='T = 23.93 h')
ax10.axvline(x=1.000, ymin=0, ymax=AMP_DISCHARGE['S1'] / ymax, color='purple', linewidth=3.0, label='T = 24.00 h')
ax10.set_xlabel('Frequency (cycles/day)', fontsize=14)
ax10.set_ylabel(r'Harm. Amplitude [m$^{3}$ s$^{-1}$]', fontsize=14)
ax10.set_xlim(0.96, 1.03)
ax10.set_ylim(0, ymax)
ax10.legend(fontsize=10, ncols=1, loc='upper left', frameon=True)
panel_label(ax10, '(J)', x=0.80)
ax10.grid(alpha=.3)

plt.tight_layout()

# =============================================================================
# 6. EXPORT (journal requirements: vector EPS, embedded fonts, no transparency)
# =============================================================================
wanted = ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']
have = {f.name for f in fm.fontManager.ttflist}
fonts = [f for f in wanted if f in have][:1] or ['DejaVu Sans']       # first installed family
for t in fig.findobj(mtext.Text):
    t.set_fontfamily(fonts)


def blend_on_white(color, alpha=1.0):
    """Colour with alpha -> opaque colour on white (EPS has no transparency)."""
    r, g, b, a0 = to_rgba(color)
    if a0 <= 0:                                       # 'none' stays 'none'
        return (r, g, b, 0.0)
    a = a0 * alpha
    return (a * r + 1 - a, a * g + 1 - a, a * b + 1 - a, 1.0)


for ln in fig.findobj(Line2D):
    alpha = ln.get_alpha()
    if alpha is not None and alpha < 1:
        c = blend_on_white(ln.get_color(), alpha)
        ln.set_color(c); ln.set_markerfacecolor(c); ln.set_markeredgecolor(c); ln.set_alpha(None)
for obj in fig.findobj(Collection):                   # facecolors already contain the artist alpha
    fc = [blend_on_white(c) for c in obj.get_facecolor()]
    ec = [blend_on_white(c) for c in obj.get_edgecolor()]
    obj.set_alpha(None)
    if fc:
        obj.set_facecolor(fc)
    if ec:
        obj.set_edgecolor(ec)
for p in fig.findobj(Patch):
    fc, ec = blend_on_white(p.get_facecolor()), blend_on_white(p.get_edgecolor())
    p.set_alpha(None)
    p.set_facecolor(fc); p.set_edgecolor(ec)

# Keep only the visible part of each long line (plus one neighbour on each side): smaller file
for ax in fig.axes:
    x0, x1 = sorted(ax.get_xlim())
    for ln in ax.get_lines():
        try:
            x = np.asarray(ln.get_xdata(orig=False), dtype=float)
            y = np.asarray(ln.get_ydata(orig=False), dtype=float)
        except (TypeError, ValueError):
            continue
        if x.size < 200 or x.size != y.size:
            continue
        inside = (x >= x0) & (x <= x1)
        keep = inside | np.roll(inside, 1) | np.roll(inside, -1)
        if keep.sum() < x.size:
            ln.set_data(x[keep], y[keep])
    for c in ax.collections:                          # colour-bar gradient: no hairlines between strips
        if isinstance(c, QuadMesh):
            c.set_edgecolor('face'); c.set_antialiased(False)

out_file = os.path.join(OUT_DIR, 'Fig6.eps')          # the journal requires "Fig" + number
with mpl.rc_context({'ps.fonttype': 42, 'pdf.fonttype': 42,
                     'font.family': 'sans-serif', 'font.sans-serif': fonts}):
    fig.savefig(out_file, format='eps', dpi=600, facecolor='w', edgecolor='w',
                orientation='portrait', transparent=False, bbox_inches='tight', pad_inches=0.04)

print(f'Saved {out_file} ({os.path.getsize(out_file) / 1e6:.1f} MB)')
plt.close(fig)
