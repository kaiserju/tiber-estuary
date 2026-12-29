"""
Fig. 8 - July 2022 event: salt-wedge intrusion (SWI) length, density stratification,
wind and water level in the Tiber estuary.

Panels
    (A) River discharge at Ripetta and modeled SWI length (Fiumara and Fiumicino)
    (B, C) Hovmoller diagrams of |delta rho| (daily means), Fiumicino and Fiumara branches
    (D) Wind speed and direction (ECMWF IFS, nearest grid point to the Fiumara station)
    (E) Modeled water level and its non-astronomical (low-frequency) component
    (F, G) As (B, C), hourly, zoomed on the 7-10 July event

Author: Julia Kaiser (CMCC Foundation, GOCO Division), 2026
Output: Fig8.eps (vector EPS, embedded fonts, no transparency)

Inputs (see the CONFIGURATION block; adapt the paths to your own folder structure)
    * <STRAT_DIR>/{fiumara,fiumicino}_stratification_20220628_20220802.csv
          hourly surface-bottom density difference (columns: time, delta_rho_<id>, ...)
    * <STRAT_DIR>/{fiumara,fiumicino}_bottomsal.csv
          hourly bottom salinity (columns: time, bottom_salinity_<id>, Distance_from_rivermouth_<id>)
    * <SWI_DIR>/SWIleght-{Fiumara,Fiumicino}_from_LEALE_202001-202309.csv
          SWI length time series computed with LEALE (columns: Time, SWI length [m], ...)
    * <RUNOFF_FILE>   hourly river discharge at Ripetta (columns: Year, Month, Day, Hour,
          River_discharge(m3/s)); observations are NOT distributed with this repository
    * <WL_POINT_FILE> modeled water level at the Fiumara station (NetCDF, SHYFEM output)
    * <WIND_DIR>      ECMWF IFS 0.1 deg, 6-hourly analysis files (one file per day)
"""
import os

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import matplotlib.text as mtext
from matplotlib import font_manager as fm
from matplotlib.collections import Collection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.signal import butter, filtfilt
from scipy.spatial import cKDTree
import cmocean
from matplotlib_map_utils.core.north_arrow import north_arrow

# =============================================================================
# CONFIGURATION: edit the paths below
# =============================================================================
STRAT_DIR     = 'path/to/data/model/stratification/'   # stratification + bottom-salinity csv files
SWI_DIR       = 'path/to/data/model/swi_length/'       # LEALE SWI-length csv files
RUNOFF_FILE   = 'path/to/observations/portate_Tevere_2005-2025.csv'
WL_POINT_FILE = 'path/to/data/model/water_level/pointout_Fiumara_station.nc'
WIND_DIR      = 'path/to/atmospheric_forcing/ECMWF_IFS_010/6h/2022/07/'
OUT_DIR       = 'path/to/figures/'

WIND_FILE_PATTERN = '{d0}-ECMWF---AM0100-MEDATL-b{d1}_an-fv11.00.nc'  # d0, d1 = YYYYMMDD
WIND_U_VAR, WIND_V_VAR = 'U10M', 'V10M'

# Station used for the wind time series (Fiumara station)
STATION_LAT, STATION_LON = 41.740433, 12.232894

# Distance of the bifurcation from the river mouth along each branch [m]
BIFURCATION_FIUMARA   = 7516
BIFURCATION_FIUMICINO = 5285

# Time windows
EVENT_START, EVENT_END = '2022-07-07', '2022-07-10'   # event highlighted in yellow
PLOT_START,  PLOT_END  = '2022-07-01', '2022-07-21'   # period shown in panels A-E

# Contour levels of |delta rho| [kg m-3]
LEVELS_RHO = np.arange(0, 36, 2)

# =============================================================================
# 1. LOAD DATA
# =============================================================================
def read_csv_with_time_index(path, time_col='time'):
    """Read a csv file and use its time column as a DatetimeIndex."""
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df[time_col])
    return df


# --- Stratification (delta rho) and bottom salinity, hourly
fiumara_strat     = read_csv_with_time_index(STRAT_DIR + 'fiumara_stratification_20220628_20220802.csv')
fiumara_bottsal   = read_csv_with_time_index(STRAT_DIR + 'fiumara_bottomsal.csv')
fiumicino_strat   = read_csv_with_time_index(STRAT_DIR + 'fiumicino_stratification_20220628_20220802.csv')
fiumicino_bottsal = read_csv_with_time_index(STRAT_DIR + 'fiumicino_bottomsal.csv')

# Distance of each analysis point from the river mouth [km]
dist_fiumara   = fiumara_bottsal.filter(like='Distance_from_rivermouth').iloc[0].values / 1000.0
dist_fiumicino = fiumicino_bottsal.filter(like='Distance_from_rivermouth').iloc[0].values / 1000.0

# --- SWI length from LEALE
swi_fiumara   = read_csv_with_time_index(SWI_DIR + 'SWIleght-Fiumara_from_LEALE_202001-202309.csv', 'Time')
swi_fiumicino = read_csv_with_time_index(SWI_DIR + 'SWIleght-Fiumicino_from_LEALE_202001-202309.csv', 'Time')

# --- River discharge at Ripetta (one corrupted line is skipped, see the original file)
runoff = pd.read_csv(RUNOFF_FILE, skiprows=[62089])
runoff.index = pd.to_datetime(runoff[['Year', 'Month', 'Day', 'Hour']])
runoff = runoff['River_discharge(m3/s)']

# --- Modeled water level at the Fiumara station
ous = xr.open_dataset(WL_POINT_FILE)
wl_time = pd.to_datetime(ous.variables['time'][:].data)
df_WL = pd.DataFrame({'eta': ous.variables['water_level'][:].data}, index=wl_time).sort_index()
df_WL = df_WL['2020-01':'2023-09']                  # skip the spin-up period
df_WL['eta'] = df_WL['eta'] - df_WL['eta'].mean()   # remove the mean

# Butterworth filter (4th order, 48 h cutoff, zero phase shift): low-frequency
# (non-astronomical) component of the water level
cutoff_h = 48
fs = 1.0                                            # sampling frequency [cycles per hour]
b, a = butter(N=4, Wn=(1.0 / cutoff_h) / (0.5 * fs), btype='low', analog=False)
df_WL['WL_lowfreq'] = filtfilt(b, a, df_WL['eta'])

# --- Wind (ECMWF IFS) at the grid point nearest to the station
days = pd.date_range('2022-07-01', '2022-07-31')
wind_files = [WIND_DIR + WIND_FILE_PATTERN.format(d0=d.strftime('%Y%m%d'),
                                                  d1=(d + pd.Timedelta(days=1)).strftime('%Y%m%d'))
              for d in days]
ds = xr.open_mfdataset(wind_files, combine='by_coords')

lon2d, lat2d = np.meshgrid(ds.lon.values, ds.lat.values)
tree = cKDTree(np.column_stack([lon2d.ravel(), lat2d.ravel()]))
_, idx = tree.query([STATION_LON, STATION_LAT])
iy, ix = np.unravel_index(idx, lon2d.shape)

wind_time = ds.time.values
wind_u = ds[WIND_U_VAR][:, iy, ix].values
wind_v = ds[WIND_V_VAR][:, iy, ix].values
wind_speed = np.sqrt(wind_u**2 + wind_v**2)

# =============================================================================
# 2. PREPARE |delta rho| MATRICES [time, distance]
# =============================================================================
def prepare_matrices(strat, bottsal, resample_daily):
    """Return time vector and |delta rho| matrix, dropping the first 3 and last 2 time steps."""
    bs = bottsal.filter(like='bottom_salinity')
    st = strat.filter(like='delta_rho_')
    if resample_daily:
        bs = bs.resample('D').mean()
        st = st.resample('D').mean()
    time_vec = pd.to_datetime(bs.index)[3:-2]
    return time_vec, np.abs(st.values[3:-2, :])


# Daily means (panels B, C); the last 10 days are not shown
t_fiumicino_d, rho_fiumicino_d = prepare_matrices(fiumicino_strat, fiumicino_bottsal, True)
t_fiumara_d,   rho_fiumara_d   = prepare_matrices(fiumara_strat,   fiumara_bottsal,   True)
t_fiumicino_d, rho_fiumicino_d = t_fiumicino_d[:-10], rho_fiumicino_d[:-10, :]
t_fiumara_d,   rho_fiumara_d   = t_fiumara_d[:-10],   rho_fiumara_d[:-10, :]

# Hourly values (panels F, G)
t_fiumicino_h, rho_fiumicino_h = prepare_matrices(fiumicino_strat, fiumicino_bottsal, False)
t_fiumara_h,   rho_fiumara_h   = prepare_matrices(fiumara_strat,   fiumara_bottsal,   False)

# =============================================================================
# 3. FIGURE
# =============================================================================
def plot_hovmoller(ax, dist, time_vec, rho, xlim, ylim, bifurcation_m, day_interval,
                   panel_label, mark_event=False):
    """Hovmoller diagram of |delta rho| with the 10 and 20 kg m-3 contours."""
    cf = ax.contourf(dist, time_vec, rho, levels=LEVELS_RHO, cmap=cmocean.cm.dense, extend='max')
    for level in (10.0, 20.0):
        cs = ax.contour(dist, time_vec, rho, levels=[level], colors='black', linewidths=1.5)
        ax.clabel(cs, fmt=f'{int(level)} [kg/m³]', fontsize=10)
    cb = plt.colorbar(cf, ax=ax, extend='upper')
    cb.set_label('|Δρ| [kg/m³]', fontsize=16)
    cb.ax.tick_params(labelsize=12)

    ax.set_xlabel('Distance from river mouth [km]', fontsize=16)
    ax.yaxis.set_major_locator(mdates.DayLocator(interval=day_interval))
    ax.yaxis.set_major_formatter(mdates.DateFormatter('%d/%b'))
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim(*xlim)
    ax.set_ylim(pd.to_datetime(ylim[0]), pd.to_datetime(ylim[1]))
    ax.axvline(x=bifurcation_m / 1000, color='red', linestyle='--', linewidth=2, label='Bifurcation')
    if mark_event:
        ax.axhspan(pd.Timestamp(EVENT_START), pd.Timestamp(EVENT_END), facecolor='None', edgecolor='yellow')
    ax.text(0.03, 0.93, panel_label, transform=ax.transAxes, fontsize=18, fontweight='bold',
            va='top', bbox=dict(facecolor='white'))


def mark_event_window(ax):
    """Yellow band highlighting the event."""
    ax.axvspan(pd.Timestamp(EVENT_START), pd.Timestamp(EVENT_END), facecolor='yellow', alpha=0.3,
               edgecolor='yellow')


fig = plt.figure(figsize=(16, 18))
gs = fig.add_gridspec(10, 2, hspace=0.75, wspace=0.15)

# --- (A) River discharge and SWI length -------------------------------------
ax1 = fig.add_subplot(gs[0:2, 0:2])
color_q = 'gray'
q = runoff[PLOT_START:PLOT_END]
ax1.fill_between(q.index, q, color=color_q, alpha=0.2, edgecolor=color_q)
ax1.plot(q, '-', color=color_q)
ax1.set_ylabel('River Discharge [m³/s]', fontsize=14, color=color_q)
ax1.set_yticks(np.arange(0, 400 + 50, 50))
ax1.set_ylim(0, 400)
ax1.tick_params(axis='y', labelcolor=color_q)
ax1.xaxis.set_major_locator(mdates.DayLocator(interval=3))
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%d/%b'))
mark_event_window(ax1)
ax1.text(0.01, 0.93, '(A)', transform=ax1.transAxes, fontsize=18, fontweight='bold', va='top',
         bbox=dict(facecolor='white'))

ax11 = ax1.twinx()
color_fiumara, color_fiumicino = 'green', 'lime'
ax11.plot(swi_fiumara[PLOT_START:PLOT_END]['SWI length [m]'] / 1000, '-', linewidth=2,
          color=color_fiumara, label='Fiumara')
ax11.plot(swi_fiumicino[PLOT_START:PLOT_END]['SWI length [m]'] / 1000, '-', linewidth=2,
          color=color_fiumicino, label='Fiumicino')
ax11.set_ylabel('SWI Length [km]', fontsize=14, color=color_fiumara)
ax11.set_ylim(0, 11)
ax11.set_yticks(np.arange(0, 11 + 1, 1))
ax11.tick_params(axis='y', labelcolor=color_fiumara)
ax11.legend(fontsize=14)

# --- (B, C) Daily |delta rho| ----------------------------------------------
ax2 = fig.add_subplot(gs[2:4, 0:1])
plot_hovmoller(ax2, dist_fiumicino, t_fiumicino_d, rho_fiumicino_d, xlim=(0, 6.0),
               ylim=(PLOT_START, PLOT_END), bifurcation_m=BIFURCATION_FIUMICINO,
               day_interval=3, panel_label='(B)', mark_event=True)

ax3 = fig.add_subplot(gs[2:4, 1:2])
plot_hovmoller(ax3, dist_fiumara, t_fiumara_d, rho_fiumara_d, xlim=(0, 23.3),   # end of Fiumara branch
               ylim=(PLOT_START, PLOT_END), bifurcation_m=BIFURCATION_FIUMARA,
               day_interval=3, panel_label='(C)', mark_event=True)

# --- (F, G) Hourly |delta rho|, 7-10 July ----------------------------------
ax4 = fig.add_subplot(gs[8:10, 0:1])
plot_hovmoller(ax4, dist_fiumicino, t_fiumicino_h, rho_fiumicino_h, xlim=(0, 6.0),
               ylim=(EVENT_START, EVENT_END), bifurcation_m=BIFURCATION_FIUMICINO,
               day_interval=1, panel_label='(F)')

ax5 = fig.add_subplot(gs[8:10, 1:2])
plot_hovmoller(ax5, dist_fiumara, t_fiumara_h, rho_fiumara_h, xlim=(0, 23.3),
               ylim=(EVENT_START, EVENT_END), bifurcation_m=BIFURCATION_FIUMARA,
               day_interval=1, panel_label='(G)')

# --- (D) Wind speed and direction -------------------------------------------
ax6 = fig.add_subplot(gs[4:6, 0:2])
mark_event_window(ax6)

ARROW_LEN = 0.50                                   # constant arrow length (direction only)
theta = np.arctan2(wind_v, wind_u)
u_arrow, v_arrow = ARROW_LEN * np.cos(theta), ARROW_LEN * np.sin(theta)
n = slice(0, 85)                                   # 1 July 00:00 to 22 July (6-hourly)
ev = slice(24, 36)                                 # arrows during the event (in red)
quiver_kw = dict(angles='xy', scale_units='xy', scale=0.4, pivot='middle', width=0.003,
                 headwidth=3, headlength=4, headaxislength=4.0, clip_on=True)

ax6.plot(wind_time[n], wind_speed[n], color='black', lw=2)
ax6.quiver(wind_time[n], np.zeros(len(wind_time[n])), u_arrow[n], v_arrow[n], color='black', **quiver_kw)
ax6.quiver(wind_time[ev], np.zeros(len(wind_time[ev])), u_arrow[ev], v_arrow[ev], color='red', **quiver_kw)

north_arrow(ax6, location='upper left', scale=0.20)

ax6.set_ylabel('Wind speed [m/s]', fontsize=16)
ax6.set_ylim(-1.2, 14)
ax6.grid(linestyle='--', linewidth=0.5, alpha=0.4)
ax6.tick_params(labelsize=12)
ax6.xaxis.set_major_locator(mdates.DayLocator())
ax6.xaxis.set_major_formatter(mdates.DateFormatter('%d/%b'))
plt.setp(ax6.get_xticklabels(), rotation=45, ha='right')
ax6.text(0.95, 0.93, '(D)', transform=ax6.transAxes, fontsize=18, fontweight='bold', va='top',
         bbox=dict(facecolor='white'))

# --- (E) Water level ---------------------------------------------------------
ax7 = fig.add_subplot(gs[6:8, 0:2])
wl = df_WL[PLOT_START:PLOT_END]
ax7.plot(wl['eta'], '-', color='blue', linewidth=3, label='WL')
ax7.plot(wl['WL_lowfreq'], '-', color='deepskyblue', linewidth=4, label='WL - Non-Astronomical')
mark_event_window(ax7)
ax7.set_ylabel('Water Level [m]', fontsize=16)
ax7.legend(frameon=False, fontsize=16)
ax7.tick_params(labelsize=12)
ax7.xaxis.set_major_locator(mdates.DayLocator(interval=2))
ax7.xaxis.set_major_formatter(mdates.DateFormatter('%d/%b'))
ax7.set_ylim(-0.4, 0.4)
ax7.grid(linestyle='--', linewidth=0.5, alpha=0.4)
plt.setp(ax7.get_xticklabels(), rotation=45, ha='right')
ax7.text(0.95, 0.93, '(E)', transform=ax7.transAxes, fontsize=18, fontweight='bold', va='top',
         bbox=dict(facecolor='white'))

plt.tight_layout()

# =============================================================================
# 4. EXPORT (journal requirements: vector EPS, embedded fonts, no transparency)
# =============================================================================
# Sans-serif family required by the journal (Helvetica/Arial); first one installed
wanted = ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']
installed = {f.name for f in fm.fontManager.ttflist}
fonts = [f for f in wanted if f in installed] or ['DejaVu Sans']

fig.canvas.draw()

# Fonts (includes contour labels, tick labels, colorbar labels and the north-arrow text)
for t in fig.findobj(mtext.Text):
    t.set_fontfamily(fonts)


# EPS has no transparency: replace each alpha by the equivalent opaque colour on white
def blend_on_white(color, alpha):
    return tuple(alpha * np.array(mcolors.to_rgb(color)) + (1 - alpha) * np.ones(3))


for o in list(fig.findobj(Line2D)):                      # grid lines
    alpha = o.get_alpha()
    if alpha is not None and alpha < 1:
        o.set_color(blend_on_white(o.get_color(), alpha))
        o.set_alpha(None)

for o in list(fig.findobj(Patch)):                       # axvspan / axhspan polygons
    alpha = o.get_alpha()
    if alpha is not None and alpha < 1:
        fc, ec = o.get_facecolor(), o.get_edgecolor()
        o.set_alpha(None)
        if fc[3] > 0:
            o.set_facecolor(blend_on_white(fc[:3], alpha))
        if ec[3] > 0:
            o.set_edgecolor(blend_on_white(ec[:3], alpha))

for o in list(fig.findobj(Collection)):                  # fill_between (river discharge band)
    alpha = o.get_alpha()
    if alpha is None or alpha >= 1:
        continue
    fc, ec = o.get_facecolor(), o.get_edgecolor()
    o.set_alpha(None)
    if len(fc):
        o.set_facecolor([blend_on_white(c[:3], alpha) for c in fc])
    if len(ec):
        o.set_edgecolor([blend_on_white(c[:3], alpha) for c in ec])

for lg in fig.findobj(Legend):
    lg.get_frame().set_alpha(1)

out_file = os.path.join(OUT_DIR, 'Fig8.eps')             # the journal requires "Fig" + number
with mpl.rc_context({'ps.fonttype': 42, 'pdf.fonttype': 42,
                     'font.family': 'sans-serif', 'font.sans-serif': fonts}):
    fig.savefig(out_file, format='eps', dpi=600, facecolor='w', edgecolor='w',
                orientation='portrait', transparent=False, bbox_inches='tight', pad_inches=0.04)

print(f'Saved {out_file} ({os.path.getsize(out_file) / 1e6:.1f} MB)')
plt.close(fig)
