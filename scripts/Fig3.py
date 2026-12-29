"""
Figure 3 - Vertical profiles of temperature and salinity: model (SHYFEM) vs CTD observations.

Original script created by Júlia Kaiser - Apr/2025
CMCC Foundation - Euro-Mediterranean Center on Climate Change
GOCO - Global Coastal Ocean Division

Paper: "Tidal dynamics and their role in stratification and salinity intrusion in the Tiber estuary"

What the script does
--------------------
1. Reads the CTD observations (coastal campaigns 2020-2021 and the river campaign of 12 May 2022)
   and the SHYFEM-MPI point outputs (nos = scalars, ous = hydrodynamics) at the CTD stations.
2. For each CTD cast, picks the model output closest in time (cast skipped if the difference
   is > 1 h) and extracts the model vertical profile of temperature and salinity.
3. Averages observations and model, per river-plume area (panels G-L) and per coastal area
   (panels A-F; summer only, June-September), on the model vertical levels.
4. Plots temperature (bottom axis) and salinity (top axis) against depth and saves Fig3.eps.

Input files (see CONFIGURATION below)
-------------------------------------
    <COASTAL_CTD_DIRS>/*.csv        coastal CTD casts (one file per campaign)
    <STATION_COORD_FILE>            coastal CTD station list (column 'CodiceStazione')
    <RIVER_CTD_FILE>                river CTD casts (column 'STZ' = station code)
    <MODEL_DIR>/pointout_from_SHYFEMuns_{nos,ous}_<station>_<EXP_ID>.nc

Requirements
------------
    python >= 3.9, numpy, pandas, xarray (+ netCDF4 or h5netcdf), matplotlib
    zstar_utils.py (provides Z_to_Zstar_bathyfix) must be in the same folder or on PYTHONPATH.

Output
------
    <OUT_DIR>/Fig3.eps   (vector EPS, fonts embedded, as requested by the journal)
"""
import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

from zstar_utils import Z_to_Zstar_bathyfix


# =============================================================================
# CONFIGURATION  -  edit the paths below
# =============================================================================
OBS_DIR = 'path/to/observations'                                   # CTD observations
COASTAL_CTD_DIRS = [os.path.join(OBS_DIR, 'CTD_sea', '2020'),
                    os.path.join(OBS_DIR, 'CTD_sea', '2021')]
STATION_COORD_FILE = os.path.join(OBS_DIR, 'CTD_sea', 'Stz_coord.csv')
RIVER_CTD_FILE = os.path.join(OBS_DIR, 'CTD_river', 'CTD_Tiber_river_20220512.csv')

EXP_ID = 'TB12F'                                                    # SHYFEM experiment
MODEL_DIR = 'path/to/model/nc_pointout'                             # point outputs (.nc)
OUT_DIR = 'path/to/figures'                                         # where Fig3.eps is saved

# --- River stations (model point outputs) -------------------------------------------------
RIVER_STATIONS = ['MAG14', 'MAG13', 'MAG12', 'FG27', 'FG26', 'FG25', 'FG24', 'FG23',
                  'FG22', 'FG21', 'FG20', 'FG19', 'FG18', 'FG17', 'FG16', 'FG15']
LEVEL_REFERENCE_STATION = 'MAG14'      # its 'level' axis is used as the vertical grid of all stations

# River-plume areas: station-code prefixes of each area (panels G-L)
RIVER_AREAS = {1: ('FG15', 'FG16', 'FG17'),
               2: ('FG18', 'FG19', 'FG20', 'FG21'),
               3: ('FG22', 'FG23', 'FG24'),
               4: ('FG25', 'FG26'),
               5: ('FG27',),
               6: ('MAG12', 'MAG13', 'MAG14')}

# Coastal areas: station-code prefixes of each area (panels A-F)
COAST_AREAS = {1: ('103', '104', '105'),
               2: ('106', '107'),
               3: ('108', '109', '110')}

# Number of model layers plotted in each river area (panels G-L)
RIVER_MODEL_LAYERS = {1: 9, 2: 11, 3: 8, 4: 10, 5: 10, 6: 22}
# Margin (m) subtracted from the deepest model level when defining the common depth range
# between model and observations (obs. rows plotted), per river area
RIVER_DEPTH_MARGIN = {1: 1, 2: 0, 3: 1, 4: 0, 5: 0, 6: 0}

SUMMER_MONTHS = [6, 7, 8, 9]           # coastal campaigns: only summer casts are used
MAX_TIME_DIFF_H = 1                    # max. |model time - cast time| accepted (hours)
UTC_TO_CET = True                      # model time is in UTC; observations are in CET (UTC+1)

# Z* settings used to build the Z* interfaces of each station (see zstar_utils.py)
ZSTAR_ILYTYP = 3
ZSTAR_HLVMIN = 0.5


# =============================================================================
# HELPERS - READING
# =============================================================================
def read_coastal_ctd():
    """Coastal CTD casts of all campaigns, indexed by time (UTC)."""
    files = []
    for folder in COASTAL_CTD_DIRS:
        files += glob.glob(os.path.join(folder, '*.csv'))
    files.sort()

    frames = []
    for cfile in files:
        df = pd.read_csv(cfile, sep=';')
        df = df.rename(columns={'Year': 'year', 'Month': 'month', 'Day': 'day',
                                'Hour(UTC)': 'hour', 'Min': 'minute'})
        df['time'] = pd.to_datetime(df[['year', 'month', 'day', 'hour', 'minute']])
        frames.append(df[['Station', 'Lat', 'Lon', 'Depth(m)', 'Temperature (°C)',
                          'Salinity (PSU)', 'time']])
    ctd = pd.concat(frames)
    ctd.index = ctd['time']
    return ctd.sort_index()


def read_river_ctd():
    """River CTD casts as a dict {station code without '-': DataFrame indexed by time}."""
    ctd = pd.read_csv(RIVER_CTD_FILE, sep=';')
    ctd.index = pd.to_datetime(ctd[['Year', 'Month', 'Day', 'Hour', 'Minutes']])
    stations = {}
    for code in ctd['STZ'].unique():
        key = code.replace('-', '') if isinstance(code, str) else code
        stations[key] = ctd.loc[ctd['STZ'] == code]
    return stations


def coastal_station_codes():
    """Coastal CTD stations of the three coastal areas ('-' replaced by '_' as in the file names)."""
    codes = pd.read_csv(STATION_COORD_FILE, sep=';')['CodiceStazione'].tolist()
    codes = [code.replace('-', '_') for code in codes]
    prefixes = tuple(p for area in COAST_AREAS.values() for p in area)
    return [code for code in codes if code.startswith(prefixes)]


def area_of(station, areas):
    """Key of the area whose prefix matches `station` (None if no match)."""
    for key, prefixes in areas.items():
        if station.startswith(prefixes):
            return key
    return None


def read_model_station(station, shy_levels):
    """
    Model point output of one station.
    Returns the scalar dataset ('nos'), the model time (UTC -> CET), the Z* interfaces
    [time, levels] and the index of the last active layer.
    """
    nos = xr.open_dataset(os.path.join(
        MODEL_DIR, f'pointout_from_SHYFEMuns_nos_{station}_{EXP_ID}.nc'))
    ous = xr.open_dataset(os.path.join(
        MODEL_DIR, f'pointout_from_SHYFEMuns_ous_{station}_{EXP_ID}.nc'))

    time = pd.to_datetime(nos.variables['time'].data)
    if UTC_TO_CET:
        time = time + pd.Timedelta(hours=1)  # CET = UTC+1

    point_depth = float(ous.variables['total_depth'])
    water_level = np.array(ous.variables['water_level'][:].data)
    # Force the first value to 0 to align the Z* system with the Z system at the surface (Z=0, Z*=0)
    water_level[0] = 0

    _, zstar_interfaces, _ = Z_to_Zstar_bathyfix(shy_levels, point_depth, water_level,
                                                 ZSTAR_ILYTYP, ZSTAR_HLVMIN)
    return {'nos': nos, 'time': time, 'zstar': zstar_interfaces,
            'ind_last': zstar_interfaces.shape[1] - 1}


# =============================================================================
# HELPERS - MODEL / OBSERVATION MATCHING
# =============================================================================
def match_model_time(model_time, obs_time):
    """Index of the model time closest to `obs_time`, its string, and the difference in hours."""
    obs_dt64 = obs_time.to_datetime64()
    model_times = np.array(model_time)
    ind = np.argmin(np.abs(model_times - obs_dt64))
    obs_str = str(obs_dt64)[:-10]
    model_str = str(model_times[ind])[:-10]
    diff_h = abs((datetime.fromisoformat(model_str)
                  - datetime.fromisoformat(obs_str)).total_seconds() / 60 / 60)
    return ind, model_str, diff_h


def cast_profiles(station, obs, model):
    """
    Model and observed profiles of one station, using the first observation time.
    Returns (model_df, obs_df), or None if model and cast are more than MAX_TIME_DIFF_H apart.
    """
    ind_time, model_str, diff_h = match_model_time(model['time'], obs.index[0])
    if diff_h > MAX_TIME_DIFF_H:
        print('Warning: modeltime1 - obstime > 1h. I will not add it to the list!')
        return None

    n = int(model['ind_last'])                 # model layers 0 ... (last active layer - 1)
    nos = model['nos']
    mod = pd.DataFrame()
    mod['temperature'] = nos['temperature'][ind_time, 0:n].data
    mod['salinity'] = nos['salinity'][ind_time, 0:n].data
    mod['level'] = nos['level'][0:n].data
    mod['level_Zstar'] = model['zstar'][ind_time, 0:n]   # kept for reference; not used in the figure
    mod['time'] = [model_str] * n
    mod['point'] = [station] * n

    obs_df = pd.DataFrame()
    obs_df['Temperature (°C)'] = obs['Temperature (°C)' if 'Temperature (°C)' in obs else 'Temp(degC)']
    obs_df['Salinity (PSU)'] = obs['Salinity (PSU)' if 'Salinity (PSU)' in obs else 'Sal(psu)']
    obs_df['Depth(m)'] = obs['Depth(m)']
    obs_df['time'] = obs.index
    obs_df['point'] = [station] * len(obs_df['time'])
    return mod, obs_df


def concat_frames(frames):
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mean_model_profile(model_profiles):
    """Mean model temperature/salinity at each (rounded) model level."""
    levels = np.round(np.unique(model_profiles['level']), 2)
    rounded = np.round(model_profiles['level'], 2)
    out = pd.DataFrame()
    out['temperature'] = [np.mean(model_profiles['temperature'].loc[rounded == lev]) for lev in levels]
    out['salinity'] = [np.mean(model_profiles['salinity'].loc[rounded == lev]) for lev in levels]
    out['level'] = levels
    return out


def mean_obs_profile(obs_profiles, model_mean, n_levels=None):
    """
    Observations averaged in depth bins centred on each model level.
    The first bin starts at 0 m and ends half a layer below the first level; the following bins
    are the level +/- half of the thickness of the layer above (as in the original analysis).

    n_levels : number of bins computed (default: all model levels). Levels beyond it keep NaN.
    """
    levels = model_mean['level']
    thickness = np.diff(levels)
    out = pd.DataFrame()
    out['Depth(m)'] = levels.values
    out['Temperature (°C)'] = np.nan
    out['Salinity (PSU)'] = np.nan
    if n_levels is None:
        n_levels = len(levels)

    for i in range(n_levels):
        if i == 0:
            lim1 = 0
            lim2 = np.round(levels[i] + thickness[i] / 2, 2)
        else:
            lim1 = np.round(levels[i] - thickness[i - 1] / 2, 2)
            lim2 = np.round(levels[i] + thickness[i - 1] / 2, 2)
        in_bin = obs_profiles.loc[(obs_profiles['Depth(m)'] >= lim1) & (obs_profiles['Depth(m)'] < lim2)]
        if not in_bin.empty:
            out.loc[i, 'Temperature (°C)'] = np.mean(in_bin['Temperature (°C)'])
            out.loc[i, 'Salinity (PSU)'] = np.mean(in_bin['Salinity (PSU)'])
    return out


def obs_rows_common_depth(model_mean, obs_mean, margin=0):
    """Rows of `obs_mean` down to the deepest depth common to model and observations."""
    obs_max = obs_mean.dropna()['Depth(m)'].max()
    ind = np.where(model_mean['level'] <= obs_max)[0]
    max_common = np.round(min(model_mean['level'].iloc[ind].max() - margin, obs_max), 1)
    return np.where(obs_mean['Depth(m)'] <= max_common)[0]


def in_months(times, months):
    return times.dt.month.isin(months)


# =============================================================================
# HELPER - PLOTTING
# =============================================================================
def plot_profile_panel(ax, model_mean, obs_mean, rows_model, rows_obs, *, label, label_color,
                       temp_lim, sal_lim, depth_lim, obs_first, show_legend=False):
    """
    One panel: temperature on the bottom axis (blue/cyan) and salinity on the top axis
    (magenta/pink), model dashed and observations solid. Returns the salinity (twin) axis.
    """
    def draw(a, var_model, var_obs, color_model, color_obs, name):
        model_line = lambda: a.plot(model_mean[var_model].iloc[rows_model], model_mean['level'].iloc[rows_model],
                                    '--', linewidth=2, color=color_model, label='Model ' + name)
        obs_line = lambda: a.plot(obs_mean[var_obs].iloc[rows_obs], obs_mean['Depth(m)'].iloc[rows_obs],
                                  '-', linewidth=3, color=color_obs, label='OBS ' + name)
        for line in ((obs_line, model_line) if obs_first else (model_line, obs_line)):
            line()

    # Temperature (bottom x-axis)
    draw(ax, 'temperature', 'Temperature (°C)', 'blue', 'cyan', 'Temp.')
    ax.tick_params(axis='x', colors='blue', labelsize=14)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xlim(*temp_lim)
    ax.set_ylim(*depth_lim)
    ax.yaxis.set_inverted(True)
    ax.grid()
    ax.text(0.05, 0.18, f'({label})', transform=ax.transAxes, fontsize=18, fontweight='bold',
            color=label_color, va='top', bbox=dict(facecolor='white'))

    # Salinity (top x-axis)
    ax_sal = ax.twiny()
    draw(ax_sal, 'salinity', 'Salinity (PSU)', 'magenta', 'pink', 'Sal.')
    ax_sal.tick_params(axis='x', colors='magenta', labelsize=14)
    ax_sal.set_xlim(*sal_lim)

    if show_legend:   # combined legend (temperature + salinity)
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax_sal.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, loc='best', fontsize=14)
    return ax_sal


# =============================================================================
# MAIN
# =============================================================================
def main():
    # -------------------------------------------------------------------------
    # 1. OBSERVATIONS
    # -------------------------------------------------------------------------
    coastal_ctd = read_coastal_ctd()
    river_ctd = read_river_ctd()

    coastal_stations = coastal_station_codes()
    stations = RIVER_STATIONS + coastal_stations

    # -------------------------------------------------------------------------
    # 2. SHYFEM POINT OUTPUTS
    # -------------------------------------------------------------------------
    # Vertical levels of the model (same for all stations)
    ref = xr.open_dataset(os.path.join(
        MODEL_DIR, f'pointout_from_SHYFEMuns_nos_{LEVEL_REFERENCE_STATION}_{EXP_ID}.nc'))
    shy_levels = np.round(ref.variables['level'][:].data, 2)

    model = {}
    for station in stations:
        try:
            model[station] = read_model_station(station, shy_levels)
        except Exception:
            print('Error: ' + station)

    # -------------------------------------------------------------------------
    # 3. RIVER AREAS (panels G-L): model and observed profiles
    # -------------------------------------------------------------------------
    shy_frames = {k: [] for k in RIVER_AREAS}
    obs_frames = {k: [] for k in RIVER_AREAS}
    for station in RIVER_STATIONS:
        obs = river_ctd[station]
        if obs.empty:
            continue
        profiles = cast_profiles(station, obs, model[station])
        if profiles is None:
            continue
        area = area_of(station, RIVER_AREAS)
        shy_frames[area].append(profiles[0])
        obs_frames[area].append(profiles[1])

    shy_river = {k: concat_frames(v) for k, v in shy_frames.items()}
    obs_river = {k: concat_frames(v) for k, v in obs_frames.items()}

    shy_river_mean = {k: mean_model_profile(shy_river[k]) for k in RIVER_AREAS}
    obs_river_mean = {k: mean_obs_profile(obs_river[k], shy_river_mean[k]) for k in RIVER_AREAS}
    rows_obs_river = {k: obs_rows_common_depth(shy_river_mean[k], obs_river_mean[k], RIVER_DEPTH_MARGIN[k])
                      for k in RIVER_AREAS}
    rows_model_river = {k: np.arange(RIVER_MODEL_LAYERS[k]) for k in RIVER_AREAS}

    # -------------------------------------------------------------------------
    # 4. COASTAL AREAS (panels A-F): model and observed profiles (summer only)
    # -------------------------------------------------------------------------
    shy_frames = {k: [] for k in COAST_AREAS}
    obs_frames = {k: [] for k in COAST_AREAS}
    for station in coastal_stations:
        area = area_of(station, COAST_AREAS)
        obs = coastal_ctd.loc[coastal_ctd['Station'] == float(station.replace('_', '.'))]
        if obs.empty:
            continue
        try:
            profiles = cast_profiles(station, obs, model[station])
            if profiles is None:
                continue
            shy_frames[area].append(profiles[0])
            obs_frames[area].append(profiles[1])
        except Exception:
            print('No shyfem result for point: ', station)

    shy_area, obs_area = {}, {}
    for k in COAST_AREAS:
        shy_all, obs_all = concat_frames(shy_frames[k]), concat_frames(obs_frames[k])
        obs_area[k] = obs_all.loc[in_months(obs_all['time'], SUMMER_MONTHS)]
        shy_time = pd.to_datetime(shy_all['time'], format='%Y-%m-%dT%H:%M:%S')
        shy_area[k] = shy_all.loc[in_months(shy_time, SUMMER_MONTHS)]

    shy_area_mean = {k: mean_model_profile(shy_area[k]) for k in COAST_AREAS}
    # NOTE: as in the original analysis, the number of depth bins computed for every coastal
    # area is the number of model levels of area 1.
    n_bins = len(shy_area_mean[1])
    obs_area_mean = {k: mean_obs_profile(obs_area[k], shy_area_mean[k], n_levels=n_bins)
                     for k in COAST_AREAS}

    # -------------------------------------------------------------------------
    # 5. FIGURE
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(8, 3, hspace=0.85, wspace=0.45)

    # --- River panels G-L (lower half of the figure) ---
    # (label, label colour, area, gridspec rows, gridspec column, depth limits)
    river_panels = [('G', 'purple',    1, slice(4, 6), 0, (0, 8)),
                    ('H', 'chocolate', 2, slice(4, 6), 1, (0, 8)),
                    ('I', 'gray',      3, slice(4, 6), 2, (0, 8)),
                    ('J', 'lime',      4, slice(6, 8), 0, (0, 8)),
                    ('K', 'red',       5, slice(6, 8), 1, (0, 8)),
                    ('L', 'blue',      6, slice(6, 8), 2, (0, 20))]
    river_axes = []
    river_sal_axes = []
    for label, color, area, rows, col, depth_lim in river_panels:
        ax = fig.add_subplot(gs[rows, col])
        ax_sal = plot_profile_panel(
            ax, shy_river_mean[area], obs_river_mean[area],
            rows_model_river[area], rows_obs_river[area],
            label=label, label_color=color, temp_lim=(15, 25), sal_lim=(0, 44),
            depth_lim=depth_lim, obs_first=False, show_legend=(label == 'G'))
        river_axes.append(ax)
        river_sal_axes.append(ax_sal)

    # --- Coastal panels A-F (upper half of the figure) ---
    # (label, label colour, area, gridspec rows, gridspec column, depth limits, drop deepest level?)
    coast_panels = [('A', 'cyan', 1, slice(0, 2), 0, (0, 20),    False),
                    ('B', 'gold', 2, slice(0, 2), 1, (0, 20),    False),
                    ('C', 'plum', 3, slice(0, 2), 2, (0, 20),    True),
                    ('D', 'cyan', 1, slice(2, 4), 0, (20, 200),  False),
                    ('E', 'gold', 2, slice(2, 4), 1, (20, 200),  True),
                    ('F', 'plum', 3, slice(2, 4), 2, (20, 200),  True)]
    coast_axes = {}
    coast_sal_axes = {}
    for label, color, area, rows, col, depth_lim, drop_last in coast_panels:
        ax = fig.add_subplot(gs[rows, col])
        sel = slice(None, -1) if drop_last else slice(None)
        coast_sal_axes[label] = plot_profile_panel(
            ax, shy_area_mean[area], obs_area_mean[area], sel, sel,
            label=label, label_color=color, temp_lim=(10, 30), sal_lim=(25, 40),
            depth_lim=depth_lim, obs_first=True, show_legend=(label == 'A'))
        coast_axes[label] = ax

    # --- Move the river panels down (before tight_layout, as in the original script) ---
    offset = -0.05
    for ax in river_axes + river_sal_axes:
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 + offset, pos.width, pos.height])

    plt.tight_layout()

    # --- Shared axis labels (positions computed AFTER tight_layout so they are final) ---
    ax_A, ax_C, ax_D = coast_axes['A'], coast_axes['C'], coast_axes['D']   # coastal group
    ax_G, ax_I, ax_J = river_axes[0], river_axes[2], river_axes[3]         # river group

    pos_A, pos_D = ax_A.get_position(), ax_D.get_position()
    pos_G, pos_J = ax_G.get_position(), ax_J.get_position()

    # Coastal group (A-F)
    x_center = (pos_A.x0 + ax_C.get_position().x1) / 2
    fig.text(x_center, pos_D.y0 - 0.035, 'Temperature [°C]', ha='center', va='top', fontsize=18, color='blue')
    fig.text(x_center, pos_A.y1 + 0.025, 'Salinity [PSU]', ha='center', va='bottom', fontsize=18, color='magenta')
    fig.text(pos_A.x0 - 0.045, (pos_A.y1 + pos_D.y0) / 2, 'Depth [m]', ha='center', va='center',
             rotation=90, fontsize=18)

    # River group (G-L)
    x_center = (pos_G.x0 + ax_I.get_position().x1) / 2
    fig.text(x_center, pos_J.y0 - 0.035, 'Temperature [°C]', ha='center', va='top', fontsize=18, color='blue')
    fig.text(x_center, pos_G.y1 + 0.025, 'Salinity [PSU]', ha='center', va='bottom', fontsize=18, color='magenta')
    fig.text(pos_G.x0 - 0.045, (pos_G.y1 + pos_J.y0) / 2, 'Depth [m]', ha='center', va='center',
             rotation=90, fontsize=18)

    # --- Separator line between the coastal (top) and river (bottom) groups ---
    y_sep = (pos_D.y0 + pos_G.y1) / 2
    fig.add_artist(Line2D([0.02, 0.98], [y_sep, y_sep], transform=fig.transFigure,
                          color='black', linewidth=4.0, linestyle=':'))

    bbox = dict(facecolor='white', edgecolor='none', pad=1)
    fig.text(0.07, y_sep + 0.008, 'COASTAL', ha='center', va='bottom',
             fontsize=22, fontweight='bold', bbox=bbox)
    fig.text(0.06, y_sep - 0.008, 'RIVER', ha='center', va='top',
             fontsize=22, fontweight='bold', bbox=bbox)

    # -------------------------------------------------------------------------
    # 6. EXPORT (Ocean Dynamics): vector EPS with embedded fonts
    # -------------------------------------------------------------------------
    # Sans-serif family required by the journal (Helvetica/Arial); use the first one installed
    wanted = ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']
    installed = {f.name for f in fm.fontManager.ttflist}
    fonts = [f for f in wanted if f in installed] or ['DejaVu Sans']

    # Text objects keep the font chosen when they were created, so apply the family to all of them
    for t in fig.findobj(mtext.Text):
        t.set_fontfamily(fonts)

    os.makedirs(OUT_DIR, exist_ok=True)
    with mpl.rc_context({'ps.fonttype': 42,          # embed TrueType fonts (Type 42)
                         'pdf.fonttype': 42,
                         'font.family': 'sans-serif',
                         'font.sans-serif': fonts}):
        # The file name must be "Fig" + number, e.g. Fig3.eps
        fig.savefig(os.path.join(OUT_DIR, 'Fig3.eps'), format='eps', dpi=600,
                    bbox_inches='tight', pad_inches=0.1,
                    facecolor='w', edgecolor='w', orientation='portrait', transparent=False)
    plt.close(fig)


if __name__ == '__main__':
    main()
