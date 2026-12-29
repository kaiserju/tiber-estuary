"""
Fig. 4 - Validation of the modeled water level against observations (2020-2022)

Stations: Fiumara, Capo Due Rami and Mezzocammino
    (A, C, E) Time series of observed and modeled water level (mean removed)
    (B, D, F) Probability density functions of observed and modeled water level
    (G, H, I) Amplitudes of the main tidal constituents (observations x model)

Tidal harmonic analysis: t_tide (Python port, https://github.com/moflaher/ttide_py),
main constituents M2, S2, N2, K2, K1, O1, P1, Q1 (SNR > 2).

Author: Julia Kaiser (CMCC Foundation, GOCO Division), 2025
Output: Fig4.eps (vector EPS, embedded fonts, no transparency)

Inputs (see the CONFIGURATION block; adapt the paths to your own folder structure)
    * <MODEL_DIR>/pointout_from_SHYFEMuns_ous_<point>_<experiment>.nc
          SHYFEM-MPI output at the station nodes (hourly)
    * <OBS_DIR>/<station>_WaterLevel_QC.csv
          quality-controlled observed water level (columns: Time, QC WaterLevel, flag_qc).
          Observations are NOT distributed with this repository.
"""
import os

import numpy as np
import pandas as pd
import xarray as xr
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import matplotlib.text as mtext
from matplotlib import font_manager as fm
from matplotlib.collections import PolyCollection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from ttide import t_tide

# =============================================================================
# CONFIGURATION: edit the paths below
# =============================================================================
EXPERIMENT = 'TB12F'
MODEL_DIR  = 'path/to/data/model/water_level/'            # SHYFEM point-output files
OBS_DIR    = 'path/to/observations/WL/'                   # quality-controlled observations
OUT_DIR    = 'path/to/figures/'

PERIOD = ('2020-01', '2022-12')                           # period analyzed in the paper
CONSTITUENTS = ['M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1']
MODEL_LAT = 41.0                                          # latitude used for the model harmonic analysis

# name: label in the figure; point: SHYFEM point id; obs_file: observation file;
# lat: station latitude (used for the harmonic analysis of the observations).
# The order below is the order of the figure rows (A-B, C-D, E-F) and columns (G, H, I).
STATIONS = [
    dict(name='Fiumara',       point='Fiumara',      obs_file='Fiumara_WaterLevel_QC.csv',      lat=41.746388),
    dict(name='Capo Due Rami', point='C2Rami',       obs_file='CapodueRami_WaterLevel_QC.csv',  lat=41.781944),
    dict(name='Mezzocammino',  point='Mezzocammino', obs_file='Mezzocammino_WaterLevel_QC.csv', lat=41.808333),
]


# =============================================================================
# FUNCTIONS
# =============================================================================
def select_pairs(obs, model):
    """Keep only the period with both observations and model results (inner join, no NaN)."""
    return pd.merge(obs, model, how='inner', left_index=True, right_index=True).dropna()


def fill_small_gaps(df, freq='1h', max_gap_hours=3):
    """Linearly interpolate (in time) gaps no longer than max_gap_hours on a regular time axis."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq=freq)
    df = df.reindex(full_index)                       # introduces NaNs where gaps exist
    return df.interpolate(method='time', limit=max_gap_hours, limit_direction='both')


def get_longest_continuous_period(df, freq='1h'):
    """Return the longest segment of df without time gaps (and its start and end times)."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    new_segment = df.index.to_series().diff() != pd.Timedelta(freq)
    new_segment.iloc[0] = True                        # the first value always starts a segment
    _, df_longest = max(df.groupby(new_segment.cumsum()), key=lambda g: len(g[1]))
    return df_longest, df_longest.index[0], df_longest.index[-1]


def tidal_analysis(eta, station, lat, snr_threshold=2):
    """
    Harmonic analysis with t_tide, keeping the constituents with SNR > snr_threshold.

    eta : pandas.Series of regular (gap-free) water level with a DatetimeIndex
    Returns a DataFrame (constituent, amplitude [m], phase [deg], snr, fu) sorted by amplitude.
    """
    eta = eta.sort_index()
    dt = (eta.index[1] - eta.index[0]).total_seconds() / 3600     # time step [h]
    tide = t_tide(eta.values - np.mean(eta.values), dt=dt, lat=lat, synth=snr_threshold, out_style=None)

    mask = tide['snr'] > snr_threshold
    names = [c.decode().strip() if isinstance(c, bytes) else str(c).strip() for c in tide['nameu'][mask]]
    tidecon = tide['tidecon'][mask]
    harmonics = pd.DataFrame({'constituent': names,
                              'amplitude': tidecon[:, 0].astype(float),
                              'phase_deg': tidecon[:, 2].astype(float),
                              'snr': tide['snr'][mask].astype(float),
                              'fu': tide['fu'][mask].astype(float)})
    harmonics = harmonics.sort_values(by='amplitude', ascending=False).reset_index(drop=True)

    # M4/M2 amplitude ratio (tidal asymmetry): ~0 symmetric tide; > 0.15 strong asymmetry
    A = harmonics.set_index('constituent')['amplitude']
    if 'M2' in A and 'M4' in A:
        print(f'{station}: M4/M2 = {A["M4"] / A["M2"]:.3f}')
    else:
        print(f'{station}: M2 or M4 not found in the constituents')
    return harmonics


def amplitude(harmonics, constituent):
    """Amplitude of a constituent (NaN if it was not detected)."""
    row = harmonics.loc[harmonics['constituent'] == constituent, 'amplitude']
    return row.values[0] if len(row) else np.nan


# =============================================================================
# 1. OBSERVATIONS
# =============================================================================
obs = {}
for st in STATIONS:
    df = pd.read_csv(OBS_DIR + st['obs_file'])
    df.index = pd.to_datetime(df['Time'])
    df = df.dropna()
    obs[st['name']] = df.loc[df['flag_qc'] == 1]      # only QC = 1 (good data)

# Observations aligned in one table for the time-series comparison. NOTE: the table
# takes its time axis from the first station assigned (Capo Due Rami), and the other
# stations are aligned to it, i.e. they are kept only where Capo Due Rami has valid data.
wl = pd.DataFrame()
for name in ['Capo Due Rami', 'Mezzocammino', 'Fiumara']:
    wl[[name]] = obs[name][['QC WaterLevel']]

# =============================================================================
# 2. MODEL (SHYFEM) AT THE STATION NODES
# =============================================================================
model = {}
for st in STATIONS:
    ous = xr.open_dataset(MODEL_DIR + f"pointout_from_SHYFEMuns_ous_{st['point']}_{EXPERIMENT}.nc")
    model[st['name']] = pd.DataFrame({'water_level': ous.variables['water_level'][:].data},
                                     index=pd.to_datetime(ous.variables['time'].data))

# =============================================================================
# 3. TIME SERIES AND PDFs: concomitant observations x model (mean removed)
# =============================================================================
paired = {}
for st in STATIONS:
    name = st['name']
    shy = model[name].copy()
    shy.index = shy.index + pd.Timedelta(hours=1)     # 1 h shift between model time stamps and observations
    pair = select_pairs(shy, wl[[name]].dropna())
    pair['water_level'] = pair['water_level'] - pair['water_level'].mean()   # water level around 0
    pair[name] = pair[name] - pair[name].mean()
    paired[name] = pair[PERIOD[0]:PERIOD[1]]

# =============================================================================
# 4. HARMONIC ANALYSIS (same period for observations and model)
# =============================================================================
amp_obs, amp_mod = {}, {}
for st in STATIONS:
    name = st['name']

    # --- Observations: fill gaps <= 3 h, then use the longest continuous period
    o = obs[name][PERIOD[0]:PERIOD[1]][['QC WaterLevel']]
    o = fill_small_gaps(o, freq='1h', max_gap_hours=3).dropna()
    o_ha, start, end = get_longest_continuous_period(o, freq='1h')
    h_obs = tidal_analysis(o_ha['QC WaterLevel'], station=name + ' (OBS)', lat=st['lat'])

    # --- Model: same period as the observations (spin-up skipped, data until Sept/2023)
    m = model[name].sort_index()['2020-01':'2023-09']
    m = m[str(start):str(end)]
    m = m.rename(columns={'water_level': 'eta'})
    m['eta'] = m['eta'] - m['eta'].mean()
    m = m.drop_duplicates()
    m = fill_small_gaps(m[['eta']], freq='1h', max_gap_hours=3).dropna()
    m_ha, _, _ = get_longest_continuous_period(m, freq='1h')
    h_mod = tidal_analysis(m_ha['eta'], station=name + ' (Model)', lat=MODEL_LAT)

    amp_obs[name] = [amplitude(h_obs, c) for c in CONSTITUENTS]
    amp_mod[name] = [amplitude(h_mod, c) for c in CONSTITUENTS]

# =============================================================================
# 5. FIGURE
# =============================================================================
tick_dates = [pd.Timestamp(d) for d in ('2020-01-01', '2020-07-01', '2021-01-01', '2021-07-01',
                                        '2022-01-01', '2022-07-01', '2023-01-01')]
label_box = dict(facecolor='white')


def panel_label(ax, text, x=0.05, y=0.9):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=18, fontweight='bold', va='top', bbox=label_box)


def plot_timeseries(ax, name, label, ylabel=None, date_labels=False):
    """Observed (red) and modeled (blue, dashed) water level."""
    ax.plot(paired[name][name], '-', color='red', linewidth=2.5, label=f'{name} - OBS')
    ax.plot(paired[name]['water_level'], '--', color='blue', linewidth=2, label=f'{name} - Model')
    ax.legend(fontsize=14, ncols=1)
    ax.set_ylim(-1, 6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xticks(tick_dates)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%b/%y' if date_labels else ''))
    ax.grid(alpha=.3)
    panel_label(ax, label)


def plot_pdf(ax, name, label, xlabel='', ylabel=''):
    """Probability density function of observed (filled) and modeled (dashed) water level."""
    sns.kdeplot(data=paired[name][name], ax=ax, linewidth=4, color='red', shade=True, legend=False)
    sns.kdeplot(data=paired[name]['water_level'], ax=ax, linestyle='--', linewidth=2, color='blue',
                shade=False, legend=False)
    ax.legend([f'{name} - OBS', f'{name} - Model'], fontsize=14)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_ylim(0, 4.0)
    ax.set_xlim(-1.5, 1.5)
    ax.grid(alpha=.3)
    panel_label(ax, label)


def plot_amplitudes(ax, name, label, ylabel=None):
    """Amplitude of the main tidal constituents: observations (red) x model (blue)."""
    x = np.arange(len(CONSTITUENTS))
    ax.bar(x - 0.2, amp_obs[name], color='red', edgecolor='black', width=0.4, label=f'{name} - OBS')
    ax.bar(x + 0.2, amp_mod[name], color='blue', edgecolor='black', width=0.4, label=f'{name} - Model')
    ax.set_ylim(0, 0.12)
    ax.set_xlim(-1, len(CONSTITUENTS) + 0.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(CONSTITUENTS)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend(fontsize=14, ncols=1, loc='upper right')
    ax.grid(axis='y', alpha=.3)
    panel_label(ax, label, x=0.85, y=0.80)


fig = plt.figure(figsize=(18, 16))
gs = fig.add_gridspec(5, 6, hspace=0.30, wspace=0.45)

# --- (A-F) time series and PDFs, one row per station -------------------------
rows = [
    # station, row, label ts, label pdf, ts ylabel, pdf xlabel, pdf ylabel, dates on the x-axis
    ('Fiumara',       0, '(A)', '(B)', None,              '',                 '',                                False),
    ('Capo Due Rami', 1, '(C)', '(D)', 'Water Level [m]', '',                 'Probability Density [m$^{-1}$]', False),
    ('Mezzocammino',  2, '(E)', '(F)', None,              'Water Level [m]',  '',                                True),
]
for name, r, lab_ts, lab_pdf, ts_ylabel, pdf_xlabel, pdf_ylabel, dates in rows:
    plot_timeseries(fig.add_subplot(gs[r, 0:3]), name, lab_ts, ylabel=ts_ylabel, date_labels=dates)
    plot_pdf(fig.add_subplot(gs[r, 3:6]), name, lab_pdf, xlabel=pdf_xlabel, ylabel=pdf_ylabel)

# --- (G-I) tidal amplitudes --------------------------------------------------
plot_amplitudes(fig.add_subplot(gs[3:, 0:2]), 'Fiumara',       '(G)', ylabel='Amplitude [m]')
plot_amplitudes(fig.add_subplot(gs[3:, 2:4]), 'Capo Due Rami', '(H)')
plot_amplitudes(fig.add_subplot(gs[3:, 4:6]), 'Mezzocammino',  '(I)')

plt.tight_layout()

# =============================================================================
# 6. EXPORT (journal requirements: vector EPS, embedded fonts, no transparency)
# =============================================================================
# Sans-serif family required by the journal (Helvetica/Arial); first one installed
wanted = ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']
installed = {f.name for f in fm.fontManager.ttflist}
fonts = [f for f in wanted if f in installed] or ['DejaVu Sans']
for t in fig.findobj(mtext.Text):                        # text keeps the font it was created with
    t.set_fontfamily(fonts)


# EPS has no transparency: replace each alpha by the equivalent opaque colour on white
def blend_on_white(color, alpha):
    return tuple(alpha * np.array(mcolors.to_rgb(color)) + (1 - alpha) * np.ones(3))


for ln in fig.findobj(Line2D):                           # grid lines
    alpha = ln.get_alpha()
    if alpha is not None and alpha < 1:
        ln.set_color(blend_on_white(ln.get_color(), alpha))
        ln.set_alpha(None)
for pc in fig.findobj(PolyCollection):                   # filled PDF of the observations
    alpha = pc.get_alpha()
    if alpha is not None and alpha < 1:
        pc.set_facecolor([blend_on_white(c[:3], alpha) for c in pc.get_facecolor()])
        pc.set_alpha(None)
for lg in fig.findobj(Legend):                           # legend frame has alpha 0.8 by default
    lg.get_frame().set_alpha(1)

out_file = os.path.join(OUT_DIR, 'Fig4.eps')             # the journal requires "Fig" + number
with mpl.rc_context({'ps.fonttype': 42, 'pdf.fonttype': 42,
                     'font.family': 'sans-serif', 'font.sans-serif': fonts}):
    fig.savefig(out_file, format='eps', dpi=600, facecolor='w', edgecolor='w',
                orientation='portrait', transparent=False)

print(f'Saved {out_file} ({os.path.getsize(out_file) / 1e6:.1f} MB)')
plt.close(fig)
