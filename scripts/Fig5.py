"""
Figure 5 - Tidal constituents along the thalweg (model).
    (A) amplitudes of the main constituents
    (B) ratios of the shallow-water / overtide constituents
    (C) relative amplitude of the diurnal constituents (100 % at the first point of each branch)
    (D) phase of the diurnal constituents
    (E) amplitude of S1

Original script created by Júlia Kaiser - Dec/2025
CMCC Foundation - Euro-Mediterranean Center on Climate Change
GOCO - Global Coastal Ocean Division

Paper: "Tidal dynamics and their role in stratification and salinity intrusion in the Tiber estuary"

Input files
-----------
    <THALWEG_FILE>                 CSV with the thalweg points: columns 'ID' (ARA* and INO* = the two
                                   branches of the estuary) and 'Distance_from_rivermouth' (m)
    <HARM_DIR>/HarmAnaly_<ID>.csv  harmonic analysis (t_tide) of the model water level at each
                                   thalweg point: columns 'constituent', 'amplitude', 'phase_deg', ...
                                   (these files are written by the harmonic-analysis script)

Requirements: python >= 3.9, numpy, pandas, matplotlib

Output
------
    <OUT_DIR>/Fig5.eps   (vector EPS, fonts embedded, as requested by the journal)
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib import font_manager as fm


# =============================================================================
# CONFIGURATION  -  edit the paths below
# =============================================================================
THALWEG_FILE = 'path/to/ThalwegPoints.csv'
HARM_DIR = 'path/to/harmonic_analysis'          # folder with HarmAnaly_<ID>.csv
OUT_DIR = 'path/to/figures'                     # where Fig5.eps is saved

# Panel A: constituents and colours (the same colours are used in panels C and D)
CONSTS_AMPLITUDE = ['M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1']
COLORS = {'M2': 'red', 'S2': 'pink', 'N2': 'orange', 'K2': 'gold',
          'K1': 'darkgreen', 'O1': 'aquamarine', 'P1': 'mediumseagreen', 'Q1': 'lime'}
CONSTS_DIURNAL = ['K1', 'O1', 'P1']             # panels C and D

# Panel letters: use ['(a)', ...] for lowercase letters
PANEL_LETTERS = ['(A)', '(B)', '(C)', '(D)', '(E)']


# =============================================================================
# HELPERS
# =============================================================================
def read_harmonics(station_ids):
    """Harmonic-analysis tables as a dict {station ID: DataFrame}."""
    prefix = 'HarmAnaly_'
    harmonics = {}
    for file in sorted(glob.glob(os.path.join(HARM_DIR, prefix + '*.csv'))):
        station = os.path.basename(file)[len(prefix):-4]
        df = pd.read_csv(file)
        del df['Unnamed: 0']
        harmonics[station] = df
    missing = [s for s in station_ids if s not in harmonics]
    if missing:
        raise FileNotFoundError('No harmonic analysis file for: ' + ', '.join(missing))
    return harmonics


def along_thalweg(harmonics, station_ids, const, column='amplitude'):
    """Value of `column` for constituent `const` at every thalweg point (NaN if not resolved)."""
    values = []
    for station in station_ids:
        table = harmonics[station]
        if const in table['constituent'].values:
            values.append(table.loc[table['constituent'] == const, column].values[0])
        else:
            values.append(np.nan)
    return np.array(values)


def plot_branches(ax, dist, values, ind_ara, ind_ino, color, label):
    """ARA branch (circles, solid) and INO branch (stars, dashed) with the same colour."""
    ax.plot(dist[ind_ara], values[ind_ara], 'o-', color=color, linewidth=2, label=label)
    ax.plot(dist[ind_ino], values[ind_ino], '*--', color=color, linewidth=3, label='')


# =============================================================================
# MAIN
# =============================================================================
def main():
    # -------------------------------------------------------------------------
    # 1. DATA
    # -------------------------------------------------------------------------
    thalweg = pd.read_csv(THALWEG_FILE)
    del thalweg['Unnamed: 0']
    stations = thalweg['ID'].values
    dist_km = thalweg['Distance_from_rivermouth'].values / 1000   # distance from the river mouth [km]

    ind_ara = [i for i, s in enumerate(stations) if s.startswith('ARA')]
    ind_ino = [i for i, s in enumerate(stations) if s.startswith('INO')]

    harmonics = read_harmonics(stations)

    def amp(const):
        return along_thalweg(harmonics, stations, const)

    # -------------------------------------------------------------------------
    # 2. FIGURE
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(14, 16))
    ax, ax2, ax3, ax4, ax5 = [fig.add_subplot(5, 1, i) for i in range(1, 6)]

    # (A) Amplitudes
    for const in CONSTS_AMPLITUDE:
        plot_branches(ax, dist_km, amp(const), ind_ara, ind_ino, COLORS[const], const)
    ax.legend(fontsize=14, ncols=4)
    ax.set_ylabel('Amplitude [m]', fontsize=16)
    ax.set_ylim(0, 0.15)
    ax.grid()

    # (B) Ratios between constituents [%]
    A = {c: amp(c) for c in ['M2', 'M4', 'M6', 'MS4', 'S2']}
    ratios = [('M4/M2',  A['M4'] / A['M2'],  'blue'),
              ('M6/M2',  A['M6'] / A['M2'],  'deepskyblue'),
              ('MS4/M2', A['MS4'] / A['M2'], 'gray'),
              ('MS4/S2', A['MS4'] / A['S2'], 'bisque')]
    for label, ratio, color in ratios:
        plot_branches(ax2, dist_km, ratio * 100, ind_ara, ind_ino, color, label)
    ax2.legend(fontsize=14, ncols=4)
    ax2.set_ylabel('Tidal Components Ratio [%]', fontsize=16)
    ax2.set_ylim(0, 10)
    ax2.grid()

    # (C) Relative amplitude: each branch normalised by its first point
    for const in CONSTS_DIURNAL:
        a = amp(const)
        rel = np.full(len(a), np.nan)
        rel[ind_ara] = a[ind_ara] / a[ind_ara][0] * 100
        rel[ind_ino] = a[ind_ino] / a[ind_ino][0] * 100
        plot_branches(ax3, dist_km, rel, ind_ara, ind_ino, COLORS[const], const)
    ax3.legend(fontsize=14, ncols=4)
    ax3.set_ylabel('Relative Amplitude [%]', fontsize=16)
    ax3.grid()

    # (D) Phase
    for const in CONSTS_DIURNAL:
        phase = along_thalweg(harmonics, stations, const, column='phase_deg')
        plot_branches(ax4, dist_km, phase, ind_ara, ind_ino, COLORS[const], const)
    ax4.legend(fontsize=14, ncols=4)
    ax4.set_ylabel('Phase [°]', fontsize=16)
    ax4.grid()

    # (E) S1 amplitude
    plot_branches(ax5, dist_km, amp('S1'), ind_ara, ind_ino, 'purple', 'S1')
    ax5.legend(fontsize=14, ncols=4)
    ax5.set_xlabel('Distance from river mouth [km]', fontsize=16)
    ax5.set_ylabel('Amplitude [m]', fontsize=16)
    ax5.set_ylim(0, 0.040)
    ax5.grid()

    # Panel letters (boxed, bold): top-left in A, B, E; bottom-left in C, D (as in the manuscript figure)
    letter_pos = [('top', 0.95), ('top', 0.95), ('bottom', 0.05), ('bottom', 0.05), ('top', 0.95)]
    for axp, letter, (va, y) in zip([ax, ax2, ax3, ax4, ax5], PANEL_LETTERS, letter_pos):
        axp.text(0.012, y, letter, transform=axp.transAxes, fontsize=22, fontweight='bold',
                 va=va, ha='left',
                 bbox=dict(boxstyle='square,pad=0.25', facecolor='white', edgecolor='black'), zorder=10)

    plt.tight_layout()

    # -------------------------------------------------------------------------
    # 3. EXPORT (Ocean Dynamics): vector EPS with embedded fonts
    # -------------------------------------------------------------------------
    wanted = ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']
    installed = {f.name for f in fm.fontManager.ttflist}
    fonts = [f for f in wanted if f in installed][:1] or ['DejaVu Sans']
    for t in fig.findobj(mtext.Text):
        t.set_fontfamily(fonts)
    for axp in fig.axes:                       # legend frames: opaque (EPS has no transparency)
        legend = axp.get_legend()
        if legend is not None:
            legend.get_frame().set_alpha(1)

    os.makedirs(OUT_DIR, exist_ok=True)
    with mpl.rc_context({'ps.fonttype': 42, 'pdf.fonttype': 42,
                         'font.family': 'sans-serif', 'font.sans-serif': fonts}):
        # The file name must be "Fig" + number, e.g. Fig5.eps
        fig.savefig(os.path.join(OUT_DIR, 'Fig5.eps'), format='eps', dpi=600,
                    facecolor='w', edgecolor='w', orientation='portrait', transparent=False,
                    bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)


if __name__ == '__main__':
    main()
