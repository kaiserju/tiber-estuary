"""
Figure 7 - Salt-wedge intrusion (SWI) length: seasonal cycle and relation with river discharge.
    (A) Fiumicino branch: monthly mean SWI length for 2020, 2021, 2022 and the 2020-2022 climatology
    (B) Fiumara branch: same as (A)
    (C) Monthly mean SWI length versus monthly mean river discharge at Ripetta
        (colour/hatch = year, marker = branch; one point per month)

Original script created by Júlia Kaiser (CMCC Foundation - GOCO Division)

Paper: "Tidal dynamics and their role in stratification and salinity intrusion in the Tiber estuary"

Input files (see CONFIGURATION below)
-------------------------------------
    SWI_FIUMARA_FILE, SWI_FIUMICINO_FILE   hourly SWI length from LEALE: columns 'Time', 'SWI length [m]'
    RUNOFF_FILE                            hourly river discharge at Ripetta: columns Year, Month, Day, Hour,
                                           River_discharge(m3/s)

Requirements: python >= 3.9, numpy, pandas, matplotlib

Output
------
    <OUT_DIR>/Fig7.eps   (vector EPS, fonts embedded, as requested by the journal)
"""
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib import font_manager as fm
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# =============================================================================
# CONFIGURATION  -  edit the paths below
# =============================================================================
SWI_FIUMARA_FILE = 'path/to/LEALE/SWIleght-Fiumara_from_LEALE_202001-202309.csv'
SWI_FIUMICINO_FILE = 'path/to/LEALE/SWIleght-Fiumicino_from_LEALE_202001-202309.csv'
RUNOFF_FILE = 'path/to/observations/portate_Tevere_2005-2025.csv'
RUNOFF_SKIP_ROWS = [62089]                 # row of the discharge file skipped when reading (as in the original analysis)
OUT_DIR = 'path/to/figures'                # where Fig7.eps is saved

START_DATE, END_DATE = '2020-01-01', '2022-12-31'
SWI_COL = 'SWI length [m]'
Q_COL = 'River_discharge(m3/s)'

# Distance (m) drawn as a red dashed line in panels A and B
MAX_DIST_FIUMARA = 7516                    # bifurcation
MAX_DIST_FIUMICINO = 5285                  # end of the Fiumicino branch

# Year -> (colour, hatch)
YEAR_STYLE = {'2020': ('lightgreen', '///'),
              '2021': ('pink', '\\\\\\'),
              '2022': ('khaki', '---')}
# Branch -> (marker, marker size) in panel C
BRANCH_MARKER = {'Fiumicino': ('o', 170), 'Fiumara': ('s', 110)}

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
BAR_WIDTH = 0.20
ALPHA = 0.6                                # transparency of bars, grid and scatter fill


# =============================================================================
# HELPERS
# =============================================================================
def blend(color, alpha=ALPHA):
    """Colour equivalent to `color` with `alpha` on a white background (EPS has no transparency)."""
    return tuple(alpha * np.array(mcolors.to_rgb(color)) + (1 - alpha) * np.ones(3))


def read_swi_monthly(filename):
    """Monthly mean SWI length [m] (index = first day of each month), START_DATE-END_DATE."""
    swi = pd.read_csv(filename)
    swi.index = pd.to_datetime(swi['Time'])
    swi = swi[[SWI_COL]][START_DATE:END_DATE]
    return swi.resample('MS').mean()


def read_runoff_monthly():
    """Monthly mean river discharge (index = first day of each month), START_DATE-END_DATE."""
    runoff = pd.read_csv(RUNOFF_FILE, skiprows=RUNOFF_SKIP_ROWS)
    runoff.index = pd.to_datetime(runoff[['Year', 'Month', 'Day', 'Hour']])
    runoff = runoff[[Q_COL]][START_DATE:END_DATE]
    return runoff.resample('MS').mean()


def plot_monthly_bars(ax, swi_monthly, max_dist, title):
    """Monthly mean SWI length (km) for each year and for the whole period (calendar-month climatology)."""
    climatology = swi_monthly.groupby(swi_monthly.index.month).mean()
    x = np.arange(len(climatology.index))
    ax.set_title(title, fontsize=14, fontweight='bold')
    for offset, (year, (color, hatch)) in zip([-1.5, -0.5, 0.5], YEAR_STYLE.items()):
        ax.bar(x + offset * BAR_WIDTH, swi_monthly[year:year][SWI_COL].values / 1000, width=BAR_WIDTH,
               color=color, hatch=hatch, edgecolor='black', alpha=ALPHA, label=year)
    ax.bar(x + 1.5 * BAR_WIDTH, climatology[SWI_COL].values / 1000, width=BAR_WIDTH,
           color='purple', edgecolor='black', alpha=ALPHA, label='2020-2022')
    ax.set_ylabel('Mean SWI length [km]', fontsize=14)
    ax.grid(axis='y', linestyle='--', alpha=ALPHA)
    ax.axhline(y=max_dist / 1000, color='red', linestyle='--', linewidth=2, label='Bifurcation')
    ax.legend()
    ax.set_xticks(x)
    ax.set_xticklabels(MONTHS, fontsize=14)
    ax.set_ylim(0, 10)


def plot_swi_vs_discharge(ax, swi_monthly, runoff_monthly):
    """Panel C: one point per month; colour/hatch = year, marker = branch."""
    for branch, (marker, size) in BRANCH_MARKER.items():
        for year, (color, hatch) in YEAR_STYLE.items():
            q = runoff_monthly[year:year][Q_COL].values
            swi = swi_monthly[branch][year:year][SWI_COL].values / 1000
            ax.scatter(q, swi, s=size, marker=marker, facecolor=blend(color), edgecolor='black',
                       hatch=hatch, linewidth=0.8, zorder=3)
    ax.set_xlim(left=0)
    ax.set_xlabel('Monthly mean river discharge at Ripetta [m$^3$ s$^{-1}$]', fontsize=14)
    ax.set_ylabel('Mean SWI length [km]', fontsize=14)
    ax.grid(linestyle='--', alpha=ALPHA)
    ax.set_ylim(0, 10)
    ax.tick_params(axis='both', labelsize=14)

    handles = [Patch(facecolor=blend(c), edgecolor='black', hatch=h, label=y) for y, (c, h) in YEAR_STYLE.items()]
    handles += [Line2D([0], [0], marker=m, linestyle='', color='white', markerfacecolor='lightgray',
                       markeredgecolor='black', markersize=10, label=name)
                for name, (m, _) in BRANCH_MARKER.items()]
    ax.legend(handles=handles, ncol=2)


def export_eps(fig, path):
    """Ocean Dynamics export: vector EPS, embedded fonts, no transparency."""
    # Sans-serif family required by the journal (Helvetica/Arial); first one installed
    wanted = ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']
    installed = {f.name for f in fm.fontManager.ttflist}
    fonts = [f for f in wanted if f in installed] or ['DejaVu Sans']

    # 1) Fonts: text keeps the font it had at creation
    for t in fig.findobj(mtext.Text):
        t.set_fontfamily(fonts)

    # 2) EPS has no transparency: replace alpha (bars, dashed grid, legend frames) by the equivalent
    #    opaque colour on white
    for ax in fig.axes:
        for p in ax.patches:                           # the bars (face colour, hatch/edge colour)
            a = p.get_alpha()
            if a is not None and a < 1:
                fc = p.get_facecolor()[:3]
                ec = p.get_edgecolor()[:3]
                p.set_alpha(None)
                p.set_facecolor(blend(fc, a))
                p.set_edgecolor(blend(ec, a))
    for line in list(fig.findobj(Line2D)):             # grid lines
        a = line.get_alpha()
        if a is not None and a < 1:
            line.set_color(blend(line.get_color(), a))
            line.set_alpha(None)
    for legend in fig.findobj(Legend):
        legend.get_frame().set_alpha(1)

    with mpl.rc_context({'ps.fonttype': 42, 'pdf.fonttype': 42,
                         'font.family': 'sans-serif', 'font.sans-serif': fonts}):
        # The file name must be "Fig" + number
        fig.savefig(path, format='eps', dpi=600, facecolor='w', edgecolor='w', orientation='portrait',
                    transparent=False, bbox_inches='tight', pad_inches=0.1)


# =============================================================================
# MAIN
# =============================================================================
def main():
    swi_monthly = {'Fiumara': read_swi_monthly(SWI_FIUMARA_FILE),
                   'Fiumicino': read_swi_monthly(SWI_FIUMICINO_FILE)}
    runoff_monthly = read_runoff_monthly()

    fig = plt.figure(figsize=(12, 18))
    ax1 = fig.add_subplot(312)       # (B) Fiumara
    ax2 = fig.add_subplot(311)       # (A) Fiumicino
    ax3 = fig.add_subplot(313)       # (C) SWI vs discharge

    plot_monthly_bars(ax1, swi_monthly['Fiumara'], MAX_DIST_FIUMARA, 'FIUMARA')
    plot_monthly_bars(ax2, swi_monthly['Fiumicino'], MAX_DIST_FIUMICINO, 'FIUMICINO')
    plot_swi_vs_discharge(ax3, swi_monthly, runoff_monthly)

    for ax, letter in [(ax1, '(B)'), (ax2, '(A)'), (ax3, '(C)')]:
        ax.text(0.95, 0.93, letter, fontsize=14, transform=ax.transAxes, va='top', fontweight='bold',
                bbox=dict(facecolor='white'))

    plt.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    export_eps(fig, os.path.join(OUT_DIR, 'Fig7.eps'))
    plt.close(fig)


if __name__ == '__main__':
    main()
