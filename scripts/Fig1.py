"""
Figure 1 - Study area.
    (A) Location of the Tiber estuary in the Mediterranean (Europe map with zoom box)
    (B) SHYFEM model mesh and bathymetry, with the coastal CTD stations
    (C) River CTD stations (zoom on the estuary)
    (D) Thalweg points of the two branches and the three virtual/validation stations
    (E) Monthly mean river discharge for 2020-2022

Original script created by Júlia Kaiser (CMCC Foundation - GOCO Division)

Paper: "Tidal dynamics and their role in stratification and salinity intrusion in the Tiber estuary"

Input files (see CONFIGURATION below)
-------------------------------------
    MESH_FILE            SHYFEM mesh in GRD format (nodes: type 1, elements: type 2 with depth)
    STATION_COORD_FILE   coastal CTD stations (columns 'CodiceStazione', 'Latitudine', 'Longitudine'; sep=';')
    THALWEG_FILE         thalweg points (columns 'Longitude', 'Latitude'; first 7 rows = INO branch,
                         next 18 rows = ARA branch)
    CTD_POINTS_FILE      river CTD stations (columns 'LAT', 'LON'; same order as the station list MAG14 ... FG15)
    RUNOFF_FILE          hourly river discharge 2005-2025 (columns Year, Month, Day, Hour, River_discharge(m3/s))

Requirements
------------
    python >= 3.9, numpy, pandas, matplotlib, cartopy, cmocean
    (cartopy downloads the Natural Earth coastline/borders on first use, unless already cached)

Output
------
    <OUT_DIR>/Fig1.eps   (vector EPS, fonts embedded; only the dense bathymetry/mesh layers are rasterized)
"""
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean
from cartopy.mpl.feature_artist import FeatureArtist
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgba
from matplotlib.collections import Collection, QuadMesh, TriMesh
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.spines import Spine
from matplotlib.tri import Triangulation


# =============================================================================
# CONFIGURATION  -  edit the paths below
# =============================================================================
MESH_FILE = 'path/to/mesh/tiber_22_1500_180_12000_anticlock_newbathy20250904_MODIFIEDBATHY.grd'
STATION_COORD_FILE = 'path/to/observations/CTD_sea/Stz_coord.csv'
THALWEG_FILE = 'path/to/ThalwegPoints.csv'
CTD_POINTS_FILE = 'path/to/CTD_points2.csv'
RUNOFF_FILE = 'path/to/observations/portate_Tevere_2005-2025.csv'
RUNOFF_SKIP_ROWS = [62089]               # row of the discharge file skipped when reading (as in the original analysis)
OUT_DIR = 'path/to/figures'              # where Fig1.eps is saved

# Study area (zoom box drawn in panel A)
LONMIN, LONMAX = 11.90, 12.50
LATMIN, LATMAX = 41.50, 42.0

# Thalweg points (rows of THALWEG_FILE) of each branch
INO_ROWS = list(range(0, 7))
ARA_ROWS = list(range(7, 25))

# Runoff panel
RUNOFF_START, RUNOFF_END = '2020-01-01', '2022-12-31'
YEAR_COLORS = {2020: 'green', 2021: 'orange', 2022: 'red', 2023: 'purple'}

# Resolution of the rasterized bathymetry/mesh layers in the EPS (text and lines stay vector);
# 600 gives a much larger file
RASTER_DPI = 300


# =============================================================================
# HELPERS
# =============================================================================
def read_grd(file_path):
    """Read a GRD file: returns the nodes {id: (lon, lat)} and the triangles [(n1, n2, n3, depth)]."""
    points = {}
    triangles = []
    with open(file_path, 'r') as file:
        for line in file:
            elements = line.split()
            try:
                if elements[0] == '1':      # node: id (1), longitude (3), latitude (4)
                    points[int(elements[1])] = (float(elements[3]), float(elements[4]))
                elif elements[0] == '2':    # element: nodes (4, 5, 6) and depth (7)
                    triangles.append((int(elements[4]), int(elements[5]), int(elements[6]), float(elements[7])))
            except (IndexError, ValueError):
                pass                        # skip empty/malformed lines
    return points, triangles


def read_mesh(file_path):
    """Triangulation of the mesh and the depth of each element."""
    points, triangles = read_grd(file_path)
    point_index = {pid: i for i, pid in enumerate(points.keys())}     # zero-based node index
    coordinates = np.array(list(points.values()))
    triangles_array = np.array([[point_index[p1], point_index[p2], point_index[p3]]
                                for p1, p2, p3, _ in triangles])
    bathy = np.array([b for _, _, _, b in triangles])
    return Triangulation(coordinates[:, 0], coordinates[:, 1], triangles=triangles_array), bathy


def read_coastal_stations():
    """
    Coastal CTD stations (codes 103-110) west of 12.4E, excluding those with lon > 12.25 and lat < 41.60.
    Returns (ids, lons, lats) as numpy arrays.
    """
    stz = pd.read_csv(STATION_COORD_FILE, sep=';')
    ids = np.array([code.replace('-', '_') for code in stz['CodiceStazione']])
    lat = np.array(stz['Latitudine'].tolist())
    lon = np.array(stz['Longitudine'].tolist())

    keep = np.array([i.startswith(tuple(str(n) for n in range(103, 111))) for i in ids])
    keep &= lon < 12.4
    keep &= ~((lon > 12.25) & (lat < 41.60))
    return ids[keep], lon[keep], lat[keep]


def add_gridlines(ax, xticks, yticks, linewidth, alpha=.3):
    gl = ax.gridlines(draw_labels=True, linewidth=linewidth, color='gray', alpha=alpha)
    gl.xlocator = mticker.FixedLocator(xticks)
    gl.ylocator = mticker.FixedLocator(yticks)
    gl.top_labels = False
    gl.right_labels = False
    return gl


def add_bathymetry_colorbar(fig, ax, mappable):
    cb = fig.colorbar(mappable, ax=ax, extend='max', shrink=0.95, pad=0.05)
    cb.ax.tick_params(labelsize=12)
    cb.set_label('Bathymetry [m]', fontsize=14, rotation=270, labelpad=20, y=0.5)
    return cb


def add_panel_letter(ax, x, y, letter, **kwargs):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=18, fontweight='bold', va='top',
            bbox=dict(facecolor='white'), **kwargs)


def read_monthly_runoff():
    """Monthly mean river discharge: DataFrame with months (1-12) as index and one column per year."""
    runoff = pd.read_csv(RUNOFF_FILE, skiprows=RUNOFF_SKIP_ROWS)
    runoff.index = pd.to_datetime(runoff[['Year', 'Month', 'Day', 'Hour']])
    runoff = runoff[['River_discharge(m3/s)']]

    daily = runoff.resample('d').mean()[RUNOFF_START:RUNOFF_END].copy()   # daily means
    daily['year'] = daily.index.year.to_list()
    daily['month'] = daily.index.month.to_list()
    monthly = daily.groupby(['year', 'month'])['River_discharge(m3/s)'].mean()   # monthly means of daily means
    return monthly.unstack(level=0)


def export_eps(fig, map_axes, path):
    """Ocean Dynamics export: vector EPS, embedded fonts, no transparency, rasterized dense layers."""
    # ---- 1. fonts: one sans-serif family, embedded as Type 42 ----
    wanted = ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']
    installed = {f.name for f in fm.fontManager.ttflist}
    fonts = [f for f in wanted if f in installed][:1] or ['DejaVu Sans']
    for t in fig.findobj(mtext.Text):
        t.set_fontfamily(fonts)

    # ---- 2. EPS has no transparency: replace every alpha by the equivalent opaque colour on white ----
    def blend(c, a=1.0):
        r, g, b, a0 = to_rgba(c)
        if a0 <= 0:                       # 'none' stays 'none'
            return (r, g, b, 0.0)
        a = a0 * a
        return (a * r + 1 - a, a * g + 1 - a, a * b + 1 - a, 1.0)

    for line in fig.findobj(Line2D):
        a = line.get_alpha()
        if a is not None and a < 1:
            c = blend(line.get_color(), a)
            line.set_color(c); line.set_markerfacecolor(c); line.set_markeredgecolor(c); line.set_alpha(None)
    for coll in fig.findobj(Collection):  # facecolors already contain the artist's alpha
        fc = [blend(c) for c in coll.get_facecolor()]
        ec = [blend(c) for c in coll.get_edgecolor()]
        coll.set_alpha(None)
        if fc:
            coll.set_facecolor(fc)
        if ec:
            coll.set_edgecolor(ec)
    for patch in fig.findobj(Patch):
        fc, ec = blend(patch.get_facecolor()), blend(patch.get_edgecolor())
        patch.set_alpha(None)
        patch.set_facecolor(fc); patch.set_edgecolor(ec)
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_alpha(1)

    # ---- 3. which layers are rasterized: only the dense ones (mesh, bathymetry) ----
    #   zorder < 2.5  -> rasterized at RASTER_DPI      zorder > 2.5 -> stays vector, drawn on top
    def n_vertices(c):
        if isinstance(c, (QuadMesh, TriMesh)):
            return 10 ** 9
        try:
            return sum(len(p.vertices) for p in c.get_paths())
        except Exception:
            return 0

    def is_white(fc):
        try:
            return tuple(round(v, 3) for v in to_rgba(fc)) == (1.0, 1.0, 1.0, 1.0)
        except Exception:
            return False

    for ax in map_axes:
        ax.set_rasterization_zorder(2.5)
        for a in list(ax.get_children()):
            if a is ax.patch or isinstance(a, Spine):
                continue
            if isinstance(a, FeatureArtist):
                name = getattr(getattr(a, '_feature', None), 'name', '')
                fc = getattr(a, '_kwargs', {}).get('facecolor', None)
                if name == 'land':
                    a.set_zorder(2.6)                     # land on top of the raster, as vector
                elif name == 'ocean' and (fc is None or is_white(fc)):
                    a.set_visible(False)                  # white on white: identical picture, much smaller file
                else:
                    a.set_zorder(3)                       # coast lines, borders, ...: vector on top
            elif type(a).__name__ == 'Gridliner':
                a.set_zorder(3)
            elif isinstance(a, Collection):
                if n_vertices(a) > 2000:                  # bathymetry, mesh
                    a.set_zorder(1); a.set_rasterized(True)
                else:                                     # station markers etc.
                    a.set_zorder(max(a.get_zorder(), 3))
            elif isinstance(a, (Line2D, Patch)):
                a.set_zorder(max(a.get_zorder(), 3))

    # colour bars: vector gradient without hairlines between the strips
    for ax in fig.axes:
        for c in ax.collections:
            if isinstance(c, QuadMesh) and ax not in map_axes:
                c.set_edgecolor('face'); c.set_antialiased(False)

    # ---- 4. save ----
    with mpl.rc_context({'ps.fonttype': 42, 'pdf.fonttype': 42,
                         'font.family': 'sans-serif', 'font.sans-serif': fonts}):
        # The file name must be "Fig" + number, e.g. Fig1.eps
        fig.savefig(path, format='eps', dpi=RASTER_DPI, facecolor='w', edgecolor='w',
                    orientation='portrait', transparent=False, bbox_inches='tight', pad_inches=0.1)
    print('Fig1.eps: %.1f MB' % (os.path.getsize(path) / 1e6))


# =============================================================================
# MAIN
# =============================================================================
def main():
    # -------------------------------------------------------------------------
    # DATA
    # -------------------------------------------------------------------------
    triangulation, bathy = read_mesh(MESH_FILE)
    coast_ids, coast_lon, coast_lat = read_coastal_stations()
    thalweg = pd.read_csv(THALWEG_FILE)
    ino = thalweg.iloc[INO_ROWS]
    ara = thalweg.iloc[ARA_ROWS]
    ctd_points = pd.read_csv(CTD_POINTS_FILE)
    ctd_lat = ctd_points['LAT'].values
    ctd_lon = ctd_points['LON'].values
    runoff_monthly = read_monthly_runoff()

    # -------------------------------------------------------------------------
    # FIGURE STYLE
    # -------------------------------------------------------------------------
    plt.rcParams.update({"font.size": 11, "axes.linewidth": 1.2, "font.family": "sans-serif"})
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 4, hspace=0.30, wspace=0.35)       # 3 rows, 4 columns

    # -------------------------------------------------------------------------
    # PANEL A: Europe + zoom box on the study area
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0:2], projection=ccrs.PlateCarree())
    ax1.set_extent([0, 25, 35, 50], crs=ccrs.PlateCarree())
    # Make panel A fill its gridspec cell exactly (rather than being shrunk by cartopy to preserve true
    # 1:1 lon/lat scaling), so it ends up the same size as panels B/C/D.
    ax1.set_aspect('auto')
    ax1.add_feature(cfeature.LAND, facecolor='0.85')
    ax1.add_feature(cfeature.OCEAN, facecolor='white')
    ax1.add_feature(cfeature.COASTLINE, linewidth=0.7)
    ax1.add_feature(cfeature.BORDERS, linewidth=0.3)

    ax1.add_patch(Rectangle((LONMIN, LATMIN), LONMAX - LONMIN, LATMAX - LATMIN,
                            edgecolor='red', linewidth=1, facecolor='none'))
    ax1.text(12.5, 42.0, 'Tiber', fontsize=16, color='red', weight='bold')
    add_gridlines(ax1, [-10, -5, 0, 5, 10, 15, 20, 25, 30], [30, 35, 40, 45, 50, 55, 60], linewidth=0.4)
    add_panel_letter(ax1, 0.03, 0.95, '(A)')

    # Panel A has no colorbar of its own, but panel B (its row-mate) does: reserve an identical
    # (invisible) colorbar gutter so both panels in the top row end up exactly the same width.
    cb1 = fig.colorbar(plt.cm.ScalarMappable(cmap=cmocean.cm.deep), ax=ax1, shrink=0.95, pad=0.05)
    cb1.ax.set_visible(False)

    # -------------------------------------------------------------------------
    # PANEL B: model mesh + bathymetry + coastal CTD stations
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 2:4], projection=ccrs.PlateCarree())
    add_gridlines(ax2, [11.8, 12.0, 12.2, 12.4, 12.6], [41.6, 41.7, 41.8, 41.9], linewidth=1.0)
    # Longitude range widened from [LONMIN, LONMAX] to [11.73, 12.67] (same centre, same latitude range)
    # so that the true geographic aspect ratio of the panel matches the size of its box.
    ax2.set_extent([11.73, 12.67, LATMIN, LATMAX], crs=ccrs.PlateCarree())

    ax2.add_feature(cfeature.LAND, facecolor='0.85')
    ax2.add_feature(cfeature.OCEAN, facecolor='white')
    ax2.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=1.0)

    # Coastal stations by area (110 is not shown, as in the original figure)
    for prefixes, color in [(('103', '104', '105'), 'cyan'), (('106', '107'), 'yellow'), (('108', '109'), 'plum')]:
        sel = np.array([i.startswith(prefixes) for i in coast_ids])
        ax2.plot(coast_lon[sel], coast_lat[sel], '^', markersize=3, color=color, label='')
    add_panel_letter(ax2, 0.85, 0.20, '(B)')

    tcf = ax2.tripcolor(triangulation, bathy, cmap=cmocean.cm.deep, vmin=0, vmax=150)
    cb = add_bathymetry_colorbar(fig, ax2, tcf)
    cb.set_ticks(np.arange(0, 150, 25))
    # Mesh edges (all faces NaN, so only the element edges are drawn)
    ax2.tripcolor(triangulation, np.full(len(bathy), np.nan), cmap="bwr",
                  edgecolors='k', linewidth=0.1, vmin=-0.1, vmax=0.1)

    # -------------------------------------------------------------------------
    # PANEL D: thalweg points + virtual stations (second row, right)
    # -------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 2:4], projection=ccrs.PlateCarree())
    ax3.set_extent([12.20, 12.43, 41.72, 41.83], crs=ccrs.PlateCarree())
    ax3.set_aspect('auto')

    tcf3 = ax3.tripcolor(triangulation, bathy, cmap=cmocean.cm.deep, vmin=0, vmax=15)
    add_bathymetry_colorbar(fig, ax3, tcf3)
    add_gridlines(ax3, [12.22, 12.27, 12.32, 12.37, 12.42], [41.72, 41.74, 41.76, 41.78, 41.80, 41.82], linewidth=1.0)

    def plot_points(ax, df, size, color):
        ax.plot(df['Longitude'], df['Latitude'], 'o', markersize=size, color=color, label='')

    plot_points(ax3, ino, 6, 'grey')                  # INO branch (Fiumicino)
    plot_points(ax3, ara.iloc[0:6], 6, 'lightgreen')  # ARA branch (Fiumara) - first zone
    plot_points(ax3, ara.iloc[6:7], 10, 'orange')     # point that belongs to 2 zones (orange halo ...
    plot_points(ax3, ara.iloc[6:7], 6, 'lightgreen')  # ... around the first-zone marker)
    plot_points(ax3, ara.iloc[7:13], 6, 'orange')     # ARA branch - second zone
    plot_points(ax3, ara.iloc[13:], 6, 'pink')        # ARA branch - third zone

    ax3.plot(12.418333, 41.808333, '*', markersize=10, color='deepskyblue', label='Mezzocammino')
    ax3.plot(12.279166, 41.781944, '*', markersize=10, color='red', label='Capo Due Rami')
    ax3.plot(12.255555, 41.746388, '*', markersize=10, color='magenta', label='Fiumara')
    ax3.legend(loc='lower right', fontsize=12)
    add_panel_letter(ax3, 0.03, 0.94, '(D)')

    # -------------------------------------------------------------------------
    # PANEL C: river CTD stations (second row, left)
    # -------------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 0:2], projection=ccrs.PlateCarree())
    ax4.set_extent([12.18, 12.30, 41.70, 41.80], crs=ccrs.PlateCarree())
    ax4.set_aspect('auto')

    tcf4 = ax4.tripcolor(triangulation, bathy, cmap=cmocean.cm.deep, vmin=2, vmax=25)
    add_bathymetry_colorbar(fig, ax4, tcf4)
    add_gridlines(ax4, [12.19, 12.22, 12.25, 12.28], [41.71, 41.73, 41.75, 41.77, 41.79], linewidth=1.0)

    # River stations MAG14 ... FG15 grouped by river-plume area (same colours as panels G-L of Fig. 3)
    for sl, color in [(slice(0, 3), 'blue'), (slice(3, 4), 'red'), (slice(4, 6), 'lime'),
                      (slice(6, 9), 'silver'), (slice(9, 13), 'chocolate'), (slice(13, 16), 'purple')]:
        ax4.plot(ctd_lon[sl], ctd_lat[sl], 'v', markersize=6, color=color, label='')
    add_panel_letter(ax4, 0.04, 0.95, '(C)')

    # -------------------------------------------------------------------------
    # PANEL E: monthly mean river discharge
    # -------------------------------------------------------------------------
    ax5 = fig.add_subplot(gs[2, 0:4])
    for year in runoff_monthly.columns:
        ax5.plot(runoff_monthly.index, runoff_monthly[year], '.-', label=year, color=YEAR_COLORS[year], linewidth=2)
    ax5.legend(fontsize=16)
    ax5.set_ylabel('River Discharge [m$^3$ s$^{-1}$]', fontsize=14)
    ax5.grid(True)
    ax5.set_ylim(0, 600)
    ax5.set_xticks(range(1, 13))
    ax5.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
                        fontsize=14)
    add_panel_letter(ax5, 0.01, 0.95, '(E)')

    # Force a full draw so that every cartopy gridliner label exists before the tight bounding box is computed
    fig.canvas.draw()

    # -------------------------------------------------------------------------
    # EXPORT
    # -------------------------------------------------------------------------
    os.makedirs(OUT_DIR, exist_ok=True)
    export_eps(fig, [ax1, ax2, ax3, ax4], os.path.join(OUT_DIR, 'Fig1.eps'))
    plt.close(fig)


if __name__ == '__main__':
    main()
