'''
Plot timeline of satellite missions and data sources used for the HSA500m dataset, including:
- MODIS Terra(MOD10A1): 2000-02-24 to 2025-12-31 (MOD10A1.061)
- MODIS Aqua(MYD10A1): 2002-07-04 to 2025-12-31 (MYD10A1.061)
- MODIS Terra/Aqua(MCD43A3): 2000-02-24 to 2025-12-31 (MCD43A3.061)

- VIIRS/NPP(VNP43MA3): 2012-01-17 to 2025-12-31 (VNP43MA3.002)
- VIIRS/JPSS1(VJ143MA3): 2018-01-01 to 2025-12-31 (VJ143MA3.002)

- Sentinel3(SICE): 2017-04-01 to 2025-12-31 (SICE3.0)

- GCOM-C/SGLI(L2.LAND.RSRF): 2018-01-01 to 2025-12-31 (GCOM-C_SGLI_L2_RSRF Ver.3)

- CARRA: 2000-01-01 to 2025-12-31 (CARRA1)

Shunan Feng (shunan.feng@envs.au.dk)
'''

#%%
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.ticker import FixedLocator, FuncFormatter
import seaborn as sns
from math import log10
from pathlib import Path

sns.set_theme(font_scale=1.5, style="dark")
#%%
# define satellite mission timelines and versions used for HSA500m dataset
missions = {
    "MODIS Terra": ("2000-02-24", "2025-12-31", "MOD10A1.061(500m)"),
    "MODIS Aqua": ("2002-07-04", "2025-12-31", "MYD10A1.061(500m)"),
    "MODIS Terra/Aqua": ("2000-02-24", "2025-12-31", "MCD43A3.061(500m)"),

    "VIIRS NPP": ("2012-01-17", "2025-12-31", "VNP43MA3.002(1km) & VNP09GA(500m/1km)"),
    "VIIRS JPSS1": ("2018-01-01", "2025-12-31", "VJ143MA3.002(1km) & VJ109GA(500m/1km)"),
    "VIIRS JPSS2": ("2023-02-10", "2025-12-31", "VJ209GA(500m/1km)"),

    "OLCI Sentinel 3": ("2017-04-01", "2025-12-31", "SICE3.0(500m)"),

    "SGLI GCOM-C": ("2018-01-01", "2025-12-31", "GCOM-C_L2_RSRF Ver.3(250m)"),

    "CARRA": ("2000-01-01", "2025-12-31", "CARRA1(2.5km)"),
}
df = pd.DataFrame(missions).T.reset_index()
df.columns = ["Mission", "Start", "End", "Version"]
df["Start"] = pd.to_datetime(df["Start"])
df["End"] = pd.to_datetime(df["End"])

# define color and marker for sensors
sensor_colors = {
    # Blastoise palette for MODIS, VIIRS
    "MODIS Terra": ("#083962", "o"),
    "MODIS Aqua": ("#2062ac", "o"),
    "MODIS Terra/Aqua": ("#94ace6", "d"),
    "VIIRS JPSS1": ("#5a3918", "d"),
    "VIIRS NPP": ("#d5ac4a", "d"),
    "VIIRS JPSS2": ("#cdcdd5", "d"),
    # Charmeleon palette for Sentinel 3, GCOM-C, CARRA
    "OLCI Sentinel 3": ("#ff836a", "o"), 
    "SGLI GCOM-C": ("#942010", "o"), 
    "CARRA": ("#6a6a6a", "s"), 
}

# Wavelength limits are in micrometres. Centre/width specifications are
# converted to limits below; overlapping channels remain separate bands.
spectral_bands = {
    "MODIS": [
        ("1", .620, .670), ("2", .841, .876), ("3", .459, .479),
        ("4", .545, .565), ("5", 1.230, 1.250), ("6", 1.628, 1.652),
        ("7", 2.105, 2.155), ("8", .405, .420), ("9", .438, .448),
        ("10", .483, .493), ("11", .526, .536), ("12", .546, .556),
        ("13h", .662, .672), ("13l", .662, .672),
        ("14h", .673, .683), ("14l", .673, .683),
        ("15", .743, .753), ("16", .862, .877), ("17", .890, .920),
        ("18", .931, .941), ("19", .915, .965),
        ("20", 3.660, 3.840), ("21", 3.929, 3.989),
        ("22", 3.929, 3.989), ("23", 4.020, 4.080),
        ("24", 4.433, 4.498), ("25", 4.482, 4.549),
        ("26", 1.360, 1.390), ("27", 6.535, 6.895),
        ("28", 7.175, 7.475), ("29", 8.400, 8.700),
        ("30", 9.580, 9.880), ("31", 10.780, 11.280),
        ("32", 11.770, 12.270), ("33", 13.185, 13.485),
        ("34", 13.485, 13.785), ("35", 13.785, 14.085),
        ("36", 14.085, 14.385),
    ],
    "VIIRS": [
        ("I1", .600, .680), ("I2", .850, .880), ("I3", 1.580, 1.640),
        ("I4", 3.550, 3.930), ("I5", 10.500, 12.400),
        ("M1", .402, .422), ("M2", .436, .454), ("M3", .478, .488),
        ("M4", .545, .565), ("M5", .662, .682), ("M6", .739, .754),
        ("M7", .846, .885), ("M8", 1.230, 1.250),
        ("M9", 1.371, 1.386), ("M10", 1.580, 1.640),
        ("M11", 2.230, 2.280), ("M12", 3.610, 3.790),
        ("M13", 3.970, 4.130), ("M14", 8.400, 8.700),
        ("M15", 10.260, 11.260), ("M16", 11.540, 12.490),
        ("DNB", .500, .900),
    ],
    "OLCI": [
        (name, (centre - width / 2) / 1000, (centre + width / 2) / 1000)
        for name, centre, width in [
            ("Oa1", 400, 15), ("Oa2", 412.5, 10), ("Oa3", 442.5, 10),
            ("Oa4", 442, 10), ("Oa5", 510, 10), ("Oa6", 560, 10),
            ("Oa7", 620, 10), ("Oa8", 665, 10), ("Oa9", 673.75, 7.5),
            ("Oa10", 681.25, 7.5), ("Oa11", 708.75, 10),
            ("Oa12", 753.75, 7.5), ("Oa13", 761.25, 2.5),
            ("Oa14", 764.38, 3.75), ("Oa15", 767.5, 2.5),
            ("Oa16", 778.75, 15), ("Oa17", 865, 20),
            ("Oa18", 885, 10), ("Oa19", 900, 10), ("Oa20", 940, 20),
            ("Oa21", 1020, 40),
        ]
    ],
    "SGLI": [
        (name, (centre - width / 2) / 1000, (centre + width / 2) / 1000)
        for name, centre, width in [
            ("VN1", 380, 10.6), ("VN2", 412, 10.3), ("VN3", 443, 10.1),
            ("VN4", 490, 10.3), ("VN5", 530, 19.1), ("VN6", 565, 19.8),
            ("VN7", 673.5, 22), ("VN8", 673.5, 21.9),
            ("VN9", 763, 11.4), ("VN10", 868.5, 20.9),
            ("VN11", 868.5, 20.8), ("P1", 673.5, 20.6),
            ("P2", 868.5, 20.3), ("SW1", 1050, 21.1),
            ("SW2", 1380, 20.1), ("SW3", 1630, 195),
            ("SW4", 2210, 50.4), ("T1", 10800, 756),
        ]
    ],
}

# Reserve horizontal space for the vertical labels as well as each true
# wavelength interval, so coincident and adjacent bands remain distinguishable.
spectral_tracks = {}
for sensor, bands in spectral_bands.items():
    track_ends = []
    tracks = []
    for name, start, end in sorted(bands, key=lambda band: band[1]):
        centre = (log10(start) + log10(end)) / 2
        left = min(log10(start), centre - .012)
        right = max(log10(end), centre + .012)
        track = next((i for i, last in enumerate(track_ends) if left > last), len(track_ends))
        if track == len(track_ends):
            track_ends.append(right)
        else:
            track_ends[track] = right
        tracks.append((name, start, end, track))
    spectral_tracks[sensor] = (tracks, len(track_ends))

#%%
spectral_rows = sum(count + 0.8 for _, count in spectral_tracks.values())
spectral_height = spectral_rows * .75
fig, (ax, ax_spectral) = plt.subplots(
    2, 1, figsize=(16, 3.5 + spectral_height),
    gridspec_kw={"height_ratios": [3.5, spectral_height]},
)
# plot rows from top to bottom in the figure by the order in the dataframe
    
for i, row in df.iterrows():
    color, marker = sensor_colors.get(row["Mission"], ("black", "."))
    linestyle = "--" if row["Mission"] == "CARRA" else "-"
    if row["Mission"] != "CARRA":
        ax.plot(
            [row["Start"], row["End"]],
            [i, i],
            color="#222222",
            linewidth=4,
        )
    ax.plot(
        [row["Start"], row["End"]],
        [i, i],
        marker=marker,
        markersize=7,
        markerfacecolor=color,
        markeredgecolor="#333333",
        markeredgewidth=0.8,
        linestyle=linestyle,
        linewidth=2.2,
        label=row["Mission"],
        color=color,
    )
ax.set_yticks(range(len(df)))
ax.set_yticklabels(df["Mission"])
# Make the dataframe order map from top to bottom in the figure.
ax.invert_yaxis()

# Add product version labels on a right-side y-axis aligned with mission rows.
ax_right = ax.twinx()
ax_right.set_ylim(ax.get_ylim())
ax_right.set_yticks(range(len(df)))
ax_right.set_yticklabels(df["Version"])

ax.set_xlim(pd.to_datetime("1999-01-01"), pd.to_datetime("2027-01-01"))

spectral_colors = {
    "MODIS": sensor_colors["MODIS Aqua"][0],
    "VIIRS": sensor_colors["VIIRS NPP"][0],
    "OLCI": sensor_colors["OLCI Sentinel 3"][0],
    "SGLI": sensor_colors["SGLI GCOM-C"][0],
}
sensor_ticks = []
row = 0
for sensor, (bands, count) in spectral_tracks.items():
    sensor_ticks.append(row + (count - 1) / 2)
    for name, start, end, track in bands:
        y = row + track
        ax_spectral.barh(
            y, end - start, left=start, height=.82,
            color=spectral_colors[sensor], edgecolor="none",
        )
        ax_spectral.text(
            (start * end) ** .5, y, name, ha="center", va="center",
            rotation=90, fontsize=16, color="white",
            path_effects=[path_effects.withStroke(linewidth=1.5, foreground="black")],
        )
    row += count + .8

ax_spectral.set_xscale("log")
ax_spectral.set_xlim(.36, 15)
ax_spectral.set_ylim(-.6, row - .2)
ax_spectral.invert_yaxis()
ax_spectral.set_yticks(sensor_ticks, labels=list(spectral_tracks))
ax_spectral.set_xlabel("Wavelength (µm, logarithmic scale)")
ax_spectral.xaxis.set_major_locator(FixedLocator([.4, .5, .7, 1, 1.5, 2, 3, 4, 6, 8, 10, 15]))
ax_spectral.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
ax_spectral.tick_params(axis="x")
ax_spectral.grid(axis="x", which="major", alpha=.35)
ax_spectral.set_axisbelow(True)

repo_root = Path(__file__).resolve().parents[2]
print_dir = repo_root / "print"
print_dir.mkdir(parents=True, exist_ok=True)

plt.tight_layout()
# Only the timeline needs room for the product labels on the right.
spectral_position = ax_spectral.get_position()
ax_spectral.set_position([
    spectral_position.x0, spectral_position.y0,
    .98 - spectral_position.x0, spectral_position.height,
])
for panel, label in ((ax, "a)"), (ax_spectral, "b)")):
    panel.annotate(
        label, xy=(ax.get_position().x0, panel.get_position().y1),
        xycoords="figure fraction",
        xytext=(-130, -30), textcoords="offset points",
        ha="right", va="bottom"
    )
plt.savefig(print_dir / "satellite_mission_timelines.pdf", bbox_inches="tight", dpi=300)
plt.savefig(print_dir / "satellite_mission_timelines.png", bbox_inches="tight", dpi=300)
# %%
