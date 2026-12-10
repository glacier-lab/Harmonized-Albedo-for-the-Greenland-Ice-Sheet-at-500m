"""
Evaluate HSA500m against PROMICE AWS albedo using only independent (unseen) data.

HSA500m satellite-calibrated pixels (scenario_id > 0) were calibrated with the
training split of calculate_calibration_coef.py. This script rebuilds exactly the
same per-scenario 70/30 split (same scenario enumeration, merge, and
random_state=42) and keeps only:
- satellite-calibrated AWS-days that fall in the TEST split of their scenario;
- CARRA-filled AWS-days (scenario 0 and -1), which are treated as independent;
- all AWS-days at stations excluded from calibration (AWS_EXCLUDE), which never entered training.

NOTE: the scenario definitions and split below must stay in sync with
calculate_calibration_coef.py.

The additional four-panel figure summarizes observation-weighted bias
(HSA500m - AWS), RMSE, or MAE by latitude, elevation, and calendar month.
Set UNCERTAINTY_METRIC and the spatial bin widths below to choose the summary.
Missing latitude or elevation excludes an observation only from that panel.
Error bars show one sample standard deviation of individual HSA500m - AWS
residuals, regardless of the chosen metric; they are not confidence intervals.
Bins with only one observation have no error bar.
The independent paired observations used for the plots are saved beside
AWS_PATH, including AWS metadata and the HSA500m scenario.
"""

#%%
import os
from itertools import combinations

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import cmcrameri.cm as cmc
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import albedo_evaluation as ae

AWS_PATH = ae.DEFAULT_AWS_PATH
POINT2PIX_DIR = ae.DEFAULT_POINT2PIX_DIR
HSA_PATH = os.path.join(POINT2PIX_DIR, 'point2pix_hsa500m_gapfilled.csv')
OUTPUT_DIR = '/data/shunan/github/Harmonized-Albedo-for-the-Greenland-Ice-Sheet-at-500m/print'
OUTPUT_NAME = 'albedo_evaluation_HSA500M_test_only'
UNCERTAINTY_METRIC = 'bias'  # 'bias', 'rmse', or 'mae'
LATITUDE_BIN_WIDTH = 2.0  # degrees
ELEVATION_BIN_WIDTH = 150.0  # meters

RS_FILES = {
    'mod10': 'point2pix_mod10a1.csv',
    'myd10': 'point2pix_myd10a1.csv',
    'mcd43a3_bluesky': 'point2pix_mcd43a3_bluesky.csv',
    'vj143ma3': 'point2pix_viirs_vj143ma3_bluesky.csv',
    'vnp43ma3': 'point2pix_viirs_vnp43ma3_bluesky.csv',
    'gcomc': 'point2pix_gcomc_sr_albedo.csv',
    'sice': 'point2pix_sice_rebuild.csv',
    'viirs_sr_vnp09ga': 'point2pix_viirs_sr_albedo_vnp09ga.csv',
    'viirs_sr_vj109ga': 'point2pix_viirs_sr_albedo_vj109ga.csv',
    'viirs_sr_vj209ga': 'point2pix_viirs_sr_albedo_vj209ga.csv',
}

AWS_EXCLUDE = ['FRE', 'LYN_L', 'LYN_T', 'MIT', 'NUK_K', 'ZAC_A', 'ZAC_L', 'ZAC_U',
               'CEN', 'CP1', 'DY2', 'EGP', 'HUM', 'KAN_U', 'NAE', 'NAU', 'NEM',
               'NSE', 'SDL', 'SDM', 'TUN']


def load_data(path, is_aws):
    df = pd.read_csv(path)
    df = df[~df['aws'].isin(AWS_EXCLUDE)]
    df['time'] = pd.to_datetime(df['time'])
    if is_aws:
        df = df.rename(columns={'albedo': 'albedo_aws'})
        df.loc[(df['albedo_aws'] <= 0) | (df['albedo_aws'] >= 1), 'albedo_aws'] = np.nan
    else:
        col = [c for c in df.columns if c.startswith('albedo_') and c != 'albedo'][0]
        df = df.rename(columns={col: 'albedo_rs'})
        df.loc[(df['albedo_rs'] <= 0) | (df['albedo_rs'] >= 1), 'albedo_rs'] = np.nan
    return df.dropna()


def split_by_drift(df, base_name, drift_start_year):
    out = {}
    pre = df[df['time'].dt.year < drift_start_year]
    if len(pre) > 0:
        out[base_name] = pre
    for year in sorted(y for y in df['time'].dt.year.unique() if y >= drift_start_year):
        out[f'{base_name}_{year}'] = df[df['time'].dt.year == year]
    return out


def combine_rs(sensor_sources):
    frames = [d[['time', 'aws', 'albedo_rs']] for d in sensor_sources.values() if len(d) > 0]
    if not frames:
        return pd.DataFrame(columns=['time', 'aws', 'albedo_rs'])
    return pd.concat(frames, ignore_index=True).groupby(['time', 'aws'], as_index=False)['albedo_rs'].mean()


def build_test_keys(df_aws, needed_ids):
    """Return {scenario_id: set of (time, aws)} for the test split of each needed scenario."""
    d = {name: load_data(os.path.join(POINT2PIX_DIR, f), False) for name, f in RS_FILES.items()}

    daily_groups = {
        'mod10': split_by_drift(d['mod10'], 'mod10', 2020),
        'myd10': split_by_drift(d['myd10'], 'myd10', 2021),
        'sice': {'sice': d['sice']},
        'gcomc': {'gcomc': d['gcomc']},
        'viirs_sr_vnp09ga': {'viirs_sr_vnp09ga': d['viirs_sr_vnp09ga']},
        'viirs_sr_vj109ga': {'viirs_sr_vj109ga': d['viirs_sr_vj109ga']},
        'viirs_sr_vj209ga': {'viirs_sr_vj209ga': d['viirs_sr_vj209ga']},
    }
    fallback_groups = {
        'mcd43a3_bluesky': split_by_drift(d['mcd43a3_bluesky'], 'mcd43a3_bluesky', 2020),
        'viirs_vj143ma3_bluesky': {'viirs_vj143ma3_bluesky': d['vj143ma3']},
        'viirs_vnp43ma3_bluesky': {'viirs_vnp43ma3_bluesky': d['vnp43ma3']},
    }

    specs = []
    for groups in (daily_groups, fallback_groups):
        names = list(groups.keys())
        for r in range(1, len(names) + 1):
            for combo in combinations(names, r):
                specs.append((groups, combo))

    test_keys = {}
    for scenario_id, (groups, combo) in enumerate(specs, start=1):
        if scenario_id not in needed_ids:
            continue
        sources = {}
        for g in combo:
            sources.update(groups[g])
        merged = pd.merge(df_aws[['time', 'aws', 'albedo_aws']], combine_rs(sources),
                          on=['time', 'aws'], how='inner').dropna(subset=['albedo_aws', 'albedo_rs'])
        if len(merged) < 10:
            continue
        _, test = train_test_split(merged, test_size=0.3, random_state=42)
        test_keys[scenario_id] = set(zip(test['time'], test['aws']))
    return test_keys


def summarize_uncertainty(df, column, metric, bin_width=None):
    """Calculate the metric, residual sample SD, and count for each bin or month."""
    if metric not in ('bias', 'rmse', 'mae'):
        raise ValueError(f"Unsupported uncertainty metric: {metric}")
    if bin_width is not None and (not np.isfinite(bin_width) or bin_width <= 0):
        raise ValueError("Bin width must be positive and finite")

    values = pd.to_numeric(df[column], errors='coerce')
    error = pd.to_numeric(df['albedo_rs'], errors='coerce') - pd.to_numeric(df['albedo_aws'], errors='coerce')
    valid = np.isfinite(values) & np.isfinite(error)
    if not valid.any():
        raise ValueError(f"No valid observations for {column}")
    values = values[valid]
    error = error[valid]
    groups = np.floor(values / bin_width) * bin_width if bin_width is not None else values
    data = pd.DataFrame({'group': groups, 'error': error})
    if metric == 'rmse':
        data['metric_value'] = data['error'] ** 2
    elif metric == 'mae':
        data['metric_value'] = data['error'].abs()
    else:
        data['metric_value'] = data['error']
    result = data.groupby('group', sort=True).agg(
        value=('metric_value', 'mean'), n=('error', 'count'), std=('error', 'std')
    )
    if metric == 'rmse':
        result['value'] = np.sqrt(result['value'])
    if bin_width is not None:
        result.index = result.index + bin_width / 2
    return result


def add_uncertainty_panels(fig, df, metric):
    """Extend the existing evaluation figure with three grouped error panels."""
    data = df.copy()
    data['month'] = data['time'].dt.month
    panels = [
        ('lat', LATITUDE_BIN_WIDTH, f'Latitude (°N; {LATITUDE_BIN_WIDTH:g}° bins)'),
        ('alt', ELEVATION_BIN_WIDTH, f'Elevation (m a.s.l.; {ELEVATION_BIN_WIDTH:g} m bins)'),
        ('month', None, 'Month'),
    ]
    summaries = [
        summarize_uncertainty(data, column, metric, width)
        for column, width, _ in panels
    ]
    labels = {'bias': 'Bias (HSA500m − AWS)', 'rmse': 'RMSE', 'mae': 'MAE'}
    cmap = cmc.nuuk
    count_norm = Normalize(
        vmin=0, vmax=max(summary['n'].max() for summary in summaries)
    )

    fig.set_size_inches(14, 11)
    fig.axes[0].set_position([0.06, 0.18, 0.36, 0.68])
    fig.axes[1].set_position([0.43, 0.18, 0.012, 0.68])
    overall = fig.axes[0]
    stats_text = overall.texts[0]
    stats_lines = stats_text.get_text().replace(
        'Bias =', 'Bias (HSA500m − AWS) ='
    ).splitlines()
    stats_text.remove()
    for x, lines in ((0.0, stats_lines[:4]), (0.50, stats_lines[4:])):
        overall.text(x, -0.20, '\n'.join(lines), transform=overall.transAxes,
                      verticalalignment='top')
    overall.set_xlabel('HSA500m (independent test data)')
    overall.text(0, 1.02, 'a)', transform=overall.transAxes, va='bottom', )

    for i, ((column, width, xlabel), summary) in enumerate(zip(panels, summaries)):
        ax = fig.add_axes([0.60, 0.72 - i * 0.29, 0.33, 0.19])
        for x, value, std, count in zip(
            summary.index, summary['value'], summary['std'], summary['n']
        ):
            if np.isfinite(std):
                ax.errorbar(
                    x, value, yerr=std, fmt='none',
                    ecolor=cmap(count_norm(count)), capsize=3, linewidth=1,
                )
        ax.scatter(
            summary.index, summary['value'], c=summary['n'],
            cmap=cmap, norm=count_norm, zorder=3,
        )
        if metric == 'bias':
            ax.axhline(0, color='gray', linestyle='--', linewidth=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(labels[metric])
        ax.text(0, 1.02, f"{chr(ord('b') + i)})", transform=ax.transAxes,
                va='bottom')
        # ax.tick_params()
        if column == 'month':
            ax.set_xticks(range(1, 13))
            ax.set_xlim(0.5, 12.5)
        print(f"\n{column} summary ({metric}; bin centers for spatial panels):")
        print(summary.to_string())
        print(f"Observations omitted from {column} panel: {len(df) - summary['n'].sum()}")

    count_mappable = ScalarMappable(norm=count_norm, cmap=cmap)
    count_mappable.set_array([])
    count_ax = fig.add_axes([0.95, 0.14, 0.015, 0.77])
    colorbar = fig.colorbar(count_mappable, cax=count_ax)
    colorbar.set_label('Number of paired values')
    colorbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))


#%%
def main():
    ae.setup_plotting_style()
    df_aws = load_data(AWS_PATH, True)

    df = ae.load_and_preprocess_data(AWS_PATH, HSA_PATH)
    df = df.rename(columns={'scenario_hsa500m_gapfilled': 'scenario'})
    df = df[np.isfinite(df['scenario'])]
    print(f"Matched HSA500m/AWS observations: {len(df)}")

    sat_ids = set(df.loc[df['scenario'] > 0, 'scenario'].astype(int))
    test_keys = build_test_keys(df_aws, sat_ids)

    is_filled = df['scenario'] <= 0
    in_test = np.array([
        (t, a) in test_keys.get(int(s), ())
        for t, a, s in zip(df['time'], df['aws'], df['scenario'])
    ])
    # Stations excluded from calibration never entered training, so they are independent
    excluded = df['aws'].isin(AWS_EXCLUDE).to_numpy()
    in_test = in_test | excluded
    keep = is_filled.to_numpy() | in_test
    df_test = df[keep]

    print(f"Satellite-calibrated, test split: {int((~is_filled & in_test).sum())}")
    print(f"Satellite-calibrated, training (excluded): {int((~is_filled & ~in_test).sum())}")
    print(f"  of which at stations excluded from calibration: {int((~is_filled & excluded).sum())}")
    print(f"CARRA-filled (independent): {int(is_filled.sum())}")
    print(f"Total independent observations: {len(df_test)}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    paired_path = os.path.join(os.path.dirname(AWS_PATH), f'{OUTPUT_NAME}_paired.csv')
    df_test.to_csv(paired_path, index=False)
    print(f"Paired observations saved to: {paired_path}")

    fig = ae.create_overall_regression_plot(
        df_test, 'HSA500m', bias_remote_sensing_minus_aws=True
    )
    plt.xlabel('HSA500m (independent test data)')
    for ext in ('png', 'pdf'):
        plt.savefig(os.path.join(OUTPUT_DIR, f'{OUTPUT_NAME}.{ext}'), dpi=300, bbox_inches='tight')
    print(f"Saved to {OUTPUT_DIR}/{OUTPUT_NAME}.[png|pdf]")

    add_uncertainty_panels(fig, df_test, UNCERTAINTY_METRIC)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUTPUT_DIR, f'{OUTPUT_NAME}_uncertainty_{UNCERTAINTY_METRIC}.{ext}'),
                    dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"AWS stations: {df_test['aws'].unique()}\n")
    ae.create_station_subplots(df_test)

    fig_timeseries = ae.create_time_series_plots(df_test)
    for ext in ('png', 'pdf'):
        fig_timeseries.savefig(os.path.join(OUTPUT_DIR, f'albedo_timeseries_HSA500M_test_only.{ext}'),
                               dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()
