"""
Test HSA500m - AWS bias using the independent paired evaluation CSV.

Run albedo_evaluation_hsa500m_test.py first, then run this script in the
geography environment. Edit the bin widths in the evaluation script; edit the
paths and significance level below if needed.

Observation-weighted OLS tests linear relationships with latitude and elevation
separately, and an omnibus categorical effect of calendar month. Binned and
overall means are tested against zero using pooled one-sample t tests. Holm correction
is applied separately across the three relationship tests and across all
estimable binned zero tests. The overall zero test is reported separately.
Confidence intervals are nominal (not adjusted for multiple comparisons).

These are associations, not causal or mutually adjusted effects. The pooled
tests assume independent observations; repeated station measurements and
shared weather violate that assumption and can make p-values too small and
confidence intervals too narrow. Interpret these results as exploratory, not
reliable station-independent inference. OLS also assumes homoscedastic errors.
Bins with fewer than two observations or zero sample variance are reported
without a p-value. Sampling is observation-weighted, so frequently observed
stations contribute more. The figure's residual standard deviations are not
confidence intervals.
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from albedo_evaluation import DEFAULT_AWS_PATH
from albedo_evaluation_hsa500m_test import ELEVATION_BIN_WIDTH, LATITUDE_BIN_WIDTH

INPUT_CSV = os.path.join(
    os.path.dirname(DEFAULT_AWS_PATH), 'albedo_evaluation_HSA500M_test_only_paired.csv'
)
OUTPUT_DIR = os.path.dirname(INPUT_CSV)
ALPHA = 0.05

# Choose which statistics and variables to run (or override with --statistics / --variables).
# statistics: 'relationships' (bias vs lat/alt/month), 'binned_zero_tests' (per-bin bias vs 0),
#             'overall_zero_test' (all data vs 0)
AVAILABLE_STATISTICS = ['relationships', 'binned_zero_tests', 'overall_zero_test']
AVAILABLE_VARIABLES = ['lat', 'alt', 'month']
RUN_STATISTICS = ['relationships', 'binned_zero_tests', 'overall_zero_test']
# Error metric: 'bias' (HSA500m - AWS), 'mae' (|bias|) or 'rmse' (squared error; slopes
# are in squared-albedo units). Zero tests only make sense for 'bias'.
AVAILABLE_METRICS = ['bias', 'mae', 'rmse']
METRIC = 'rmse'
VARIABLES = ['lat', 'alt', 'month']


def load_pairs(path):
    df = pd.read_csv(path)
    required = {'time', 'aws', 'albedo_aws', 'albedo_rs', 'lat', 'alt'}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    df['time'] = pd.to_datetime(df['time'], errors='raise')
    if df['time'].isna().any() or df['aws'].isna().any() or (df['aws'].astype(str).str.strip() == '').any():
        raise ValueError("Every observation must have a date and AWS station")
    for column in ('albedo_aws', 'albedo_rs', 'lat', 'alt'):
        df[column] = pd.to_numeric(df[column], errors='raise')
    df['bias'] = df['albedo_rs'] - df['albedo_aws']
    if not np.isfinite(df['bias']).all():
        raise ValueError("Paired albedo values must be finite")
    if df.empty:
        raise ValueError("Paired input contains no observations")
    df['month'] = df['time'].dt.month
    return df


def error_response(df, metric):
    """Per-observation quantity whose mean is the metric (squared error for RMSE)."""
    if metric == 'bias':
        return df['bias']
    if metric == 'mae':
        return df['bias'].abs()
    return df['bias'] ** 2


def relation_test(df, variable, response=None):
    """Test a linear spatial slope or a joint categorical month effect."""
    response = df['bias'] if response is None else response
    data = df.loc[np.isfinite(df[variable])].copy()
    data['response'] = response.loc[data.index]
    n_stations = data['aws'].nunique()
    result = {'variable': variable, 'n': len(data), 'stations': n_stations,
              'estimate': np.nan, 'se': np.nan, 'p': np.nan, 'status': 'ok'}
    if variable == 'month':
        dummy = pd.get_dummies(data['month'].astype(int), drop_first=True, dtype=float)
        design = sm.add_constant(dummy, has_constant='add').to_numpy()
    else:
        design = np.column_stack((np.ones(len(data)), data[variable]))
    num_effects = design.shape[1] - 1
    if num_effects == 0 or np.linalg.matrix_rank(design) < design.shape[1]:
        result['status'] = 'insufficient predictor variation'
        return result
    if len(data) <= design.shape[1]:
        result['status'] = 'too few observations for residual variance'
        return result
    model = sm.OLS(data['response'].to_numpy(), design).fit()
    cov = np.asarray(model.cov_params())[1:, 1:]
    if not np.isfinite(cov).all() or np.linalg.matrix_rank(cov) < num_effects:
        result['status'] = 'singular or invalid residual covariance'
        return result
    if variable == 'month':
        contrast = np.column_stack((np.zeros(num_effects), np.eye(num_effects)))
        result['p'] = float(model.f_test(contrast).pvalue)
        result['test'] = 'joint month F test'
    else:
        result['estimate'] = float(model.params[1])
        result['se'] = float(model.bse[1])
        result['p'] = float(model.pvalues[1])
        result['test'] = 'linear slope t test'
    return result


def zero_test(df, label, lower=np.nan, upper=np.nan):
    """Two-sided test of observation-weighted mean bias against zero."""
    n_stations = df['aws'].nunique()
    result = {'group': label, 'lower': lower, 'upper': upper,
              'n': len(df), 'stations': n_stations, 'mean_bias': df['bias'].mean(),
              'se': np.nan, 'ci_nominal_low': np.nan, 'ci_nominal_high': np.nan,
              'p': np.nan, 'status': 'ok'}
    if len(df) < 2:
        result['status'] = 'fewer than 2 observations'
        return result
    se = float(df['bias'].std(ddof=1) / np.sqrt(len(df)))
    if not np.isfinite(se) or se <= 0 or df['bias'].max() == df['bias'].min():
        result['status'] = 'zero or invalid sample standard error'
        return result
    result['se'] = se
    critical = stats.t.ppf(1 - ALPHA / 2, len(df) - 1)
    result['ci_nominal_low'] = result['mean_bias'] - critical * se
    result['ci_nominal_high'] = result['mean_bias'] + critical * se
    result['p'] = float(2 * stats.t.sf(abs(result['mean_bias'] / se), len(df) - 1))
    return result


def adjust_pvalues(results):
    valid = results['p'].notna()
    results['p_holm'] = np.nan
    results['significant'] = pd.Series(pd.NA, index=results.index, dtype='boolean')
    if valid.any():
        reject, adjusted, _, _ = multipletests(results.loc[valid, 'p'], alpha=ALPHA, method='holm')
        results.loc[valid, 'p_holm'] = adjusted
        results.loc[valid, 'significant'] = reject
    return results


def analyze(df, statistics=None, variables=None, metric=None):
    """Run only the selected statistics; returns {name: DataFrame}."""
    metric = METRIC if metric is None else metric
    if metric not in AVAILABLE_METRICS:
        raise ValueError(f"Unknown metric {metric!r}; choose from {AVAILABLE_METRICS}")
    statistics = list(RUN_STATISTICS if statistics is None else statistics)
    variables = list(VARIABLES if variables is None else variables)
    unknown = set(statistics).difference(AVAILABLE_STATISTICS)
    if unknown:
        raise ValueError(f"Unknown statistics {sorted(unknown)}; choose from {AVAILABLE_STATISTICS}")
    unknown = set(variables).difference(AVAILABLE_VARIABLES)
    if unknown:
        raise ValueError(f"Unknown variables {sorted(unknown)}; choose from {AVAILABLE_VARIABLES}")
    if not statistics:
        raise ValueError("Select at least one statistic")
    if not 0 < ALPHA < 1:
        raise ValueError("ALPHA must be between 0 and 1")
    widths = {'lat': LATITUDE_BIN_WIDTH, 'alt': ELEVATION_BIN_WIDTH}
    for variable in variables:
        if variable in widths and (not np.isfinite(widths[variable]) or widths[variable] <= 0):
            raise ValueError("Bin widths must be positive and finite")

    results = {}
    if 'relationships' in statistics:
        response = error_response(df, metric)
        results['relationships'] = adjust_pvalues(pd.DataFrame([
            relation_test(df, variable, response) for variable in variables
        ]))
    zero_tests = [s for s in statistics if s != 'relationships']
    if zero_tests and metric != 'bias':
        print(f"Skipping {zero_tests}: tests against zero only apply to metric 'bias'.")
        statistics = [s for s in statistics if s == 'relationships']
    if 'binned_zero_tests' in statistics:
        bins = []
        for variable in variables:
            if variable == 'month':
                for month, group in df.groupby('month', sort=True):
                    bins.append(zero_test(group, 'month', int(month), int(month)))
                continue
            width = widths[variable]
            valid = df.loc[np.isfinite(df[variable])]
            for lower, group in valid.groupby(np.floor(valid[variable] / width) * width, sort=True):
                bins.append(zero_test(group, variable, float(lower), float(lower + width)))
            print(f"{variable}: {len(df) - len(valid)} observations omitted for missing metadata")
        results['binned_zero_tests'] = adjust_pvalues(pd.DataFrame(bins))
    if 'overall_zero_test' in statistics:
        overall = pd.DataFrame([zero_test(df, 'overall')])
        overall['significant'] = overall['p'].lt(ALPHA).where(overall['p'].notna()).astype('boolean')
        results['overall_zero_test'] = overall
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--statistics', nargs='+', choices=AVAILABLE_STATISTICS,
                        help=f"Override RUN_STATISTICS (default: {RUN_STATISTICS})")
    parser.add_argument('--variables', nargs='+', choices=AVAILABLE_VARIABLES,
                        help=f"Override VARIABLES (default: {VARIABLES})")
    parser.add_argument('--metric', choices=AVAILABLE_METRICS,
                        help=f"Override METRIC (default: {METRIC})")
    return parser.parse_args()


def main():
    args = parse_args()
    metric = args.metric or METRIC
    print("WARNING: Pooled tests assume independent observations; repeated station "
          "measurements can make p-values too small and confidence intervals too narrow.")
    df = load_pairs(INPUT_CSV)
    results = analyze(df, args.statistics, args.variables, metric)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name, result in results.items():
        path = os.path.join(OUTPUT_DIR, f'hsa500m_{metric}_pooled_{name}.csv')
        result.to_csv(path, index=False)
        print(f"\n{name}:\n{result.to_string(index=False)}\nSaved: {path}")


if __name__ == '__main__':
    main()
