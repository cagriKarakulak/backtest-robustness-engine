# -*- coding: utf-8 -*-
"""
Parameter Sensitivity & Overfitting Detection Bot
==================================================
Modes:
  scramble   : Simultaneously randomize all parameters to assess parameter sensitivity.
  oaat       : One-At-A-Time systematic parameter variation.
"""

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import io
import copy
import numpy as np
import pandas as pd
import scipy.stats as scipy_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timezone
import seaborn as sns
from tqdm import tqdm
import argparse
import multiprocessing as mp
from sklearn.ensemble import RandomForestRegressor

from config.config import BacktestConfig
from core.data import DataManager
from tools.robustness_test import (
    run_parameter_scrambling, _init_worker, _worker_scramble,
    SCRAMBLE_PARAMS, SCRAMBLE_DEFAULT_PARAMS, _get_subconfig, _extract_params
)
from analysis.stats import get_annualization_factor
from core.engine import BacktestEngine


# =====================================================================
#  CONSTANTS
# =====================================================================

METRICS = ['CAGR', 'Sharpe', 'Sortino', 'Calmar', 'SQN', 'Kelly', 'MaxDD', 'AvgDD']

# Step sizes for grid-based analysis, plateau detection, and discretization.
PARAM_STEPS = {
    'fast_period':                        1,
    'slow_period':                        5,
    'take_profit_pct':                    0.5,
    'atr_period':                         1,
    'atr_sl_multiplier':                  0.25,
    'dynamic_sharpe_scaling_period':      5,
    'dynamic_sharpe_lookback_period':     10,
    'dynamic_sharpe_zscore_target':       0.1,
    'dynamic_sharpe_zscore_extreme_low':  0.25,
    'dynamic_sharpe_zscore_extreme_high': 0.25,
    'dynamic_sharpe_max_multiplier':      0.25,
    'dynamic_sharpe_min_multiplier':      0.05,
    'prop_drawdown_hard_stop':            0.01,
    'prop_drawdown_min_multiplier':       0.05,
    'linear_drawdown_multiplier':         0.25,
    'net_risk_exposure_increase_pct':     5.0,
    'risk_per_trade_pct':                 0.1,
    'max_position_risk_pct':              0.5,
}


def get_params_with_steps():
    """Returns SCRAMBLE_PARAMS and SCRAMBLE_DEFAULT_PARAMS enriched with step metadata."""
    merged = {}
    for name, meta in SCRAMBLE_PARAMS.items():
        m = meta.copy()
        if name in PARAM_STEPS:
            m['step'] = PARAM_STEPS[name]
        merged[name] = m
    for name, meta in SCRAMBLE_DEFAULT_PARAMS.items():
        m = meta.copy()
        if name in PARAM_STEPS:
            m['step'] = PARAM_STEPS[name]
        merged[name] = m
    return merged


# =====================================================================
#  HELPER FUNCTIONS
# =====================================================================

def _build_analysis_dataframe(results):
    """Builds analysis DataFrame from scramble/OAAT results, filtering out baseline runs.
    Returns: (df, param_names, metric_names)
    """
    valid = [r for r in results if r and r.get('label') != 'BASELINE']
    if not valid:
        return pd.DataFrame(), [], METRICS

    data = []
    for r in valid:
        row = {}
        for p_name, p_val in r.get('params', {}).items():
            if p_val is not None:
                row[p_name] = p_val
        row['CAGR']   = r.get('cagr', 0)
        row['Sharpe']  = r.get('sharpe', 0)
        row['Sortino'] = r.get('sortino', 0)
        row['Calmar']  = r.get('calmar', 0)
        row['SQN']     = r.get('sqn', 0)
        row['Kelly']   = r.get('kelly', 0)
        row['MaxDD']   = abs(r.get('max_dd_pct', 0))
        row['AvgDD']   = abs(r.get('avg_dd_pct', 0))
        data.append(row)

    df = pd.DataFrame(data)
    params = [c for c in df.columns if c not in METRICS]
    return df, params, METRICS


def compute_grouped_composite_score(df, profile='balanced'):
    """Calculates grouped composite z-score preventing double counting.
    Groups:
      1. Return         : z(CAGR)
      2. Risk-Adjusted  : max(z_Sharpe, z_Sortino)
      3. Tail Risk      : z(Calmar)
      4. Trade Quality  : max(z_SQN, z_Kelly)
      5. Drawdown (-)   : max(z_MaxDD, z_AvgDD)
    """
    z = pd.DataFrame(index=df.index)
    for m in METRICS:
        if m in df.columns and df[m].std() > 0:
            z[m] = (df[m] - df[m].mean()) / df[m].std()
        else:
            z[m] = 0.0

    g_ret  = z['CAGR']
    g_radj = z[['Sharpe', 'Sortino']].max(axis=1)
    g_tail = z['Calmar']
    g_tq   = z[['SQN', 'Kelly']].max(axis=1)
    g_dd   = z[['MaxDD', 'AvgDD']].max(axis=1)

    w_ret, w_dd = 1.0, 1.0
    if profile == 'aggressive':
        w_ret = 2.0
    elif profile == 'conservative':
        w_dd = 2.0

    return w_ret * g_ret + g_radj + g_tail + g_tq - w_dd * g_dd


def _add_composite_scores(df):
    """Appends composite scores across all three profiles."""
    df['Composite_Score_Balanced']     = compute_grouped_composite_score(df, 'balanced')
    df['Composite_Score_Aggressive']   = compute_grouped_composite_score(df, 'aggressive')
    df['Composite_Score_Conservative'] = compute_grouped_composite_score(df, 'conservative')
    df['Composite_Score'] = df['Composite_Score_Balanced']
    return df


def benjamini_hochberg(p_values, alpha=0.05):
    """Benjamini-Hochberg False Discovery Rate (FDR) correction.
    Returns: (significant_mask, adjusted_p_values)
    """
    p_arr = np.array(p_values, dtype=float)
    n = len(p_arr)
    if n == 0:
        return np.array([], dtype=bool), np.array([])

    sorted_idx = np.argsort(p_arr)
    sorted_p = p_arr[sorted_idx]

    adjusted = np.empty(n)
    adjusted[n - 1] = sorted_p[n - 1]
    for i in range(n - 2, -1, -1):
        adjusted[i] = min(adjusted[i + 1], sorted_p[i] * n / (i + 1))
    adjusted = np.minimum(adjusted, 1.0)

    adj_orig = np.empty(n)
    adj_orig[sorted_idx] = adjusted
    return adj_orig < alpha, adj_orig


def calculate_extended_metrics(res, config):
    """Augments result dictionary with CAGR, Sortino, Calmar, SQN, and Kelly metrics."""
    eq_curve = res.get('equity_curve')
    tdf = res.get('trades_df')

    if eq_curve is None or eq_curve.empty:
        return res

    initial_capital = config.risk.initial_capital
    final_equity = eq_curve.iloc[-1]

    # CAGR
    total_days = (eq_curve.index[-1] - eq_curve.index[0]).total_seconds() / (24 * 3600) if len(eq_curve) > 1 else 1.0
    years = total_days / 365.25
    cagr = ((final_equity / initial_capital) ** (1 / years)) - 1 if years > 0 else 0

    # Returns
    returns_series = eq_curve.pct_change().dropna()
    bar_type = getattr(config.data, 'bar_type', 'time')
    ann_factor = get_annualization_factor(config.data.interval, df_len=len(eq_curve),
                                          total_days=total_days, bar_type=bar_type)

    # Sortino
    downside_sq = np.minimum(returns_series, 0) ** 2
    semideviation = np.sqrt(downside_sq.mean()) * np.sqrt(ann_factor)
    sortino = (cagr / semideviation) if semideviation > 0 else 0

    # Drawdowns
    max_dd_pct = res.get('max_dd_pct', 0)
    peak = eq_curve.cummax()
    drawdown = (eq_curve - peak) / peak
    avg_dd_pct = abs(drawdown[drawdown < 0].mean() * 100) if not drawdown[drawdown < 0].empty else 0.0

    max_dd_dec = abs(max_dd_pct) / 100.0
    calmar = cagr / max_dd_dec if max_dd_dec > 0 else 0

    # SQN and Kelly
    sqn = 0.0
    kelly = 0.0
    if tdf is not None and not tdf.empty:
        n_trades = len(tdf)
        pnl = tdf['pnl']
        std_pnl = pnl.std()
        mean_pnl = pnl.mean()
        if std_pnl > 0 and n_trades > 0:
            sqn = np.sqrt(n_trades) * (mean_pnl / std_pnl)

        wins = tdf[tdf['pnl'] > 0]
        losses = tdf[tdf['pnl'] < 0]
        win_rate = len(wins) / n_trades if n_trades > 0 else 0
        avg_win = wins['pnl'].mean() if len(wins) > 0 else 0
        avg_loss = abs(losses['pnl'].mean()) if len(losses) > 0 else 0

        if avg_loss > 0:
            payoff_ratio = avg_win / avg_loss
            kelly = win_rate - ((1 - win_rate) / payoff_ratio)

    res['cagr'] = cagr * 100
    res['sortino'] = sortino
    res['calmar'] = calmar
    res['sqn'] = sqn
    res['kelly'] = kelly
    res['avg_dd_pct'] = avg_dd_pct
    return res


# =====================================================================
#  OAAT ANALYSIS (One-At-A-Time)
# =====================================================================

def run_oaat_analysis(base_config, dm_data, param_name, vals=None):
    """Systematically evaluates backtest performance across a single parameter grid."""
    meta = SCRAMBLE_PARAMS.get(param_name) or SCRAMBLE_DEFAULT_PARAMS.get(param_name)
    if not meta:
        print(f"Error: Parameter '{param_name}' not found in SCRAMBLE_PARAMS.")
        return []

    print(f"\n{'='*70}")
    print(f"  ONE-AT-A-TIME (OAAT) ANALYSIS : {param_name}")
    print(f"  Testing {len(vals)} values")
    print(f"{'='*70}")

    all_ind, all_fund, m_times, valid = dm_data
    temp_engine = BacktestEngine(base_config, None)
    precalc_mask, precalc_fund = temp_engine.precalculate_masks(all_ind, all_fund, m_times, valid)

    configs = []
    for v in vals:
        cfg = copy.deepcopy(base_config)
        cfg.system.generate_report_file = False
        cfg.system.generate_plot_file = False
        cfg.system.generate_trade_log = False

        if param_name in SCRAMBLE_PARAMS:
            sub = _get_subconfig(cfg, param_name)
            setattr(sub, param_name, v)
        else:
            cfg.risk.default_settings[param_name] = v
        configs.append(cfg)

    n_workers = mp.cpu_count()
    shared = {
        'base_config': base_config,
        'all_ind': all_ind, 'all_fund': all_fund,
        'm_times': m_times, 'valid': valid,
        'precalc_mask': precalc_mask, 'precalc_fund': precalc_fund
    }

    results = []
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(shared,)) as pool:
        for i, res in enumerate(tqdm(
            pool.imap(_worker_scramble, configs),
            total=len(configs), desc="  OAAT", unit="iter", ncols=80
        )):
            if res:
                res['label'] = f'OAAT_{i}'
                res['params'] = _extract_params(configs[i])
                results.append(res)
    return results


# =====================================================================
#  FEATURE IMPORTANCE (Random Forest)
# =====================================================================

def get_feature_importances(enriched_results, n_estimators=300):
    """Calculates Random Forest Feature Importance from scrambling results.
    Returns: (rf_importances_series, analysis_df)
    """
    df, params, _ = _build_analysis_dataframe(enriched_results)
    if df.empty:
        return pd.Series(dtype=float), pd.DataFrame()

    df = _add_composite_scores(df)

    rf_importances = pd.Series(0.0, index=params)
    valid_params = [p for p in params if df[p].nunique() > 1]

    if valid_params:
        X = df[valid_params]
        y = df['Composite_Score']
        rf = RandomForestRegressor(n_estimators=n_estimators, random_state=42,
                                    n_jobs=-1, max_depth=8)
        rf.fit(X, y)
        rf_importances[valid_params] = rf.feature_importances_

    rf_importances = rf_importances.sort_values(ascending=False)
    return rf_importances, df


# =====================================================================
#  OVERFITTING DETECTION FUNCTIONS
# =====================================================================

def detect_cliff_plateau(df, param_name, score_col='Composite_Score', n_bins=8):
    """Analyzes response curve gradient to detect cliff vs plateau regions.
    Returns dict:
      type            : 'plateau' | 'cliff' | 'mixed' | 'insufficient_data'
      stability_score : 0.0-1.0
      max_gradient    : float
      bin_means       : list
      bin_edges       : list
    """
    if param_name not in df.columns or df[param_name].nunique() < 5:
        return {'type': 'insufficient_data', 'stability_score': 0.5,
                'max_gradient': 0.0, 'bin_means': [], 'bin_edges': []}

    try:
        col = df[[param_name, score_col]].dropna()
        col = col[~np.isinf(col[score_col])]
        if len(col) < 15:
            return {'type': 'insufficient_data', 'stability_score': 0.5,
                    'max_gradient': 0.0, 'bin_means': [], 'bin_edges': []}

        col['bin'] = pd.qcut(col[param_name], q=n_bins, duplicates='drop')
        stats = col.groupby('bin', observed=True).agg(
            mean=(score_col, 'mean'),
            count=(score_col, 'count'),
            param_median=(param_name, 'median')
        ).sort_index()

        if len(stats) < 3:
            return {'type': 'insufficient_data', 'stability_score': 0.5,
                    'max_gradient': 0.0, 'bin_means': [], 'bin_edges': []}

        means = stats['mean'].values
        edges = stats['param_median'].values.tolist()
        score_range = means.max() - means.min()

        if score_range < 1e-9:
            return {'type': 'plateau', 'stability_score': 1.0,
                    'max_gradient': 0.0, 'bin_means': means.tolist(), 'bin_edges': edges}

        gradients = np.abs(np.diff(means)) / score_range
        max_grad = float(gradients.max())
        avg_grad = float(gradients.mean())
        stability = round(max(0.0, 1.0 - max_grad * 2), 3)

        if max_grad < 0.15:
            ptype = 'plateau'
        elif max_grad > 0.40:
            ptype = 'cliff'
        else:
            ptype = 'mixed'

        return {
            'type': ptype,
            'stability_score': stability,
            'max_gradient': round(max_grad, 3),
            'avg_gradient': round(avg_grad, 3),
            'optimal_bin_idx': int(np.argmax(means)),
            'bin_means': means.tolist(),
            'bin_edges': edges,
        }
    except Exception as e:
        return {'type': 'error', 'stability_score': 0.5,
                'max_gradient': 0.0, 'bin_means': [], 'bin_edges': [],
                'error': str(e)}


def analyze_sensitivity(enriched_results, output_dir="results"):
    """Analyzes scrambled results: correlation matrix, RF importance,
    BH-FDR correction, sweet spot charts, and summary reports."""
    os.makedirs(output_dir, exist_ok=True)
    report_file = os.path.join(output_dir, "PARAMETER_SENSITIVITY_report.txt")
    plot_file = os.path.join(output_dir, "PARAMETER_SENSITIVITY_plot.png")
    plot_sweet_file = os.path.join(output_dir, "PARAMETER_SENSITIVITY_sweet_spots.png")

    df, params, metrics = _build_analysis_dataframe(enriched_results)
    if df.empty:
        print("No valid results found to analyze.")
        return

    print(f"\nPerforming sensitivity analysis on {len(df)} simulation runs...")
    df = _add_composite_scores(df)

    print("  Evaluating Cliff/Plateau response curves...")
    cliff_results = {}
    for p in params:
        cliff_results[p] = detect_cliff_plateau(df, p)

    corr_matrix = pd.DataFrame(0.0, index=params, columns=metrics)
    pval_matrix = pd.DataFrame(1.0, index=params, columns=metrics)

    for p in params:
        for m in metrics:
            if df[p].nunique() > 1:
                corr, pval = scipy_stats.spearmanr(df[p], df[m])
                corr_matrix.loc[p, m] = corr
                pval_matrix.loc[p, m] = pval

    corr_matrix = corr_matrix.astype(float).fillna(0)
    pval_matrix = pval_matrix.astype(float).fillna(1.0)

    all_pvals = pval_matrix.values.flatten()
    sig_mask, adj_pvals = benjamini_hochberg(all_pvals, alpha=0.05)
    adj_pval_matrix = pd.DataFrame(
        adj_pvals.reshape(pval_matrix.shape),
        index=pval_matrix.index, columns=pval_matrix.columns
    )

    rf_importances = pd.Series(0.0, index=params)
    valid_params = [p for p in params if df[p].nunique() > 1]
    if valid_params:
        X = df[valid_params]
        y = df['Composite_Score']
        rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1, max_depth=8)
        rf.fit(X, y)
        rf_importances[valid_params] = rf.feature_importances_
    rf_importances = rf_importances.sort_values(ascending=False)

    abs_sum = corr_matrix.abs().sum(axis=1)
    sorted_params = abs_sum.sort_values(ascending=False).index

    with open(report_file, 'w', encoding='utf-8') as f:
        report_gen_time = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
        f.write("=" * 90 + "\n")
        f.write(f"{'PARAMETER SENSITIVITY ANALYSIS REPORT':^90}\n")
        f.write("=" * 90 + "\n")
        f.write(f"Generated: {report_gen_time}\n\n")

        # A. Spearman Correlation
        f.write("A. SPEARMAN CORRELATION SUMMARY & BH-FDR ADJUSTED SIGNIFICANCE\n")
        f.write("-" * 90 + "\n")
        f.write("Note: Values in parentheses are NOT statistically significant post BH-FDR correction (adj p > 0.05).\n\n")

        header = f"{'Parameter':<32}"
        for m in metrics:
            header += f" | {m:>7}"
        f.write(header + "\n")
        f.write("-" * (32 + 10 * len(metrics)) + "\n")

        for p in sorted_params:
            row_strs = []
            for m in metrics:
                val = corr_matrix.loc[p, m]
                adj_p = adj_pval_matrix.loc[p, m]
                if adj_p > 0.05:
                    row_strs.append(f"({val:5.2f})")
                else:
                    row_strs.append(f"{val:7.2f}")
            line = f"{p:<32}"
            for s in row_strs:
                line += f" | {s:>7}"
            f.write(line + "\n")

        # B. Binning Analysis
        f.write(f"\n\nB. BINNING ANALYSIS — TOP 5 MOST INFLUENTIAL PARAMETERS\n")
        f.write("-" * 90 + "\n")
        f.write("Parameters partitioned into 5 quantile bins (Very Low -> Very High).\n\n")

        bin_labels = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        for p in sorted_params[:5]:
            if df[p].nunique() < 5:
                continue
            f.write(f">>> {p.upper()}\n")
            try:
                df['_Bin'] = pd.qcut(df[p], q=5, labels=bin_labels, duplicates='drop')
                grouped = df.groupby('_Bin', observed=True)[metrics + [p]].mean()
                gz = df.groupby('_Bin', observed=True)['Composite_Score'].mean()

                f.write(f"{'Bin':<12} | {'Avg.Value':>12} | {'CAGR':>7} | {'Sharpe':>7} | {'Sortino':>7} | {'Calmar':>7} | {'SQN':>6} | {'MaxDD':>7} | {'Z-Score':>8}\n")
                f.write("-" * 95 + "\n")
                for idx, row in grouped.iterrows():
                    if pd.isna(row[p]):
                        continue
                    z_val = gz.get(idx, 0)
                    f.write(f"{idx:<12} | {row[p]:12.2f} | {row['CAGR']:7.2f} | {row['Sharpe']:7.2f} | "
                            f"{row['Sortino']:7.2f} | {row['Calmar']:7.2f} | {row['SQN']:6.2f} | "
                            f"{row['MaxDD']:7.2f} | {z_val:8.2f}\n")
                f.write("\n")
            except Exception as e:
                f.write(f"  Calculation error: {e}\n\n")

        # C. Cliff / Plateau Analysis
        f.write(f"\n\nC. CLIFF / PLATEAU STABILITY AUDIT\n")
        f.write("-" * 90 + "\n")
        f.write(f"  {'Parameter':<30} | {'Type':>10} | {'Stability':>10} | {'Max Grad.':>10} | {'Risk':>8}\n")
        f.write("  " + "-" * 78 + "\n")
        for p in sorted_params:
            cr = cliff_results.get(p, {})
            ptype = cr.get('type', 'N/A')
            stab = cr.get('stability_score', 0)
            mg = cr.get('max_gradient', 0)
            if ptype in ('plateau', 'mixed', 'cliff'):
                risk_label = 'LOW' if ptype == 'plateau' else ('MED' if ptype == 'mixed' else 'HIGH')
                f.write(f"  {p:<30} | {ptype.upper():>10} | {stab:10.3f} | {mg:10.3f} | {risk_label:>8}\n")

        # D. RF Feature Importance
        f.write("\n\nD. RANDOM FOREST FEATURE IMPORTANCE\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Parameter':<35} | {'Importance (%)':>15}\n")
        f.write("-" * 55 + "\n")
        for p, imp in rf_importances.items():
            if imp > 0:
                f.write(f"{p:<35} | {imp*100:15.2f}%\n")

        # E. Optimum Recommendations
        f.write(f"\n\nE. OPTIMAL PARAMETER RECOMMENDATIONS BY RISK PROFILE\n")
        f.write("-" * 90 + "\n")

        profiles = {
            'BALANCED': 'Composite_Score_Balanced',
            'AGGRESSIVE': 'Composite_Score_Aggressive',
            'CONSERVATIVE': 'Composite_Score_Conservative',
        }

        for prof_name, score_col in profiles.items():
            f.write(f"\n>>> PROFILE: {prof_name}\n")
            f.write(f"{'Parameter':<35} | {'Recommended':>15} | {'Cluster':>15} | {'Avg Z-Score':>11}\n")
            f.write("-" * 85 + "\n")
            for p in sorted_params:
                if df[p].nunique() < 3:
                    continue
                try:
                    df['_Bin_R'] = pd.qcut(df[p], q=3, labels=['Low', 'Medium', 'High'], duplicates='drop')
                    gs = df.groupby('_Bin_R', observed=True)[score_col].mean()
                    best_bin = gs.idxmax()
                    best_score = gs.max()
                    if pd.isna(best_score):
                        continue
                    rec_val = df[df['_Bin_R'] == best_bin][p].median()
                    f.write(f"{p:<35} | {rec_val:15.2f} | {best_bin:>15} | {best_score:11.2f}\n")
                except Exception:
                    pass
            f.write("\n")

    print(f"  Report saved: {report_file}")

    # Heatmap
    plt.figure(figsize=(10, max(4, len(corr_matrix) * 0.4 + 2)))
    sns.heatmap(corr_matrix.loc[sorted_params], annot=True, fmt=".2f",
                cmap="coolwarm_r", center=0,
                cbar_kws={'label': 'Spearman Correlation'},
                linewidths=0.5, vmin=-1, vmax=1)
    plt.title('Parameter Sensitivity (Spearman Rank Correlation)\n[BH-FDR corrected]',
              fontsize=13, weight='bold', pad=15)
    plt.ylabel('Parameters', fontsize=11)
    plt.xlabel('Metrics', fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Heatmap saved: {plot_file}")

    # Sweet Spot Charts
    top_n = min(4, len(valid_params))
    top_params = rf_importances.index[:top_n]

    if len(top_params) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        for i, p in enumerate(top_params):
            if i >= 4:
                break
            ax = axes[i]
            x = df[p]
            y = df['Composite_Score_Balanced']

            ax.scatter(x, y, alpha=0.3, color='royalblue', s=15)

            if x.nunique() > 4:
                try:
                    n_sweet_bins = min(12, x.nunique())
                    df_temp = pd.DataFrame({'x': x, 'y': y}).dropna()
                    df_temp = df_temp[~np.isinf(df_temp['y'])]
                    df_temp['bin'] = pd.qcut(df_temp['x'], q=n_sweet_bins, duplicates='drop')
                    bin_stats = df_temp.groupby('bin', observed=True).agg(
                        x_med=('x', 'median'), y_mean=('y', 'mean'),
                        y_std=('y', 'std'), count=('y', 'count')
                    ).sort_index()

                    bx = bin_stats['x_med'].values
                    by = bin_stats['y_mean'].values
                    bstd = bin_stats['y_std'].fillna(0).values
                    bcount = bin_stats['count'].values
                    bse = bstd / np.sqrt(np.maximum(bcount, 1))

                    ax.plot(bx, by, color='crimson', linewidth=2.5, marker='o',
                            markersize=5, label='Bin Mean', zorder=5)
                    ax.fill_between(bx, by - 1.96 * bse, by + 1.96 * bse,
                                    color='crimson', alpha=0.15, label='95% Confidence Band')
                    ax.legend(fontsize=8)
                except Exception:
                    pass

            ax.set_title(f"Sweet Spot: {p}\n(RF Imp: {rf_importances[p]*100:.1f}%)",
                         fontsize=11, weight='bold')
            ax.set_xlabel(p, fontsize=9)
            ax.set_ylabel("Composite Score (Balanced)", fontsize=9)
            ax.grid(True, linestyle=':', alpha=0.6)

        for j in range(i + 1, 4):
            axes[j].set_visible(False)

        plt.tight_layout()
        plt.savefig(plot_sweet_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Sweet Spots chart saved: {plot_sweet_file}")


# =====================================================================
#  MAIN
# =====================================================================

if __name__ == "__main__":
    mp.freeze_support()

    parser = argparse.ArgumentParser(description="Parameter Sensitivity Bot")
    parser.add_argument("--mode", choices=["scramble", "oaat"], default="scramble",
                        help="scramble: randomize all parameters | oaat: vary single parameter")
    parser.add_argument("--param", type=str, help="Parameter name for OAAT mode")
    parser.add_argument("--min", type=float, help="Minimum value for OAAT mode")
    parser.add_argument("--max", type=float, help="Maximum value for OAAT mode")
    parser.add_argument("--step", type=float, help="Step value for OAAT mode")
    parser.add_argument("--iters", type=int, default=300, help="Number of iterations (default: 300)")

    args = parser.parse_args()

    print("=" * 70)
    print(f"{'PARAMETER SENSITIVITY BOT':^70}")
    print(f"{'Mode: ' + args.mode.upper():^70}")
    print("=" * 70)

    config = BacktestConfig()
    config.system.generate_report_file = False
    config.system.generate_plot_file = False
    config.system.generate_trade_log = False

    print("\nPreparing market data...")
    dm = DataManager(config, offline_mode=True)
    all_ind, all_fund, m_times, valid = dm.prepare_data()
    dm_data = (all_ind, all_fund, m_times, valid)

    if args.mode == "scramble":
        print(f"\nLaunching {args.iters} parameter scrambling iterations...")
        raw_results = run_parameter_scrambling(config, dm_data, n_iterations=args.iters)
        print("\nCalculating extended metrics...")
        enriched = [calculate_extended_metrics(r, config) for r in tqdm(raw_results, desc="Computing") if r]
        if enriched:
            analyze_sensitivity(enriched)

    elif args.mode == "oaat":
        if not args.param or args.min is None or args.max is None or args.step is None:
            print("\nERROR: OAAT mode requires --param, --min, --max, and --step arguments.")
            exit(1)
        meta = SCRAMBLE_PARAMS.get(args.param) or SCRAMBLE_DEFAULT_PARAMS.get(args.param)
        if meta and meta['type'] == 'int':
            vals = list(range(int(args.min), int(args.max) + 1, int(args.step)))
        else:
            vals = list(np.arange(args.min, args.max + args.step, args.step))
        raw_results = run_oaat_analysis(config, dm_data, args.param, vals)
        if raw_results:
            enriched = [calculate_extended_metrics(r, config) for r in raw_results if r]
            if enriched:
                analyze_sensitivity(enriched)
        else:
            exit(1)

    print(f"\n{'='*70}")
    print(f"{'ANALYSIS COMPLETE':^70}")
    print(f"{'='*70}")

    try:
        import winsound
        winsound.Beep(1000, 300)
        winsound.Beep(1200, 300)
        winsound.Beep(1000, 300)
    except Exception:
        pass
