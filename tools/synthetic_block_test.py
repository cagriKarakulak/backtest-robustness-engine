import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
    if sys.stderr.encoding != 'utf-8':
        sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

"""
=============================================================================
SYNTHETIC BLOCK BOOTSTRAP / RESAMPLING ROBUSTNESS TEST ENGINE
=============================================================================
Quant-Grade Synthetic Scenario Generator & Path-Dependency Robustness Tester

Key Quant Methodologies:
1. Cross-Asset Synchronous Splicing:
   - Shared timeline block-partitioning preserves multi-asset correlations,
     cross-sectional dispersion, and joint market shocks (BTC/ETH beta).
2. Continuous Geometric Price Reconstruction (Zero-Gap Splicing):
   - Each block is scaled relative to the previous block's closing price:
     P_new(t) = P(t) * (Close_prev / Open_curr)
   - Zero artificial gaps/spikes; candle bodies, wicks, True Range, ATR% 
     and percentage returns are 100% mathematically preserved.
3. Dynamic Indicator Re-computation:
   - Strategy indicators (SMA, ATR, Volatility, etc.)
     are re-calculated from scratch on the newly generated synthetic price series.
4. Monte Carlo Hypothesis Testing & Permutation p-Values:
   - Calculates p-values for Sharpe, RAR%, and Profit Factor against H0
     (historical sequence luck / path dependency).
5. Granular CSV & Reporting:
   - Exports all trades for all scenarios, scenario summary metrics,
     and daily/bar-level equity curves to CSV.
=============================================================================
"""

import copy
import random
import codecs
import json
import io
import time
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timezone
from scipy import stats as scipy_stats
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
import gc

from config.config import BacktestConfig
from core.data import DataManager
from core.engine import BacktestEngine
from core.strategy import Strategy
from analysis.stats import calculate_drawdowns, get_annualization_factor


# =====================================================================
#  METRIC FUNCTIONS
# =====================================================================

def calculate_rar(equity_curve, interval, config=None):
    """Linear regression slope (log equity) annualized."""
    values = equity_curve.values if hasattr(equity_curve, 'values') else np.array(equity_curve)
    values = values[values > 0]
    if len(values) < 10:
        return 0.0
    log_eq = np.log(values)
    x = np.arange(len(log_eq))
    slope, intercept, r_value, p_value, std_err = scipy_stats.linregress(x, log_eq)
    
    total_days = None
    bar_type = 'time'
    if config:
        bar_type = getattr(config.data, 'bar_type', 'time')
    if hasattr(equity_curve, 'index') and len(equity_curve.index) > 1:
        total_days = (equity_curve.index[-1] - equity_curve.index[0]).total_seconds() / (24 * 3600)
        
    ann_factor = get_annualization_factor(interval, df_len=len(values), total_days=total_days, bar_type=bar_type)
    rar_pct = (np.exp(slope * ann_factor) - 1) * 100
    return rar_pct

def calculate_r_cubed(rar_pct, max_dd_pct):
    """R-cubed = RAR% / Max Drawdown%."""
    if max_dd_pct <= 0.01:
        return 100.0 if rar_pct > 0 else 0.0
    return rar_pct / max_dd_pct

def calculate_regression_r_squared(equity_curve):
    """Log-linear regression R^2 of equity curve."""
    if equity_curve is None or len(equity_curve) < 10:
        return 0.0
    values = equity_curve.values if hasattr(equity_curve, 'values') else np.array(equity_curve)
    values = values[values > 0]
    if len(values) < 10:
        return 0.0
    log_eq = np.log(values)
    x = np.arange(len(log_eq))
    _, _, r_value, _, _ = scipy_stats.linregress(x, log_eq)
    return r_value ** 2

def evaluate_backtest_result(eq_curve, tdf, final_eq, config, label=""):
    """Calculates quant performance metrics from backtest output."""
    if eq_curve is None or eq_curve.empty:
        return None
    _, max_dd, avg_dd, _, _ = calculate_drawdowns(eq_curve)
    rar = calculate_rar(eq_curve, config.data.interval, config=config)
    r3 = calculate_r_cubed(rar, max_dd)
    r2 = calculate_regression_r_squared(eq_curve)
    
    total_days = (eq_curve.index[-1] - eq_curve.index[0]).total_seconds() / (24 * 3600) if len(eq_curve) > 1 else 1.0
    bar_type = getattr(config.data, 'bar_type', 'time')
    ann_f = get_annualization_factor(config.data.interval, df_len=len(eq_curve), total_days=total_days, bar_type=bar_type)
    returns = eq_curve.pct_change().dropna()
    sharpe = (returns.mean() / returns.std()) * np.sqrt(ann_f) if returns.std() > 0 else 0.0
    total_ret = ((eq_curve.iloc[-1] / config.risk.initial_capital) - 1) * 100
    n_trades = len(tdf) if tdf is not None and not tdf.empty else 0
    win_rate = 0.0
    profit_factor = 0.0
    expectancy = 0.0
    
    tdf_slim = None
    if tdf is not None and not tdf.empty:
        win_rate = (len(tdf[tdf['pnl'] > 0]) / len(tdf)) * 100
        gross_profit = tdf[tdf['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(tdf[tdf['pnl'] < 0]['pnl'].sum())
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_loss == 0 and gross_profit > 0:
            profit_factor = 10.0
        else:
            profit_factor = 0.0        
            
        avg_win = tdf[tdf['pnl'] > 0]['pnl'].mean() if len(tdf[tdf['pnl'] > 0]) > 0 else 0.0
        avg_loss = abs(tdf[tdf['pnl'] < 0]['pnl'].mean()) if len(tdf[tdf['pnl'] < 0]) > 0 else 0.0
        win_rate_dec = win_rate / 100.0
        expectancy = (win_rate_dec * avg_win) - ((1.0 - win_rate_dec) * avg_loss)
        
        wanted_cols = [c for c in ['symbol', 'direction', 'entry_time', 'exit_time', 'entry_price', 'exit_price', 'size', 'pnl', 'pnl_pct', 'exit_reason', 'holding_bars', 'return_pct'] if c in tdf.columns]
        tdf_slim = tdf[wanted_cols].copy() if wanted_cols else tdf.copy()

    return {
        'label': label,
        'equity_curve': eq_curve.copy(),
        'trades_df': tdf_slim,
        'final_equity': final_eq,
        'total_return_pct': total_ret,
        'rar_pct': rar,
        'max_dd_pct': max_dd,
        'r_cubed': r3,
        'r_squared': r2,
        'sharpe': sharpe,
        'n_trades': n_trades,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'expectancy': expectancy,
    }


# =====================================================================
#  SYNTHETIC PRICE & PORTFOLIO DATA GENERATOR
# =====================================================================

def generate_block_slices(total_bars, block_size=30, method='shuffle', rng=None):
    """Partitions master timeline into (start_idx, end_idx) slice tuples."""
    if rng is None:
        rng = np.random.RandomState()
        
    slices = []
    
    if method == 'shuffle':
        num_blocks = max(1, total_bars // block_size)
        raw_slices = []
        for i in range(num_blocks):
            s_idx = i * block_size
            e_idx = (i + 1) * block_size if i < num_blocks - 1 else total_bars
            raw_slices.append((s_idx, e_idx))
            
        perm = rng.permutation(len(raw_slices))
        slices = [raw_slices[p] for p in perm]
        
    elif method == 'stationary':
        p_geom = 1.0 / max(2, block_size)
        current_len = 0
        while current_len < total_bars:
            b_len = rng.geometric(p_geom)
            b_len = min(b_len, total_bars - current_len)
            start_idx = rng.randint(0, max(1, total_bars - b_len))
            slices.append((start_idx, start_idx + b_len))
            current_len += b_len
            
    else:  # moving block bootstrap
        current_len = 0
        while current_len < total_bars:
            b_len = min(block_size, total_bars - current_len)
            start_idx = rng.randint(0, max(1, total_bars - b_len))
            slices.append((start_idx, start_idx + b_len))
            current_len += b_len
            
    return slices


def create_synthetic_portfolio_dataset(all_raw_ohlcv, all_funding_data, m_times, valid_symbols, config, block_size=30, method='shuffle', seed=None):
    """
    High-performance, low-memory synthetic dataset generator utilizing NumPy 2D array slicing.
    """
    rng = np.random.RandomState(seed)
    total_bars = len(m_times)
    slices = generate_block_slices(total_bars, block_size=block_size, method=method, rng=rng)
    
    strategy = Strategy(config)
    synthetic_indicators = {}
    synthetic_funding = {}
    master_index = pd.Index(m_times)
    
    ohlcv_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    
    for symbol in valid_symbols:
        raw_arr = all_raw_ohlcv[symbol]
        synth_arr = np.empty_like(raw_arr)
        target_idx = 0
        last_close = None
        
        for s_idx, e_idx in slices:
            chunk = raw_arr[s_idx:e_idx]
            chunk_len = len(chunk)
            if chunk_len == 0:
                continue
                
            write_end = min(total_bars, target_idx + chunk_len)
            actual_len = write_end - target_idx
            chunk_to_write = chunk[:actual_len].copy()
            
            valid_mask = ~np.isnan(chunk_to_write[:, 3])  # col 3: Close
            if np.any(valid_mask):
                first_valid_idx = np.where(valid_mask)[0][0]
                first_open = chunk_to_write[first_valid_idx, 0]  # col 0: Open
                
                if last_close is not None and first_open > 0 and not np.isnan(first_open):
                    scale = last_close / first_open
                    chunk_to_write[:, 0:4] *= scale
                    
                last_valid_idx = np.where(valid_mask)[0][-1]
                last_close = chunk_to_write[last_valid_idx, 3]
                
            synth_arr[target_idx:write_end] = chunk_to_write
            target_idx = write_end
            if target_idx >= total_bars:
                break
                
        df_synthetic_raw = pd.DataFrame(synth_arr, index=master_index, columns=ohlcv_cols)
        df_synth_calc = strategy.calculate_indicators(df_synthetic_raw, symbol=symbol)
        synthetic_indicators[symbol] = df_synth_calc if df_synth_calc is not None else df_synthetic_raw

    for symbol in valid_symbols:
        df_fund = all_funding_data.get(symbol)
        synthetic_funding[symbol] = df_fund if (df_fund is not None and not df_fund.empty) else pd.DataFrame(columns=['fundingRate'])

    return synthetic_indicators, synthetic_funding, m_times, valid_symbols


# =====================================================================
#  MULTIPROCESSING WORKER FUNCTIONS
# =====================================================================
_shared_data = {}
_shared_dm = None

def _init_synthetic_worker(shared):
    """Initializes shared memory payload per worker process."""
    global _shared_data, _shared_dm
    _shared_data = shared
    if 'base_config' in shared:
        _shared_dm = DataManager(shared['base_config'], offline_mode=True)

def _worker_run_synthetic_scenario(args):
    """Generates and executes a single synthetic scenario within a worker."""
    scenario_idx, seed, block_size, method = args
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        d = _shared_data
        base_cfg = d['base_config']
        
        synth_ind, synth_fund, synth_times, valid = create_synthetic_portfolio_dataset(
            d['all_raw_ohlcv'], d['all_fund'], d['m_times'], d['valid'],
            base_cfg, block_size=block_size, method=method, seed=seed
        )
        
        engine = BacktestEngine(base_cfg, _shared_dm)
        precalc_mask, precalc_fund = engine.precalculate_masks(synth_ind, synth_fund, synth_times, valid)
        
        eq_curve, tdf, final_eq, tot_fund, wipe_reason, _corr_log = engine.run(
            synth_ind, synth_fund, synth_times, valid,
            precalc_dynamic_mask=precalc_mask,
            precalc_funding_map=precalc_fund
        )
        
        if eq_curve is None or eq_curve.empty:
            return None
            
        res = evaluate_backtest_result(eq_curve, tdf, final_eq, base_cfg, label=f"Scenario_{scenario_idx+1}")
        if res:
            res['scenario_id'] = scenario_idx + 1
            res['seed'] = seed
            res['block_size'] = block_size
            res['method'] = method
            res['wipe_reason'] = wipe_reason
            return res
        return None
    except Exception as e:
        return None
    finally:
        gc.collect()
        sys.stdout = old_stdout


# =====================================================================
#  MAIN SYNTHETIC BLOCK TEST RUNNER
# =====================================================================

def run_synthetic_block_test(base_config, dm, n_scenarios=100, block_size=30, method='shuffle', max_workers=None):
    """Executes memory-optimized Synthetic Scenario & Block Bootstrap Test."""
    print(f"\n{'='*75}")
    print(f"  SYNTHETIC SCENARIO & BLOCK BOOTSTRAP ROBUSTNESS TEST")
    print(f"  Scenarios: {n_scenarios} | Block Size: {block_size} bars | Method: {method.upper()}")
    print(f"{'='*75}")

    all_ind, all_fund, m_times, valid = dm.prepare_data()
    master_index = pd.Index(m_times)

    print("\n[1/3] Running Baseline Backtest (Historical Sequence)...")
    temp_engine = BacktestEngine(base_config, None)
    precalc_mask, precalc_fund = temp_engine.precalculate_masks(all_ind, all_fund, m_times, valid)
    
    baseline_engine = BacktestEngine(base_config, dm)
    b_eq, b_tdf, b_final_eq, b_tot_fund, b_wipe, _ = baseline_engine.run(
        all_ind, all_fund, m_times, valid,
        precalc_dynamic_mask=precalc_mask,
        precalc_funding_map=precalc_fund
    )
    
    baseline_res = evaluate_backtest_result(b_eq, b_tdf, b_final_eq, base_config, label="BASELINE")
    if baseline_res:
        print(f"  Baseline Completed -> Return: {baseline_res['total_return_pct']:.2f}%, "
              f"RAR: {baseline_res['rar_pct']:.2f}%, Sharpe: {baseline_res['sharpe']:.2f}, "
              f"Max DD: {baseline_res['max_dd_pct']:.2f}%, Trades: {baseline_res['n_trades']}")
    else:
        print("  [ERROR] Baseline backtest failed!")
        return None, []

    print("\n  [OPTIMIZATION] Converting dataset to NumPy matrices...")
    ohlcv_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    all_raw_ohlcv = {}
    for sym in valid:
        df_sym = all_ind[sym][ohlcv_cols].reindex(master_index)
        all_raw_ohlcv[sym] = df_sym.values.astype(np.float64)

    if max_workers is None:
        cpu_cnt = mp.cpu_count()
        n_workers = max(1, min(cpu_cnt - 2, 4))
    else:
        n_workers = max_workers
        
    print(f"\n[2/3] Simulating {n_scenarios} Synthetic Scenarios across {n_workers} CPU workers...")
    
    shared_payload = {
        'base_config': base_config,
        'all_raw_ohlcv': all_raw_ohlcv,
        'all_fund': all_fund,
        'm_times': m_times,
        'valid': valid
    }
    
    worker_args = []
    base_seed = int(time.time()) % 1000000
    for i in range(n_scenarios):
        seed_i = base_seed + (i * 37) + 1
        worker_args.append((i, seed_i, block_size, method))

    synthetic_results = []
    with mp.Pool(n_workers, initializer=_init_synthetic_worker, initargs=(shared_payload,), maxtasksperchild=10) as pool:
        for res in tqdm(
            pool.imap_unordered(_worker_run_synthetic_scenario, worker_args),
            total=n_scenarios, desc="  Synthetic Scenarios", unit="sim", ncols=80
        ):
            if res:
                synthetic_results.append(res)

    synthetic_results.sort(key=lambda x: x['scenario_id'])
    print(f"\n  Completed Valid Synthetic Scenarios: {len(synthetic_results)} / {n_scenarios}")

    if not synthetic_results:
        print("  [ERROR] No synthetic scenarios completed successfully.")
        return baseline_res, []

    print("\n[3/3] Exporting CSV and Generating Reports...")
    export_synthetic_csv_results(baseline_res, synthetic_results, base_config, m_times)

    stats_summary = compute_synthetic_hypothesis_tests(baseline_res, synthetic_results)

    report_file = getattr(base_config.system, 'synthetic_block_report_filename', 'results/SYNTHETIC_BLOCK_report.txt')
    plot_file = getattr(base_config.system, 'synthetic_block_plot_filename', 'results/SYNTHETIC_BLOCK_plot.png')
    
    generate_synthetic_report(baseline_res, synthetic_results, stats_summary, report_file, block_size, method)
    generate_synthetic_dashboard_plot(baseline_res, synthetic_results, stats_summary, plot_file, block_size, method)

    try:
        import winsound
        winsound.Beep(1000, 300)
        winsound.Beep(1200, 300)
        winsound.Beep(1000, 300)
    except Exception:
        pass

    return baseline_res, synthetic_results


# =====================================================================
#  STATISTICAL HYPOTHESIS TESTING & QUANT ANALYSIS
# =====================================================================

def compute_synthetic_hypothesis_tests(baseline, synthetic_results):
    """
    Monte Carlo Permutation Hypothesis Tests & Distribution Statistics:
    - H0: Strategy profitability is purely driven by historical market sequence luck.
    - p-value = (sum(Synthetic_Metric >= Baseline_Metric) + 1) / (N + 1)
    - A low p-value (< 0.05) proves the strategy possesses a genuine alpha advantage.
    """
    if not synthetic_results:
        return {}

    N = len(synthetic_results)
    rars = np.array([r['rar_pct'] for r in synthetic_results])
    sharpes = np.array([r['sharpe'] for r in synthetic_results])
    dds = np.array([r['max_dd_pct'] for r in synthetic_results])
    pfs = np.array([r['profit_factor'] for r in synthetic_results])
    r3s = np.array([r['r_cubed'] for r in synthetic_results])
    trades = np.array([r['n_trades'] for r in synthetic_results])
    win_rates = np.array([r['win_rate'] for r in synthetic_results])
    total_rets = np.array([r['total_return_pct'] for r in synthetic_results])

    base_rar = baseline['rar_pct'] if baseline else 0.0
    base_sharpe = baseline['sharpe'] if baseline else 0.0
    base_pf = baseline['profit_factor'] if baseline else 0.0
    base_dd = baseline['max_dd_pct'] if baseline else 0.0

    p_val_rar = (np.sum(rars >= base_rar) + 1.0) / (N + 1.0)
    p_val_sharpe = (np.sum(sharpes >= base_sharpe) + 1.0) / (N + 1.0)
    p_val_pf = (np.sum(pfs >= base_pf) + 1.0) / (N + 1.0)

    negative_rar_count = int(np.sum(rars < 0))
    wipeout_count = sum(1 for r in synthetic_results if r.get('wipe_reason') is not None or r['final_equity'] <= 1.0)
    
    median_rar = float(np.median(rars))
    robustness_ratio = (median_rar / base_rar) if base_rar > 0 else 0.0

    stats_dict = {
        'N': N,
        'p_value_rar': p_val_rar,
        'p_value_sharpe': p_val_sharpe,
        'p_value_profit_factor': p_val_pf,
        'negative_rar_count': negative_rar_count,
        'negative_rar_pct': (negative_rar_count / N) * 100.0,
        'wipeout_count': wipeout_count,
        'wipeout_pct': (wipeout_count / N) * 100.0,
        'robustness_ratio': robustness_ratio,
        'metrics': {
            'RAR%': {'base': base_rar, 'arr': rars},
            'Sharpe': {'base': base_sharpe, 'arr': sharpes},
            'Max DD%': {'base': base_dd, 'arr': dds},
            'Profit Factor': {'base': base_pf, 'arr': pfs},
            'R-cubed': {'base': baseline['r_cubed'] if baseline else 0.0, 'arr': r3s},
            'Win Rate%': {'base': baseline['win_rate'] if baseline else 0.0, 'arr': win_rates},
            'Trades': {'base': baseline['n_trades'] if baseline else 0, 'arr': trades},
            'Total Return%': {'base': baseline['total_return_pct'] if baseline else 0.0, 'arr': total_rets},
        }
    }
    return stats_dict


# =====================================================================
#  CSV DATA EXPORTER
# =====================================================================

def export_synthetic_csv_results(baseline, synthetic_results, config, m_times):
    """
    Exports synthetic simulation records:
    1. Scenario summary metrics -> 'synthetic_scenarios_summary.csv'
    2. Detailed trades log across all scenarios -> 'synthetic_trades_log.csv'
    3. Equity curves and confidence bands (P5, P50, P95) -> 'synthetic_equity_curves.csv'
    """
    summary_file = getattr(config.system, 'synthetic_summary_csv_filename', 'results/synthetic_scenarios_summary.csv')
    trades_file = getattr(config.system, 'synthetic_trades_csv_filename', 'results/synthetic_trades_log.csv')
    equity_file = getattr(config.system, 'synthetic_equity_csv_filename', 'results/synthetic_equity_curves.csv')

    os.makedirs(os.path.dirname(os.path.abspath(summary_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(trades_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(equity_file)), exist_ok=True)

    summary_rows = []
    if baseline:
        summary_rows.append({
            'Scenario_ID': 'BASELINE',
            'Method': 'HISTORICAL',
            'Block_Size': 0,
            'Total_Return_Pct': round(baseline['total_return_pct'], 2),
            'Annualized_Return_RAR_Pct': round(baseline['rar_pct'], 2),
            'Sharpe_Ratio': round(baseline['sharpe'], 4),
            'Max_Drawdown_Pct': round(baseline['max_dd_pct'], 2),
            'R_Cubed': round(baseline['r_cubed'], 4),
            'R_Squared': round(baseline['r_squared'], 4),
            'Total_Trades': baseline['n_trades'],
            'Win_Rate_Pct': round(baseline['win_rate'], 2),
            'Profit_Factor': round(baseline['profit_factor'], 4),
            'Expectancy_USD': round(baseline['expectancy'], 2),
            'Final_Equity_USD': round(baseline['final_equity'], 2),
        })

    for r in synthetic_results:
        summary_rows.append({
            'Scenario_ID': f"Scenario_{r['scenario_id']}",
            'Method': r.get('method', 'shuffle').upper(),
            'Block_Size': r.get('block_size', 0),
            'Total_Return_Pct': round(r['total_return_pct'], 2),
            'Annualized_Return_RAR_Pct': round(r['rar_pct'], 2),
            'Sharpe_Ratio': round(r['sharpe'], 4),
            'Max_Drawdown_Pct': round(r['max_dd_pct'], 2),
            'R_Cubed': round(r['r_cubed'], 4),
            'R_Squared': round(r['r_squared'], 4),
            'Total_Trades': r['n_trades'],
            'Win_Rate_Pct': round(r['win_rate'], 2),
            'Profit_Factor': round(r['profit_factor'], 4),
            'Expectancy_USD': round(r['expectancy'], 2),
            'Final_Equity_USD': round(r['final_equity'], 2),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(summary_file, index=False, encoding='utf-8-sig')
    print(f"  [OK] Summary scenario metrics saved to: {summary_file}")

    trade_dfs = []
    if baseline and baseline.get('trades_df') is not None and not baseline['trades_df'].empty:
        df_b_trades = baseline['trades_df'].copy()
        df_b_trades.insert(0, 'Scenario_ID', 'BASELINE')
        trade_dfs.append(df_b_trades)

    for r in synthetic_results:
        tdf = r.get('trades_df')
        if tdf is not None and not tdf.empty:
            df_s_trades = tdf.copy()
            df_s_trades.insert(0, 'Scenario_ID', f"Scenario_{r['scenario_id']}")
            trade_dfs.append(df_s_trades)

    if trade_dfs:
        df_all_trades = pd.concat(trade_dfs, ignore_index=True)
        df_all_trades.to_csv(trades_file, index=False, encoding='utf-8-sig')
        print(f"  [OK] Detailed trades log saved ({len(df_all_trades)} trades): {trades_file}")
    else:
        print("  [INFO] No trades recorded to save.")

    master_index = pd.Index(m_times)
    eq_dict = {'Timestamp': master_index}
    if baseline and baseline.get('equity_curve') is not None:
        eq_dict['Baseline'] = baseline['equity_curve'].reindex(master_index).ffill().values

    synth_curves = []
    for r in synthetic_results:
        ec = r.get('equity_curve')
        if ec is not None and not ec.empty:
            aligned_ec = ec.reindex(master_index).ffill().values
            eq_dict[f"Scenario_{r['scenario_id']}"] = aligned_ec
            synth_curves.append(aligned_ec)

    if synth_curves:
        arr_curves = np.array(synth_curves)
        eq_dict['Percentile_5'] = np.percentile(arr_curves, 5, axis=0)
        eq_dict['Median_P50'] = np.percentile(arr_curves, 50, axis=0)
        eq_dict['Percentile_95'] = np.percentile(arr_curves, 95, axis=0)

    df_equity = pd.DataFrame(eq_dict)
    df_equity.to_csv(equity_file, index=False, encoding='utf-8-sig')
    print(f"  [OK] Equity curves and bands saved to: {equity_file}")


# =====================================================================
#  REPORT GENERATION
# =====================================================================

def generate_synthetic_report(baseline, synthetic_results, stats_summary, filename, block_size, method):
    """Generates comprehensive Quant Robustness Report text."""
    lines = []
    lines.append("=" * 75)
    lines.append(f"{'SYNTHETIC SCENARIO & BLOCK BOOTSTRAP ROBUSTNESS REPORT':^75}")
    lines.append("=" * 75)
    lines.append(f"Generated At : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"Resampling   : {method.upper()} (Block Size: {block_size} bars)")
    lines.append(f"Total Scenarios Tested : {len(synthetic_results)}")
    lines.append("")

    if baseline:
        lines.append("-" * 75)
        lines.append(f"{'1. BASELINE METRICS (ACTUAL HISTORICAL SEQUENCE)':^75}")
        lines.append("-" * 75)
        lines.append(f"  Total Return     : {baseline['total_return_pct']:.2f}%")
        lines.append(f"  RAR% (Annualized): {baseline['rar_pct']:.2f}%")
        lines.append(f"  Sharpe Ratio     : {baseline['sharpe']:.2f}")
        lines.append(f"  Max Drawdown     : {baseline['max_dd_pct']:.2f}%")
        lines.append(f"  R-cubed (RAR/DD) : {baseline['r_cubed']:.4f}")
        lines.append(f"  R-squared (Fit)  : {baseline['r_squared']:.4f}")
        lines.append(f"  Profit Factor    : {baseline['profit_factor']:.2f}")
        lines.append(f"  Win Rate         : {baseline['win_rate']:.2f}%")
        lines.append(f"  Total Trades     : {baseline['n_trades']}")
        lines.append(f"  Expectancy       : ${baseline['expectancy']:.2f}")
        lines.append("")

    if stats_summary:
        lines.append("-" * 75)
        lines.append(f"{'2. MONTE CARLO HYPOTHESIS TESTING (PATH DEPENDENCY VERIFICATION)':^75}")
        lines.append("-" * 75)
        lines.append(f"  H0: The strategy's edge is purely due to historical sequence luck.")
        lines.append(f"  H1: The strategy possesses a genuine, invariant trend-following alpha.")
        lines.append("")
        p_rar = stats_summary.get('p_value_rar', 1.0)
        p_sh = stats_summary.get('p_value_sharpe', 1.0)
        p_pf = stats_summary.get('p_value_profit_factor', 1.0)
        
        lines.append(f"  RAR% Permutation p-value    : {p_rar:.4f} " + ("(Statistically Significant Edge: p < 0.05)" if p_rar < 0.05 else "(Marginal / High Path Dependency)"))
        lines.append(f"  Sharpe Permutation p-value  : {p_sh:.4f}")
        lines.append(f"  Profit Factor p-value       : {p_pf:.4f}")
        lines.append("")
        lines.append(f"  Negative RAR% Scenarios     : {stats_summary.get('negative_rar_count', 0)} / {stats_summary.get('N', 0)} ({stats_summary.get('negative_rar_pct', 0.0):.1f}%)")
        lines.append(f"  Wipeout / Ruin Scenarios    : {stats_summary.get('wipeout_count', 0)} / {stats_summary.get('N', 0)} ({stats_summary.get('wipeout_pct', 0.0):.1f}%)")
        lines.append(f"  Median Robustness Ratio     : {stats_summary.get('robustness_ratio', 0.0):.2f}x (Median Synthetic RAR / Baseline RAR)")
        lines.append("")

    if stats_summary and 'metrics' in stats_summary:
        lines.append("-" * 75)
        lines.append(f"{'3. SYNTHETIC SCENARIO METRIC DISTRIBUTIONS':^75}")
        lines.append("-" * 75)
        lines.append(f"  {'Metric':<18} {'Baseline':>10} {'5th % (Worst)':>15} {'Median':>10} {'95th % (Best)':>15}")
        lines.append("-" * 75)
        
        for name, data in stats_summary['metrics'].items():
            base_v = data['base']
            arr = data['arr']
            p5 = np.percentile(arr, 5)
            p50 = np.percentile(arr, 50)
            p95 = np.percentile(arr, 95)
            lines.append(f"  {name:<18} {base_v:>10.2f} {p5:>15.2f} {p50:>10.2f} {p95:>15.2f}")
        lines.append("")

    lines.append("-" * 75)
    lines.append(f"{'4. QUANT CONCLUSION & RISK ASSESSMENT':^75}")
    lines.append("-" * 75)
    p_rar = stats_summary.get('p_value_rar', 1.0)
    neg_pct = stats_summary.get('negative_rar_pct', 0.0)
    
    if p_rar <= 0.10 and neg_pct <= 5.0:
        lines.append("  [EXCELLENT ROBUSTNESS]: The strategy demonstrates strong immunity to")
        lines.append("  path-dependency and historical sequence luck. The trend-following edge")
        lines.append("  persists robustly across randomly scrambled market regimes.")
    elif neg_pct <= 20.0:
        lines.append("  [MODERATE ROBUSTNESS]: The strategy performs well across most synthetic")
        lines.append("  scenarios, though a small percentage of scrambled regimes show degradation.")
    else:
        lines.append("  [HIGH FRAGILITY WARNING]: The strategy shows significant degradation in")
        lines.append("  synthetic scenarios. It may be overfitted to the specific chronological")
        lines.append("  sequence of historical crypto bull/bear runs.")
    lines.append("=" * 75)

    report_text = "\n".join(lines)
    with codecs.open(filename, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"  [OK] Detailed report saved to: {filename}")
    return report_text


# =====================================================================
#  DASHBOARD VISUALIZATION
# =====================================================================

def generate_synthetic_dashboard_plot(baseline, synthetic_results, stats_summary, filename, block_size, method):
    """
    6-Panel Professional Quant Dashboard Plot:
    1. Synthetic Equity Fan Chart (All scenarios + P5-P95 band + red Baseline).
    2. RAR% Distribution Histogram.
    3. Sharpe Ratio Distribution Histogram.
    4. Max Drawdown% Distribution Histogram.
    5. Return vs Drawdown Risk-Reward Scatter Map.
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(16, 18))
    gs = gridspec.GridSpec(3, 2, hspace=0.35, wspace=0.25)

    # 1. Synthetic Equity Fan Chart
    ax1 = fig.add_subplot(gs[0, :])
    all_curves = []
    
    for r in synthetic_results:
        ec = r.get('equity_curve')
        if ec is not None and not ec.empty:
            ax1.plot(ec.index, ec.values, color='#3498db', alpha=0.12, linewidth=0.6)
            all_curves.append(ec.values)
            
    if all_curves and baseline and baseline.get('equity_curve') is not None:
        min_len = min(len(c) for c in all_curves)
        arr_curves = np.array([c[:min_len] for c in all_curves])
        time_idx = baseline['equity_curve'].index[:min_len]
        p5 = np.percentile(arr_curves, 5, axis=0)
        p95 = np.percentile(arr_curves, 95, axis=0)
        p50 = np.percentile(arr_curves, 50, axis=0)
        
        ax1.fill_between(time_idx, p5, p95, color='#2980b9', alpha=0.15, label='90% Confidence Interval (P5 - P95)')
        ax1.plot(time_idx, p50, color='#2980b9', linestyle='--', linewidth=1.5, label='Synthetic Median (P50)')
        
    if baseline and baseline.get('equity_curve') is not None:
        bec = baseline['equity_curve']
        ax1.plot(bec.index, bec.values, color='#e74c3c', linewidth=2.5, label='Baseline (Actual History)', zorder=10)

    ax1.set_yscale('log')
    ax1.set_title(f'Synthetic Equity Fan Chart ({len(synthetic_results)} Scenarios - Block Size: {block_size} bars)', fontsize=13, weight='bold')
    ax1.set_ylabel('Portfolio Equity ($ - Log Scale)')
    ax1.legend(loc='upper left')

    # 2. RAR% Distribution
    ax2 = fig.add_subplot(gs[1, 0])
    rars = [r['rar_pct'] for r in synthetic_results]
    ax2.hist(rars, bins=25, color='#3498db', edgecolor='black', alpha=0.75)
    if baseline:
        ax2.axvline(baseline['rar_pct'], color='#e74c3c', linewidth=2.5, linestyle='--', label=f"Baseline: {baseline['rar_pct']:.1f}%")
    ax2.axvline(0, color='black', linewidth=1, linestyle=':')
    med_rar = np.median(rars)
    ax2.axvline(med_rar, color='#2ecc71', linewidth=2, linestyle=':', label=f"Median: {med_rar:.1f}%")
    p_rar = stats_summary.get('p_value_rar', 1.0)
    ax2.set_title(f'Annualized Return (RAR%) Distribution (p-val: {p_rar:.4f})', fontsize=12, weight='bold')
    ax2.set_xlabel('RAR%')
    ax2.set_ylabel('Frequency')
    ax2.legend()

    # 3. Sharpe Ratio Distribution
    ax3 = fig.add_subplot(gs[1, 1])
    sharpes = [r['sharpe'] for r in synthetic_results]
    ax3.hist(sharpes, bins=25, color='#2ecc71', edgecolor='black', alpha=0.75)
    if baseline:
        ax3.axvline(baseline['sharpe'], color='#e74c3c', linewidth=2.5, linestyle='--', label=f"Baseline: {baseline['sharpe']:.2f}")
    med_sh = np.median(sharpes)
    ax3.axvline(med_sh, color='#34495e', linewidth=2, linestyle=':', label=f"Median: {med_sh:.2f}")
    p_sh = stats_summary.get('p_value_sharpe', 1.0)
    ax3.set_title(f'Sharpe Ratio Distribution (p-val: {p_sh:.4f})', fontsize=12, weight='bold')
    ax3.set_xlabel('Sharpe Ratio')
    ax3.legend()

    # 4. Max Drawdown Distribution
    ax4 = fig.add_subplot(gs[2, 0])
    dds = [r['max_dd_pct'] for r in synthetic_results]
    ax4.hist(dds, bins=25, color='#e67e22', edgecolor='black', alpha=0.75)
    if baseline:
        ax4.axvline(baseline['max_dd_pct'], color='#e74c3c', linewidth=2.5, linestyle='--', label=f"Baseline: {baseline['max_dd_pct']:.1f}%")
    med_dd = np.median(dds)
    ax4.axvline(med_dd, color='#34495e', linewidth=2, linestyle=':', label=f"Median: {med_dd:.1f}%")
    ax4.set_title('Max Drawdown% Distribution', fontsize=12, weight='bold')
    ax4.set_xlabel('Max Drawdown%')
    ax4.set_ylabel('Frequency')
    ax4.legend()

    # 5. Return vs Drawdown Scatter
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.scatter(dds, rars, color='#9b59b6', alpha=0.65, edgecolors='black', s=45, label='Synthetic Scenarios')
    if baseline:
        ax5.scatter([baseline['max_dd_pct']], [baseline['rar_pct']], color='#e74c3c', s=180, marker='*', edgecolors='black', label='Baseline (Actual)', zorder=10)
    ax5.axhline(0, color='black', linewidth=1, linestyle=':')
    ax5.set_title('RAR% vs Max Drawdown% (Risk-Reward Map)', fontsize=12, weight='bold')
    ax5.set_xlabel('Max Drawdown%')
    ax5.set_ylabel('RAR%')
    ax5.legend()

    plt.suptitle(f'SYNTHETIC SCENARIO ROBUSTNESS DASHBOARD ({method.upper()} - {len(synthetic_results)} Runs)', fontsize=15, weight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Dashboard chart saved to: {filename}")


# =====================================================================
#  CLI EXECUTION
# =====================================================================

if __name__ == "__main__":
    mp.freeze_support()
    print("=" * 75)
    print(f"{'SYNTHETIC BLOCK BOOTSTRAP ROBUSTNESS BOT':^75}")
    print("=" * 75)

    N_SCENARIOS = 100
    BLOCK_SIZE = 540
    METHOD = 'shuffle'

    config = BacktestConfig()
    config.system.enable_is_oos_split = False
    config.system.generate_report_file = False
    config.system.generate_plot_file = False
    config.system.generate_trade_log = False

    dm = DataManager(config)

    baseline, synthetic_results = run_synthetic_block_test(
        config, dm, n_scenarios=N_SCENARIOS, block_size=BLOCK_SIZE, method=METHOD
    )

    print(f"\n{'='*75}")
    print(f"{'SYNTHETIC SCENARIO TEST COMPLETED SUCCESSFULLY':^75}")
    print(f"{'='*75}")
    try:
        import winsound
        winsound.Beep(1000, 300)
        winsound.Beep(1200, 300)
        winsound.Beep(1000, 300)
    except Exception:
        pass
