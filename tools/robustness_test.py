# -*- coding: utf-8 -*-

import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

"""
Robustness Testing Bot
- RAR% (Regressed Annual Return)
- R-cubed (Robust Risk/Reward Ratio)
- Parameter Scrambling
- Rolling Optimization Windows (Walk-Forward)
"""
import copy
import random
import codecs
import json
import io
import multiprocessing as mp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timezone
from scipy import stats as scipy_stats
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config.config import BacktestConfig
from core.data import DataManager
from core.engine import BacktestEngine
from analysis.stats import calculate_drawdowns, get_annualization_factor


# =====================================================================
#  INDICATOR RECALCULATION FOR SCRAMBLED CONFIGS
# =====================================================================

def recalculate_indicators(all_indicator_data, config, valid_symbols):
    """Recalculates indicators using the provided config.
    Used to update pre-calculated indicators when config parameters are scrambled.
    """
    from core.strategy import Strategy
    strategy = Strategy(config)
    recalculated = {}
    for symbol in valid_symbols:
        df_orig = all_indicator_data[symbol]
        ohlcv_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        extra_cols = [c for c in df_orig.columns if c in ['Quote_asset_volume']]
        df_raw = df_orig[ohlcv_cols + extra_cols].copy()
        df_recalc = strategy.calculate_indicators(df_raw, symbol=symbol)
        if df_recalc is not None:
            recalculated[symbol] = df_recalc
        else:
            recalculated[symbol] = df_orig
    return recalculated

# =====================================================================
#  MULTIPROCESSING WORKER FUNCTIONS
# =====================================================================
_worker_data = {}
_worker_dm = None

def _init_worker(shared):
    """Initializes worker process with global shared memory payload."""
    global _worker_data, _worker_dm
    _worker_data = shared
    if 'base_config' in shared:
        _worker_dm = DataManager(shared['base_config'], offline_mode=True)

def _worker_scramble(config):
    """Worker: executes single scrambled backtest run."""
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        d = _worker_data
        recalc_ind = recalculate_indicators(d['all_ind'], config, d['valid'])
        dm_data = (recalc_ind, d['all_fund'], d['m_times'], d['valid'])
        return run_single_backtest(config, dm_data, d['precalc_mask'], d['precalc_fund'], dm_offline=_worker_dm)
    except Exception:
        return None
    finally:
        sys.stdout = old_stdout

def _worker_wfc(args):
    """Worker: executes paired IS/OOS backtests for Walk-Forward Correlation."""
    config, min_trades_is = args
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        d = _worker_data
        recalc_ind = recalculate_indicators(d['all_ind'], config, d['valid'])
        is_data = (recalc_ind, d['all_fund'], d['is_times'], d['valid'])
        is_res = run_single_backtest(config, is_data, d['is_mask'], d['is_fund'], dm_offline=_worker_dm)
        if not is_res or is_res['n_trades'] < min_trades_is:
            return None
        oos_data = (recalc_ind, d['all_fund'], d['oos_times'], d['valid'])
        oos_res = run_single_backtest(config, oos_data, d['oos_mask'], d['oos_fund'], dm_offline=_worker_dm, historical_equity=is_res['equity_curve'])
        if not oos_res:
            return None
        return {
            'is_sharpe': is_res['sharpe'],
            'is_pf': is_res['profit_factor'] if is_res['profit_factor'] != float('inf') else 10.0,
            'is_exp': is_res['expectancy'],
            'oos_sharpe': oos_res['sharpe'],
            'oos_pf': oos_res['profit_factor'] if oos_res['profit_factor'] != float('inf') else 10.0,
            'oos_exp': oos_res['expectancy']
        }
    except Exception:
        return None
    finally:
        sys.stdout = old_stdout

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

def calculate_composite_fitness(res):
    """Composite fitness score (Sharpe + R3 + PF) for Walk-Forward optimization."""
    if not res or res['max_dd_pct'] >= 55.0 or res['n_trades'] < 10:
        return -np.inf 
    
    r3 = min(res['r_cubed'], 3.0)
    pf = res['profit_factor'] if res['profit_factor'] != float('inf') else 3.0
    pf = min(pf, 2.5)
    
    score = (res['sharpe'] * 5.0) + (r3 * 2.0) + (pf * 2.0)
    
    if res['n_trades'] < 60:
        score = score * np.sqrt(res['n_trades'] / 60.0)
        
    return score

def run_single_backtest(config, dm_data, precalc_dynamic_mask=None, precalc_funding_map=None, dm_offline=None, historical_equity=None):
    """Executes a single backtest run with provided configuration."""
    all_ind, all_fund, m_times, valid = dm_data
    if dm_offline is None:
        dm_offline = DataManager(config, offline_mode=True)
    engine = BacktestEngine(config, dm_offline)
    try:
        eq_curve, tdf, final_eq, tot_fund, wipe_reason, _corr_log = engine.run(
            all_ind, all_fund, m_times, valid,
            precalc_dynamic_mask=precalc_dynamic_mask,
            precalc_funding_map=precalc_funding_map,
            historical_equity=historical_equity
        )
    except Exception as e:
        print(f"  [ERROR] Backtest failed: {e}")
        return None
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
    sharpe = (returns.mean() / returns.std()) * np.sqrt(ann_f) if returns.std() > 0 else 0
    total_ret = ((eq_curve.iloc[-1] / config.risk.initial_capital) - 1) * 100
    n_trades = len(tdf) if tdf is not None and not tdf.empty else 0
    win_rate = 0
    profit_factor = 0.0
    expectancy = 0.0
    if tdf is not None and not tdf.empty:
        win_rate = (len(tdf[tdf['pnl'] > 0]) / len(tdf)) * 100
        gross_profit = tdf[tdf['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(tdf[tdf['pnl'] < 0]['pnl'].sum())
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_loss == 0 and gross_profit > 0:
            profit_factor = 5.0
        else:
            profit_factor = 0.0        
            
        avg_win = tdf[tdf['pnl'] > 0]['pnl'].mean() if len(tdf[tdf['pnl'] > 0]) > 0 else 0
        avg_loss = abs(tdf[tdf['pnl'] < 0]['pnl'].mean()) if len(tdf[tdf['pnl'] < 0]) > 0 else 0
        win_rate_dec = win_rate / 100.0
        expectancy = (win_rate_dec * avg_win) - ((1 - win_rate_dec) * avg_loss)

    return {
        'equity_curve': eq_curve,
        'trades_df': tdf,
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
#  PARAMETER SCRAMBLING
# =====================================================================

_FILTER_FLAG_TO_PARAMS = {
    'enable_dynamic_sharpe_scaling': ['dynamic_sharpe_scaling_period', 'dynamic_sharpe_lookback_period', 'dynamic_sharpe_zscore_target',
                                      'dynamic_sharpe_zscore_extreme_low', 'dynamic_sharpe_zscore_extreme_high',
                                      'dynamic_sharpe_max_multiplier', 'dynamic_sharpe_min_multiplier'],
    'enable_prop_drawdown_gate': ['prop_drawdown_hard_stop', 'prop_drawdown_min_multiplier'],
    'enable_linear_drawdown_filter': ['linear_drawdown_multiplier'],
    'enable_net_risk_exposure_filter': ['net_risk_exposure_increase_pct'],
    'enable_take_profit': ['take_profit_pct'],
}

def _get_disabled_params(config):
    """Returns parameters tied to disabled (False) feature flags in config."""
    disabled = []
    for flag, params in _FILTER_FLAG_TO_PARAMS.items():
        val = None
        for sub_name in ('filters', 'exit', 'strategy'):
            sub = getattr(config, sub_name, None)
            if sub and hasattr(sub, flag):
                val = getattr(sub, flag)
                break
        if val is False:
            disabled.extend(params)
    return disabled

DEFAULT_SCRAMBLE_RANGE_PCT = 0.25

SCRAMBLE_PARAMS = {
    'fast_period':                        {'type': 'int',   'min': 5,    'max': 50},
    'slow_period':                        {'type': 'int',   'min': 20,   'max': 200},
    'take_profit_pct':                    {'type': 'float', 'min': 1.0,  'max': 20.0},
    'atr_period':                         {'type': 'int',   'min': 5,    'max': 50},
    'atr_sl_multiplier':                  {'type': 'float', 'min': 0.5,  'max': 5.0},
    'dynamic_sharpe_scaling_period':      {'type': 'int',   'min': 30,   'max': 180},
    'dynamic_sharpe_lookback_period':     {'type': 'int',   'min': 90,   'max': 500},
    'dynamic_sharpe_zscore_target':       {'type': 'float', 'min': -1.0, 'max': 1.0},
    'dynamic_sharpe_zscore_extreme_low':  {'type': 'float', 'min': -10.0,'max': -1.0},
    'dynamic_sharpe_zscore_extreme_high': {'type': 'float', 'min': 1.0,  'max': 10.0},
    'dynamic_sharpe_max_multiplier':      {'type': 'float', 'min': 1.0,  'max': 5.0},
    'dynamic_sharpe_min_multiplier':      {'type': 'float', 'min': 0.1,  'max': 1.0},
    'prop_drawdown_hard_stop':            {'type': 'float', 'min': 0.05, 'max': 0.5},
    'prop_drawdown_min_multiplier':       {'type': 'float', 'min': 0.1,  'max': 0.9},
    'linear_drawdown_multiplier':         {'type': 'float', 'min': 0.1,  'max': 5.0},
    'net_risk_exposure_increase_pct':     {'type': 'float', 'min': 10.0, 'max': 200.0},
}

SCRAMBLE_DEFAULT_PARAMS = {
    'risk_per_trade_pct':    {'type': 'float', 'min': 0.2, 'max': 5.0},
    'max_position_risk_pct': {'type': 'float', 'min': 1.0, 'max': 10.0},
}

_PARAM_GROUP = {
    'fast_period': 'strategy',
    'slow_period': 'strategy',
    'take_profit_pct': 'exit',
    'atr_period': 'exit',
    'atr_sl_multiplier': 'exit',
    'dynamic_sharpe_scaling_period': 'filters',
    'dynamic_sharpe_lookback_period': 'filters',
    'dynamic_sharpe_zscore_target': 'filters',
    'dynamic_sharpe_zscore_extreme_low': 'filters',
    'dynamic_sharpe_zscore_extreme_high': 'filters',
    'dynamic_sharpe_max_multiplier': 'filters',
    'dynamic_sharpe_min_multiplier': 'filters',
    'prop_drawdown_hard_stop': 'filters',
    'prop_drawdown_min_multiplier': 'filters',
    'linear_drawdown_multiplier': 'filters',
    'net_risk_exposure_increase_pct': 'filters',
}

def _get_subconfig(cfg, param):
    """Resolve a flat parameter name to its nested sub-config object."""
    group = _PARAM_GROUP.get(param)
    if group:
        return getattr(cfg, group)
    return cfg

def scramble_config(base_config, intensity=1.0, locked_params=None):
    """Perturbs parameters randomly within defined ranges."""
    cfg = copy.deepcopy(base_config)
    if locked_params is None:
        locked_params = []
    
    auto_disabled = _get_disabled_params(base_config)
    locked_params = list(set(locked_params + auto_disabled))
    
    for param, meta in SCRAMBLE_PARAMS.items():
        if param in locked_params:
            continue
        sub = _get_subconfig(cfg, param)
        orig = getattr(sub, param, None)
        if orig is None:
            continue
        delta = orig * meta.get('range_pct', DEFAULT_SCRAMBLE_RANGE_PCT) * intensity
        
        if meta['type'] == 'int':
            new_val = min(meta['max'], max(meta['min'], int(orig + random.uniform(-delta, delta))))
        else:
            new_val = round(min(meta['max'], max(meta['min'], orig + random.uniform(-delta, delta))), 4)
        setattr(sub, param, new_val)
        
    for param, meta in SCRAMBLE_DEFAULT_PARAMS.items():
        if param in locked_params:
            continue
        orig = cfg.risk.default_settings.get(param)
        if orig is None:
            continue
        delta = orig * meta.get('range_pct', DEFAULT_SCRAMBLE_RANGE_PCT) * intensity
        new_val = round(min(meta['max'], max(meta['min'], orig + random.uniform(-delta, delta))), 4)
        cfg.risk.default_settings[param] = new_val
        
    if cfg.filters.dynamic_sharpe_min_multiplier > cfg.filters.dynamic_sharpe_max_multiplier:
        cfg.filters.dynamic_sharpe_min_multiplier, cfg.filters.dynamic_sharpe_max_multiplier = cfg.filters.dynamic_sharpe_max_multiplier, cfg.filters.dynamic_sharpe_min_multiplier
        
    return cfg

def run_parameter_scrambling(base_config, dm_data, n_iterations=50, locked_params=None):
    """Executes parallel backtests across n_iterations of randomized parameter sets."""
    print(f"\n{'='*70}")
    print(f"  PARAMETER SCRAMBLING ({n_iterations} iterations)")
    print(f"{'='*70}")
    
    all_ind, all_fund, m_times, valid = dm_data
    temp_engine = BacktestEngine(base_config, None)
    precalc_mask, precalc_fund = temp_engine.precalculate_masks(all_ind, all_fund, m_times, valid)
    
    results = []
    print("  Running Baseline...")
    base_res = run_single_backtest(base_config, dm_data, precalc_dynamic_mask=precalc_mask, precalc_funding_map=precalc_fund)
    if base_res:
        base_res['label'] = 'BASELINE'
        base_res['params'] = _extract_params(base_config)
        results.append(base_res)
    
    configs = []
    for i in range(n_iterations):
        cfg = scramble_config(base_config, locked_params=locked_params)
        cfg.system.generate_report_file = False
        cfg.system.generate_plot_file = False
        cfg.system.generate_trade_log = False
        configs.append(cfg)
    
    n_workers = mp.cpu_count()
    print(f"  Executing in parallel across {n_workers} CPU cores...")
    shared = {
        'base_config': base_config,
        'all_ind': all_ind, 'all_fund': all_fund,
        'm_times': m_times, 'valid': valid,
        'precalc_mask': precalc_mask, 'precalc_fund': precalc_fund
    }
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(shared,)) as pool:
        for i, res in enumerate(tqdm(
            pool.imap(_worker_scramble, configs),
            total=n_iterations, desc="  Scrambling", unit="iter", ncols=80
        )):
            if res:
                res['label'] = f'Scramble_{i+1}'
                res['params'] = _extract_params(configs[i])
                results.append(res)
    
    print(f"  Completed iterations: {len(results)-1}/{n_iterations}")
    return results

def _extract_params(cfg):
    p = {}
    for k in SCRAMBLE_PARAMS:
        sub = _get_subconfig(cfg, k)
        p[k] = getattr(sub, k, None)
    for k in SCRAMBLE_DEFAULT_PARAMS:
        p[k] = cfg.risk.default_settings.get(k)
    return p

# =====================================================================
#  ROLLING OPTIMIZATION WINDOWS (Walk-Forward)
# =====================================================================

def run_rolling_optimization(base_config, dm, n_windows=5, in_sample_ratio=0.7, scramble_per_window=20):
    """Walk-Forward Analysis: partitions timeline into rolling windows, optimizes in-sample, tests out-of-sample."""
    print(f"\n{'='*70}")
    print(f"  ROLLING OPTIMIZATION WINDOWS (Walk-Forward)")
    print(f"  Windows: {n_windows}, IS Ratio: {in_sample_ratio}, Scrambles/Window: {scramble_per_window}")
    print(f"{'='*70}")

    all_ind, all_fund, m_times, valid = dm.prepare_data()
    total_bars = len(m_times)
    
    is_size = int(total_bars * in_sample_ratio)
    oos_total_size = total_bars - is_size
    
    if n_windows <= 0 or oos_total_size <= 0:
        print("  [WARNING] Invalid window count or insufficient OOS bars.")
        return []
        
    step_size = oos_total_size // n_windows
    
    if is_size < 100 or step_size < 20:
        print("  [WARNING] Insufficient data, window size too small.")
        return []

    oos_results = []

    for w in range(n_windows):
        is_start = w * step_size
        is_end = is_start + is_size
        oos_start = is_end
        oos_end = oos_start + step_size
        
        if w == n_windows - 1:
            oos_end = total_bars

        is_times = m_times[is_start:is_end]
        oos_times = m_times[oos_start:oos_end]

        if len(is_times) < 50 or len(oos_times) < 20:
            continue

        print(f"\n  --- Window {w+1}/{n_windows} ---")
        print(f"  IS: {is_times[0]} -> {is_times[-1]} ({len(is_times)} bars)")
        print(f"  OOS: {oos_times[0]} -> {oos_times[-1]} ({len(oos_times)} bars)")

        best_score = -np.inf
        best_cfg = None
        best_is_res = None
        is_data = (all_ind, all_fund, is_times, valid)
        
        temp_engine_is = BacktestEngine(base_config, None)
        precalc_mask_is, precalc_fund_is = temp_engine_is.precalculate_masks(all_ind, all_fund, is_times, valid)
        
        configs_is = []
        for s in range(scramble_per_window):
            cfg = scramble_config(base_config) if s > 0 else copy.deepcopy(base_config)
            cfg.system.generate_report_file = False
            cfg.system.generate_plot_file = False
            cfg.system.generate_trade_log = False
            configs_is.append(cfg)
        
        shared_is = {
            'base_config': base_config,
            'all_ind': all_ind, 'all_fund': all_fund,
            'm_times': is_times, 'valid': valid,
            'precalc_mask': precalc_mask_is, 'precalc_fund': precalc_fund_is
        }
        n_workers = mp.cpu_count()

        with mp.Pool(n_workers, initializer=_init_worker, initargs=(shared_is,)) as pool:
            for s, res in enumerate(tqdm(
                pool.imap(_worker_scramble, configs_is),
                total=scramble_per_window, desc=f"    W{w+1} IS", unit="iter", ncols=80, leave=False
            )):
                if res:
                    score = calculate_composite_fitness(res)
                    if score > best_score:
                        best_score = score
                        best_cfg = configs_is[s]
                        best_is_res = res

        if best_cfg is None:
            print(f"  Window {w+1}: No valid IS result found, skipping.")
            continue

        print(f"\n    IS Best Composite Score: {best_score:.6f}")

        oos_data = (all_ind, all_fund, oos_times, valid)
        temp_engine_oos = BacktestEngine(best_cfg, None)
        precalc_mask_oos, precalc_fund_oos = temp_engine_oos.precalculate_masks(all_ind, all_fund, oos_times, valid)
        
        oos_res = run_single_backtest(best_cfg, oos_data, precalc_dynamic_mask=precalc_mask_oos, precalc_funding_map=precalc_fund_oos, historical_equity=best_is_res['equity_curve'] if best_is_res else None)
        if oos_res:
            oos_res['window'] = w + 1
            oos_res['is_score'] = best_score
            oos_res['params'] = _extract_params(best_cfg)
            
            oos_res['is_start'] = str(is_times[0])
            oos_res['is_end'] = str(is_times[-1])
            oos_res['is_sharpe'] = best_is_res['sharpe'] if best_is_res else 0.0
            oos_res['is_return_pct'] = best_is_res['total_return_pct'] if best_is_res else 0.0
            oos_res['is_rar_pct'] = best_is_res['rar_pct'] if best_is_res else 0.0
            oos_res['is_max_dd_pct'] = best_is_res['max_dd_pct'] if best_is_res else 0.0
            oos_res['is_trades'] = best_is_res['n_trades'] if best_is_res else 0
            oos_res['is_win_rate'] = best_is_res['win_rate'] if best_is_res else 0.0
            oos_res['is_pf'] = best_is_res['profit_factor'] if best_is_res else 0.0
            
            oos_res['oos_start'] = str(oos_times[0])
            oos_res['oos_end'] = str(oos_times[-1])
            oos_res['oos_sharpe'] = oos_res['sharpe']
            oos_res['oos_return_pct'] = oos_res['total_return_pct']
            oos_res['oos_rar_pct'] = oos_res['rar_pct']
            oos_res['oos_max_dd_pct'] = oos_res['max_dd_pct']
            oos_res['oos_trades'] = oos_res['n_trades']
            oos_res['oos_win_rate'] = oos_res['win_rate']
            oos_res['oos_pf'] = oos_res['profit_factor']
            
            is_sh = oos_res['is_sharpe']
            oos_sh = oos_res['oos_sharpe']
            eff_sharpe = (oos_sh / is_sh) if is_sh > 0 else (1.0 if oos_sh > 0 else 0.0)
            
            is_rar = oos_res['is_rar_pct']
            oos_rar = oos_res['oos_rar_pct']
            eff_return = (oos_rar / is_rar) if is_rar > 0 else (1.0 if oos_rar > 0 else 0.0)
            
            oos_res['eff_ratio_sharpe'] = round(eff_sharpe, 4)
            oos_res['eff_ratio_return'] = round(eff_return, 4)
            oos_res['efficiency_ratio'] = round(eff_sharpe, 4)
            
            oos_results.append(oos_res)
            print(f"    OOS -> RAR: {oos_res['rar_pct']:.2f}%, R3: {oos_res['r_cubed']:.6f}, DD: {oos_res['max_dd_pct']:.2f}%, WFE (Sharpe): {eff_sharpe:.2f}")
        else:
            print(f"  Window {w+1}: OOS run failed.")

    if getattr(base_config.system, 'export_wfo_windows', True):
        export_wfo_windows(oos_results, base_config)

    return oos_results

def export_wfo_windows(wf_results, config):
    """Exports Walk-Forward optimization window results to CSV and JSON."""
    if not wf_results:
        return None
        
    import pandas as pd
    rows = []
    for r in wf_results:
        row = {
            'Window_ID': r.get('window', 1),
            'IS_Start_Date': r.get('is_start', ''),
            'IS_End_Date': r.get('is_end', ''),
            'OOS_Start_Date': r.get('oos_start', ''),
            'OOS_End_Date': r.get('oos_end', ''),
            'In_Sample_Sharpe': round(r.get('is_sharpe', 0.0), 4),
            'Out_Of_Sample_Sharpe': round(r.get('oos_sharpe', 0.0), 4),
            'In_Sample_Return_Pct': round(r.get('is_return_pct', 0.0), 2),
            'Out_Of_Sample_Return_Pct': round(r.get('oos_return_pct', 0.0), 2),
            'In_Sample_Annualized_Return_Pct': round(r.get('is_rar_pct', 0.0), 2),
            'Out_Of_Sample_Annualized_Return_Pct': round(r.get('oos_rar_pct', 0.0), 2),
            'In_Sample_Max_DD_Pct': round(r.get('is_max_dd_pct', 0.0), 2),
            'Out_Of_Sample_Max_DD_Pct': round(r.get('oos_max_dd_pct', 0.0), 2),
            'In_Sample_Trades': r.get('is_trades', 0),
            'Out_Of_Sample_Trades': r.get('oos_trades', 0),
            'In_Sample_Win_Rate_Pct': round(r.get('is_win_rate', 0.0), 2),
            'Out_Of_Sample_Win_Rate_Pct': round(r.get('oos_win_rate', 0.0), 2),
            'In_Sample_Profit_Factor': round(r.get('is_pf', 0.0), 2),
            'Out_Of_Sample_Profit_Factor': round(r.get('oos_pf', 0.0), 2),
            'Efficiency_Ratio_Sharpe': round(r.get('eff_ratio_sharpe', 0.0), 4),
            'Efficiency_Ratio_Return': round(r.get('eff_ratio_return', 0.0), 4),
            'Efficiency_Ratio': round(r.get('efficiency_ratio', 0.0), 4),
        }
        rows.append(row)
        
    df_wfo = pd.DataFrame(rows)
    csv_path = getattr(config.system, 'wfo_windows_csv_filename', 'results/wfo_windows.csv') if config else 'results/wfo_windows.csv'
    json_path = getattr(config.system, 'wfo_windows_json_filename', 'results/wfo_windows.json') if config else 'results/wfo_windows.json'
    
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    
    df_wfo.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    with codecs.open(json_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        
    print(f"\nWalk-Forward windows saved to '{csv_path}' and '{json_path}'.")
    return df_wfo

# =====================================================================
#  WALK-FORWARD CORRELATION (WFC)
# =====================================================================

def run_walk_forward_correlation(base_config, dm, in_sample_ratio=0.75, n_iterations=100, min_trades_is=30):
    """Walk Forward Correlation: measures rank and linear correlation between IS and OOS performance."""
    print(f"\n{'='*70}")
    print(f"  WALK-FORWARD CORRELATION (WFC)")
    print(f"  IS Ratio: {in_sample_ratio}, Iterations: {n_iterations}, Min Trades (IS): {min_trades_is}")
    print(f"{'='*70}")
    
    all_ind, all_fund, m_times, valid = dm.prepare_data()
    total_bars = len(m_times)
    split_idx = int(total_bars * in_sample_ratio)
    
    if split_idx < 100 or total_bars - split_idx < 50:
        print("  [WARNING] Insufficient data, skipping WFC.")
        return None
        
    is_times = m_times[:split_idx]
    oos_times = m_times[split_idx:]
    
    print(f"  IS Period : {is_times[0]} -> {is_times[-1]} ({len(is_times)} bars)")
    print(f"  OOS Period: {oos_times[0]} -> {oos_times[-1]} ({len(oos_times)} bars)")
    
    is_data = (all_ind, all_fund, is_times, valid)
    oos_data = (all_ind, all_fund, oos_times, valid)
    
    temp_engine_is = BacktestEngine(base_config, None)
    precalc_mask_is, precalc_fund_is = temp_engine_is.precalculate_masks(all_ind, all_fund, is_times, valid)
    
    temp_engine_oos = BacktestEngine(base_config, None)
    precalc_mask_oos, precalc_fund_oos = temp_engine_oos.precalculate_masks(all_ind, all_fund, oos_times, valid)
    
    results = []
    
    configs_wfc = []
    for i in range(n_iterations):
        cfg = scramble_config(base_config)
        cfg.system.generate_report_file = False
        cfg.system.generate_plot_file = False
        cfg.system.generate_trade_log = False
        configs_wfc.append((cfg, min_trades_is))
    
    n_workers = mp.cpu_count()
    print(f"  Executing in parallel across {n_workers} CPU cores...")
    shared_wfc = {
        'base_config': base_config,
        'all_ind': all_ind, 'all_fund': all_fund, 'valid': valid,
        'is_times': is_times, 'is_mask': precalc_mask_is, 'is_fund': precalc_fund_is,
        'oos_times': oos_times, 'oos_mask': precalc_mask_oos, 'oos_fund': precalc_fund_oos,
    }
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(shared_wfc,)) as pool:
        for res in tqdm(
            pool.imap_unordered(_worker_wfc, configs_wfc),
            total=n_iterations, desc="  WFC", unit="iter", ncols=80
        ):
            if res:
                results.append(res)
        
    if len(results) < 10:
        print(f"\n  [WARNING] Insufficient valid iterations completed. Count: {len(results)}")
        return None
        
    print(f"\n  Valid iterations completed: {len(results)}")
    
    is_sharpes = np.array([r['is_sharpe'] for r in results])
    is_pfs = np.array([r['is_pf'] for r in results])
    is_exps = np.array([r['is_exp'] for r in results])
    
    oos_sharpes = np.array([r['oos_sharpe'] for r in results])
    oos_pfs = np.array([r['oos_pf'] for r in results])
    oos_exps = np.array([r['oos_exp'] for r in results])
    
    def safe_zscore(arr):
        if np.std(arr) == 0: return np.zeros_like(arr)
        return scipy_stats.zscore(arr)
        
    is_scores = safe_zscore(is_sharpes) + safe_zscore(is_pfs) + safe_zscore(is_exps)
    oos_scores = safe_zscore(oos_sharpes) + safe_zscore(oos_pfs) + safe_zscore(oos_exps)
    
    pearson_corr, p_val = scipy_stats.pearsonr(is_scores, oos_scores)
    spearman_corr, s_p_val = scipy_stats.spearmanr(is_scores, oos_scores)
    
    print(f"  Pearson Correlation : {pearson_corr:.6f} (p-value: {p_val:.6f})")
    print(f"  Spearman Correlation: {spearman_corr:.6f} (p-value: {s_p_val:.6f})")
    
    return {
        'n_valid': len(results),
        'is_scores': is_scores,
        'oos_scores': oos_scores,
        'pearson_corr': pearson_corr,
        'pearson_p': p_val,
        'spearman_corr': spearman_corr,
        'spearman_p': s_p_val
    }

# =====================================================================
#  REPORT GENERATION
# =====================================================================

def generate_robustness_report(baseline, scramble_results, wf_results, wfc_results, filename):
    """Generates robustness report text."""
    lines = []
    lines.append("=" * 70)
    lines.append(f"{'ROBUSTNESS TEST REPORT':^70}")
    lines.append("=" * 70)
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append("")

    if baseline:
        lines.append("-" * 70)
        lines.append(f"{'BASELINE METRICS':^70}")
        lines.append("-" * 70)
        lines.append(f"  Total Return     : {baseline['total_return_pct']:.2f}%")
        lines.append(f"  RAR% (Regressed) : {baseline['rar_pct']:.2f}%")
        lines.append(f"  Max Drawdown     : {baseline['max_dd_pct']:.2f}%")
        lines.append(f"  R-cubed          : {baseline['r_cubed']:.6f}")
        lines.append(f"  R-squared (fit)  : {baseline['r_squared']:.6f}")
        lines.append(f"  Sharpe Ratio     : {baseline['sharpe']:.2f}")
        lines.append(f"  Win Rate         : {baseline['win_rate']:.2f}%")
        lines.append(f"  Total Trades     : {baseline['n_trades']}")
        lines.append("")

    if scramble_results and len(scramble_results) > 1:
        sc = scramble_results[1:]
        rars = [r['rar_pct'] for r in sc]
        r3s = [r['r_cubed'] for r in sc]
        dds = [r['max_dd_pct'] for r in sc]
        sharpes = [r['sharpe'] for r in sc]

        lines.append("-" * 70)
        lines.append(f"{'PARAMETER SCRAMBLING RESULTS':^70}")
        lines.append(f"  Iterations: {len(sc)}")
        lines.append(f"  Param Change Range: +/- {int(DEFAULT_SCRAMBLE_RANGE_PCT * 100)}%")
        lines.append("-" * 70)
        lines.append(f"  {'Metric':<25} {'Median':>10} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        lines.append("-" * 70)
        for name, vals in [('RAR%', rars), ('R-cubed', r3s), ('Max DD%', dds), ('Sharpe', sharpes)]:
            arr = np.array(vals)
            p5 = np.percentile(arr, 5)
            p95 = np.percentile(arr, 95)
            lines.append(f"  {name:<25} {np.median(arr):>10.2f} (5th %: {p5:>7.2f} | 95th %: {p95:>7.2f}) | Worst: {np.min(arr) if name != 'Max DD%' else np.max(arr):>7.2f}")
        
        if baseline:
            base_rar = baseline['rar_pct']
            worse_count = sum(1 for r in rars if r < base_rar * 0.5)
            neg_count = sum(1 for r in rars if r < 0)
            lines.append("")
            lines.append(f"  >50% Worse than Baseline: {worse_count}/{len(sc)} ({worse_count/len(sc)*100:.1f}%)")
            lines.append(f"  Negative RAR%           : {neg_count}/{len(sc)} ({neg_count/len(sc)*100:.1f}%)")
            degradation = 1 - (np.median(rars) / base_rar) if base_rar != 0 else 0
            lines.append(f"  Median Degradation      : {degradation*100:.1f}%")
            if base_rar > 0:
                rob_score = (np.median(rars) / base_rar) * 100
                lines.append(f"  ROBUSTNESS SCORE        : {rob_score:.1f}/100")

        lines.append("")

    if wf_results:
        lines.append("-" * 75)
        lines.append(f"{'WALK-FORWARD (ROLLING OPTIMIZATION) RESULTS':^75}")
        lines.append("-" * 75)
        lines.append(f"  {'Window':<7} {'IS Sharpe':>10} {'OOS Sharpe':>11} {'IS Ret%':>9} {'OOS Ret%':>9} {'WFE':>7} {'OOS DD%':>9} {'Trades':>7}")
        lines.append("-" * 75)
        for wr in wf_results:
            wfe = wr.get('eff_ratio_sharpe', 0.0)
            lines.append(f"  W{wr['window']:<6} {wr.get('is_sharpe', 0):>10.2f} {wr.get('oos_sharpe', 0):>11.2f} {wr.get('is_return_pct', 0):>8.1f}% {wr.get('oos_return_pct', 0):>8.1f}% {wfe:>7.2f} {wr['max_dd_pct']:>8.1f}% {wr['n_trades']:>7}")
        
        is_sharpes = [r.get('is_sharpe', 0) for r in wf_results]
        oos_sharpes = [r.get('oos_sharpe', 0) for r in wf_results]
        is_rets = [r.get('is_return_pct', 0) for r in wf_results]
        oos_rets = [r.get('oos_return_pct', 0) for r in wf_results]
        wfes = [r.get('eff_ratio_sharpe', 0) for r in wf_results]
        lines.append("-" * 75)
        lines.append(f"  {'MEDIAN':<7} {np.median(is_sharpes):>10.2f} {np.median(oos_sharpes):>11.2f} {np.median(is_rets):>8.1f}% {np.median(oos_rets):>8.1f}% {np.median(wfes):>7.2f}")
        lines.append("")

    if wfc_results:
        lines.append("-" * 70)
        lines.append(f"{'WALK-FORWARD CORRELATION (WFC) RESULTS':^70}")
        lines.append("-" * 70)
        lines.append(f"  Valid Iterations    : {wfc_results['n_valid']}")
        lines.append(f"  Pearson Correlation : {wfc_results['pearson_corr']:.6f} (p-value: {wfc_results['pearson_p']:.6f})")
        lines.append(f"  Spearman Correlation: {wfc_results['spearman_corr']:.6f} (p-value: {wfc_results['spearman_p']:.6f})")
        lines.append("")

    report_text = "\n".join(lines)
    with codecs.open(filename, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"\nReport saved: {filename}")
    return report_text

def generate_robustness_plot(baseline, scramble_results, wf_results, wfc_results, filename):
    """Generates robustness plots."""
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(16, 18))
    gs = gridspec.GridSpec(4, 2, hspace=0.4, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, :])
    if scramble_results:
        for r in scramble_results[1:]:
            ec = r.get('equity_curve')
            if ec is not None and not ec.empty:
                ax1.plot(ec.index, ec, color='gray', alpha=0.15, linewidth=0.5)
        if baseline and baseline.get('equity_curve') is not None:
            ec = baseline['equity_curve']
            ax1.plot(ec.index, ec, color='#e74c3c', linewidth=2.5, label='Baseline', zorder=10)
        ax1.set_yscale('log')
        ax1.set_title('Parameter Scrambling - Equity Curves', fontsize=13, weight='bold')
        ax1.set_ylabel('Equity ($)')
        ax1.legend()

    ax2 = fig.add_subplot(gs[1, 0])
    if scramble_results and len(scramble_results) > 1:
        rars = [r['rar_pct'] for r in scramble_results[1:]]
        ax2.hist(rars, bins=20, color='#3498db', edgecolor='black', alpha=0.7)
        if baseline:
            ax2.axvline(baseline['rar_pct'], color='#e74c3c', linewidth=2, linestyle='--', label=f"Baseline: {baseline['rar_pct']:.1f}%")
        ax2.axvline(0, color='black', linewidth=1, linestyle=':')
        ax2.set_title('RAR% Distribution (Scrambled)', fontsize=12, weight='bold')
        ax2.set_xlabel('RAR%')
        ax2.legend()

    ax3 = fig.add_subplot(gs[1, 1])
    if scramble_results and len(scramble_results) > 1:
        r3s = [r['r_cubed'] for r in scramble_results[1:]]
        r3s_clean = [x for x in r3s if abs(x) < 100]
        ax3.hist(r3s_clean, bins=20, color='#2ecc71', edgecolor='black', alpha=0.7)
        if baseline:
            ax3.axvline(baseline['r_cubed'], color='#e74c3c', linewidth=2, linestyle='--', label=f"Baseline: {baseline['r_cubed']:.2f}")
        ax3.set_title('R-cubed Distribution (Scrambled)', fontsize=12, weight='bold')
        ax3.set_xlabel('R-cubed')
        ax3.legend()

    ax4 = fig.add_subplot(gs[2, 0])
    if wf_results:
        windows = [r['window'] for r in wf_results]
        is_vals = [r.get('is_score', 0) for r in wf_results]
        oos_vals = [r['r_cubed'] for r in wf_results]
        x = np.arange(len(windows))
        w = 0.35
        ax4.bar(x - w/2, is_vals, w, label='IS Composite Score', color='#3498db', alpha=0.8)
        ax4.bar(x + w/2, oos_vals, w, label='OOS R-cubed', color='#e74c3c', alpha=0.8)
        ax4.set_xticks(x)
        ax4.set_xticklabels([f'W{i}' for i in windows])
        ax4.set_title('Walk-Forward: IS Score vs OOS R-cubed', fontsize=12, weight='bold')
        ax4.legend()

    ax5 = fig.add_subplot(gs[2, 1])
    if wf_results:
        windows = [r['window'] for r in wf_results]
        oos_rars = [r['rar_pct'] for r in wf_results]
        colors = ['#2ecc71' if r > 0 else '#e74c3c' for r in oos_rars]
        ax5.bar(range(len(windows)), oos_rars, color=colors, edgecolor='black', alpha=0.8)
        ax5.set_xticks(range(len(windows)))
        ax5.set_xticklabels([f'W{i}' for i in windows])
        ax5.axhline(0, color='black', linewidth=1)
        ax5.set_title('Walk-Forward: OOS RAR%', fontsize=12, weight='bold')
        ax5.set_ylabel('RAR%')

    ax6 = fig.add_subplot(gs[3, :])
    if wfc_results:
        is_scores = wfc_results['is_scores']
        oos_scores = wfc_results['oos_scores']
        ax6.scatter(is_scores, oos_scores, alpha=0.6, color='#9b59b6')
        
        if len(is_scores) > 1:
            slope, intercept, r_value, _, _ = scipy_stats.linregress(is_scores, oos_scores)
            x_vals = np.array([min(is_scores), max(is_scores)])
            y_vals = intercept + slope * x_vals
            ax6.plot(x_vals, y_vals, 'r--', label=f"Trend (R^2: {r_value**2:.2f})")
            
        ax6.axhline(0, color='black', linewidth=1, linestyle=':')
        ax6.axvline(0, color='black', linewidth=1, linestyle=':')
        ax6.set_title(f"Walk-Forward Correlation Scatter (Spearman P-Value: {wfc_results['spearman_p']:.6f})", fontsize=12, weight='bold')
        ax6.set_xlabel('In-Sample Combined Z-Score (Sharpe, PF, Exp)')
        ax6.set_ylabel('Out-of-Sample Combined Z-Score')
        ax6.legend()

    plt.suptitle('ROBUSTNESS ANALYSIS DASHBOARD', fontsize=15, weight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Chart saved: {filename}")

# =====================================================================
#  MAIN
# =====================================================================

if __name__ == "__main__":
    mp.freeze_support()
    print("=" * 70)
    print(f"{'ROBUSTNESS TESTING BOT':^70}")
    print("=" * 70)

    N_SCRAMBLE = 100
    N_WFC_ITERATIONS = 100
    N_WF_WINDOWS = 5
    WF_IS_RATIO = 0.7
    WF_SCRAMBLES = 100

    config = BacktestConfig()
    config.system.enable_is_oos_split = False
    config.system.generate_report_file = False
    config.system.generate_plot_file = False
    config.system.generate_trade_log = False

    auto_disabled = _get_disabled_params(config)
    if auto_disabled:
        print(f"\n  [AUTO-SKIP] Disabled filter parameters excluded from scrambling:")
        for p in sorted(auto_disabled):
            print(f"    - {p}")
    else:
        print(f"\n  [INFO] All filters enabled, all parameters will be scrambled.")

    dm = DataManager(config)
    print("\nPreparing market data...")
    all_ind, all_fund, m_times, valid = dm.prepare_data()
    dm_data = (all_ind, all_fund, m_times, valid)

    print("\n--- BASELINE ---")
    baseline = run_single_backtest(config, dm_data)
    if baseline:
        print(f"  RAR%: {baseline['rar_pct']:.2f}%, R3: {baseline['r_cubed']:.6f}, DD: {baseline['max_dd_pct']:.2f}%")

    scramble_results = run_parameter_scrambling(config, dm_data, n_iterations=N_SCRAMBLE)

    wf_results = run_rolling_optimization(config, dm, n_windows=N_WF_WINDOWS,
                                          in_sample_ratio=WF_IS_RATIO,
                                          scramble_per_window=WF_SCRAMBLES)

    wfc_results = run_walk_forward_correlation(config, dm, in_sample_ratio=0.75, n_iterations=N_WFC_ITERATIONS, min_trades_is=30)

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    report_file = os.path.join(results_dir, "ROBUSTNESS_report.txt")
    plot_file = os.path.join(results_dir, "ROBUSTNESS_plot.png")

    report_text = generate_robustness_report(baseline, scramble_results, wf_results, wfc_results, report_file)
    print("\n" + report_text)

    generate_robustness_plot(baseline, scramble_results, wf_results, wfc_results, plot_file)

    print(f"\n{'='*70}")
    print(f"{'ROBUSTNESS TEST COMPLETED':^70}")
    print(f"{'='*70}")
    try:
        import winsound
        winsound.Beep(1000, 300)
        winsound.Beep(1200, 300)
        winsound.Beep(1000, 300)
    except Exception:
        pass
