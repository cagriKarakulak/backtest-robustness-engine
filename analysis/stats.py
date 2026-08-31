# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import time

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("Warning: numba not found. Monte Carlo simulations will run in pure Python mode (slower).")
    # Fallback decorators
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
    def prange(*args):
        return range(*args)

def find_benchmark_symbol(base, market_data_arrays, quote='USDT'):
    """
    Finds BTC or ETH benchmark symbol within market_data_arrays.
    Example: base='BTC' -> 'BTCUSDT', 'BTCUSDC', 'BTC', etc.
    """
    if not market_data_arrays:
        return None
    candidates = [
        f"{base}{quote}",
        f"{base}USDT",
        f"{base}USDC",
        f"{base}USD",
        f"{base}FDUSD",
        f"{base}BUSD",
        base
    ]
    for c in candidates:
        if c in market_data_arrays:
            return c
    # Fallback: exact prefix matching (excluding compound tokens like BTCDOM or ETHFI)
    for k in market_data_arrays.keys():
        if k.startswith(base) and not any(k.startswith(ex) for ex in [f"{base}DOM", f"{base}FI", f"{base}W", f"{base}2"]):
            return k
    return None

def calculate_buy_and_hold_equity(market_data_arrays, symbols, initial_capital, timestamps, start_date=None):
    if not symbols or len(timestamps) == 0:
        return pd.Series()

    if isinstance(symbols, str):
        symbols = [symbols]

    bnh_index = pd.to_datetime(timestamps, utc=True)
    df_bnh = pd.DataFrame(index=bnh_index)
    
    valid_symbols = [s for s in symbols if market_data_arrays and s in market_data_arrays]
    if not valid_symbols:
        return pd.Series(float(initial_capital), index=bnh_index)

    split_capital = float(initial_capital) / len(valid_symbols)
    total_value = pd.Series(0.0, index=df_bnh.index)
    
    start_idx = 0
    if start_date is not None:
        start_date_ts = pd.to_datetime(start_date, utc=True)
        locs = np.where(bnh_index >= start_date_ts)[0]
        if len(locs) > 0:
            start_idx = locs[0]
            
    for symbol in valid_symbols:
        closes_series = market_data_arrays[symbol]['Close']
        aligned_closes = closes_series.reindex(bnh_index).ffill().bfill()
        active_closes = aligned_closes.values[start_idx:]
        
        first_valid_idx = np.where(~np.isnan(active_closes))[0]
        symbol_value = pd.Series(split_capital, index=bnh_index)
        
        if len(first_valid_idx) > 0:
            local_first_idx = first_valid_idx[0]
            global_first_idx = start_idx + local_first_idx
            
            start_price = active_closes[local_first_idx]
            if start_price > 0:
                amount = split_capital / start_price
                future_values = aligned_closes.iloc[global_first_idx:] * amount
                symbol_value.iloc[global_first_idx:] = future_values
                
        total_value = total_value.add(symbol_value, fill_value=0)
            
    return total_value

def calculate_benchmark_metrics(market_data_arrays, symbol, initial_capital, timestamps, start_date=None, interval='4h', config=None):
    """
    Calculates comprehensive Buy & Hold performance metrics for a specified benchmark symbol (e.g. BTC or ETH).
    """
    if not market_data_arrays or not symbol or symbol not in market_data_arrays or len(timestamps) == 0:
        return None
        
    bnh_equity = calculate_buy_and_hold_equity(market_data_arrays, [symbol], initial_capital, timestamps, start_date=start_date)
    if bnh_equity.empty or len(bnh_equity) < 2:
        return None
        
    start_dt = bnh_equity.index.min()
    end_dt = bnh_equity.index.max()
    duration = end_dt - start_dt
    years = duration.days / 365.25 if duration.days > 0 else 1e-9
    
    init_cap = float(initial_capital)
    final_eq = float(bnh_equity.iloc[-1])
    total_return_pct = ((final_eq / init_cap) - 1.0) * 100.0
    cagr = (((final_eq / init_cap) ** (1.0 / years)) - 1.0) if (years > 0 and final_eq > 0) else 0.0
    
    returns_series = bnh_equity.pct_change().dropna()
    
    bar_type = getattr(config.data, 'bar_type', 'time') if config and hasattr(config, 'data') else 'time'
    total_days = years * 365.0
    ann_factor = get_annualization_factor(interval, df_len=len(bnh_equity), total_days=total_days, bar_type=bar_type)
    
    std = returns_series.std()
    annual_volatility = (std * np.sqrt(ann_factor)) if std > 0 else 0.0
    sharpe_ratio = ((returns_series.mean() / std) * np.sqrt(ann_factor)) if std > 0 else 0.0
    
    downside_sq = np.minimum(returns_series, 0.0) ** 2
    semideviation = np.sqrt(downside_sq.mean()) * np.sqrt(ann_factor)
    sortino_ratio = (cagr / semideviation) if semideviation > 0 else 0.0
    
    _, max_dd_pct, avg_dd_pct, max_dd_dur, avg_dd_dur = calculate_drawdowns(bnh_equity)
    calmar_ratio = (cagr * 100.0) / max_dd_pct if max_dd_pct > 0 else 0.0
    
    return {
        'symbol': symbol,
        'equity_curve': bnh_equity,
        'final_equity': final_eq,
        'total_return_pct': total_return_pct,
        'cagr': cagr,
        'cagr_pct': cagr * 100.0,
        'annual_volatility_pct': annual_volatility * 100.0,
        'sharpe_ratio': sharpe_ratio,
        'sortino_ratio': sortino_ratio,
        'max_dd_pct': max_dd_pct,
        'calmar_ratio': calmar_ratio,
        'exposure_pct': 100.0
    }

def calculate_advanced_stats(returns_series):
    if returns_series.empty: return {}
    
    mean = returns_series.mean()
    std = returns_series.std()
    skew = returns_series.skew()
    kurt = returns_series.kurtosis()
    
    var_95 = np.percentile(returns_series, 5)
    var_99 = np.percentile(returns_series, 1)
    
    cvar_95 = returns_series[returns_series <= var_95].mean()
    tail_ratio = np.abs(np.percentile(returns_series, 95) / np.percentile(returns_series, 5))
    
    return {
        'skew': skew, 'kurtosis': kurt,
        'var_95': var_95, 'var_99': var_99, 'cvar_95': cvar_95,
        'tail_ratio': tail_ratio
    }

@njit(cache=True)
def _mc_simulation_kernel(
    block_offsets,
    block_durations,
    block_base_rets,
    block_assignments,
    n_blocks,
    block_sec,
    start_ts,
    initial_capital,
    n_simulations,
    ruin_threshold,
    sim_total_days,
    use_ldf, use_pdg,
    ldf_mult_val,
    pdg_hard, pdg_min
):
    """Monte Carlo simulation inner kernel — Numba JIT accelerated."""
    final_equities = np.empty(n_simulations, dtype=np.float64)
    max_drawdowns = np.empty(n_simulations, dtype=np.float64)
    ruin_count = 0
    
    # DD counter thresholds
    dd_thresholds = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0])
    dd_counters = np.zeros(len(dd_thresholds), dtype=np.int64)
    
    # Window days for win rate calculation
    windows_days = np.array([7, 30, 90, 180, 365], dtype=np.int64)
    mc_win_counts = np.zeros(len(windows_days), dtype=np.int64)
    mc_total_counts = np.zeros(len(windows_days), dtype=np.int64)
    
    # Find trade indices for each block
    block_trade_starts = np.zeros(n_blocks + 1, dtype=np.int64)
    block_trade_counts = np.zeros(n_blocks, dtype=np.int64)
    for t in range(len(block_assignments)):
        block_trade_counts[block_assignments[t]] += 1
    # Cumulative start indices
    cumsum = 0
    for b in range(n_blocks):
        block_trade_starts[b] = cumsum
        cumsum += block_trade_counts[b]
    block_trade_starts[n_blocks] = cumsum
    
    # Max trades per block
    max_trades_in_block = 0
    for b in range(n_blocks):
        if block_trade_counts[b] > max_trades_in_block:
            max_trades_in_block = block_trade_counts[b]
            
    # Worst case capacity
    max_trades_in_sim = n_blocks * max_trades_in_block
    
    max_events = 2 * max_trades_in_sim
    ev_times = np.empty(max_events, dtype=np.float64)
    ev_types = np.empty(max_events, dtype=np.int32)  # 1=entry, 0=exit
    ev_trade_ids = np.empty(max_events, dtype=np.int32)
    ev_base_rets = np.empty(max_events, dtype=np.float64)
    sort_keys = np.empty(max_events, dtype=np.float64)
    
    ot_equity = np.empty(max_trades_in_sim, dtype=np.float64)
    ot_cmult = np.empty(max_trades_in_sim, dtype=np.float64)
    ot_active = np.zeros(max_trades_in_sim, dtype=np.int32)
    
    eq_history = np.empty(max_events + 1, dtype=np.float64)
    daily_equity = np.empty(sim_total_days + 1, dtype=np.float64)
    
    for sim in range(n_simulations):
        # Block sampling
        sampled_indices = np.random.randint(0, n_blocks, size=n_blocks)
        
        ev_count = 0
        trade_id = 0
        
        for t_idx in range(n_blocks):
            b_idx = sampled_indices[t_idx]
            synth_block_start = start_ts + t_idx * block_sec
            b_start = block_trade_starts[b_idx]
            b_end = block_trade_starts[b_idx + 1]
            
            for j in range(b_start, b_end):
                s_entry = synth_block_start + block_offsets[j]
                s_exit = s_entry + block_durations[j]
                base_ret = block_base_rets[j]
                
                ev_times[ev_count] = s_entry
                ev_types[ev_count] = 1
                ev_trade_ids[ev_count] = trade_id
                ev_base_rets[ev_count] = base_ret
                ev_count += 1
                
                ev_times[ev_count] = s_exit
                ev_types[ev_count] = 0
                ev_trade_ids[ev_count] = trade_id
                ev_base_rets[ev_count] = base_ret
                ev_count += 1
                
                trade_id += 1
        
        # Sort events (time, type)
        for k in range(ev_count):
            sort_keys[k] = ev_times[k] * 10.0 + ev_types[k]
        
        idx_sorted = np.argsort(sort_keys[:ev_count])
        
        cash = initial_capital
        hwm = initial_capital
        
        for k in range(trade_id):
            ot_active[k] = 0
        
        eq_history[0] = initial_capital
        eq_hist_count = 1
        
        for k in range(sim_total_days + 1):
            daily_equity[k] = np.nan
        daily_equity[0] = initial_capital
        
        for ev_i in range(ev_count):
            k = idx_sorted[ev_i]
            ev_time = ev_times[k]
            ev_type = ev_types[k]
            t_id = ev_trade_ids[k]
            b_ret = ev_base_rets[k]
            
            if ev_type == 1:  # Entry
                current_equity = cash
                if current_equity > hwm:
                    hwm = current_equity
                dd = (hwm - current_equity) / hwm if hwm > 0.0 else 0.0
                
                c_mult = 1.0
                if use_ldf:
                    val = 1.0 - (dd * ldf_mult_val)
                    if val < 0.0:
                        val = 0.0
                    c_mult *= val
                if use_pdg:
                    val = 1.0 - (dd / pdg_hard)
                    if val < pdg_min:
                        val = pdg_min
                    c_mult *= val

                ot_equity[t_id] = current_equity
                ot_cmult[t_id] = c_mult
                ot_active[t_id] = 1
                
            else:  # Exit (ev_type == 0)
                if ot_active[t_id] == 1:
                    pnl = b_ret * ot_cmult[t_id] * ot_equity[t_id]
                    cash += pnl
                    ot_active[t_id] = 0
                    
                    if cash > hwm:
                        hwm = cash
                    eq_history[eq_hist_count] = cash
                    eq_hist_count += 1
                    
                    # Daily equity
                    day_idx = int((ev_time - start_ts) / 86400.0)
                    if 0 <= day_idx <= sim_total_days:
                        daily_equity[day_idx] = cash
        
        final_eq = cash
        final_equities[sim] = final_eq
        
        # Forward fill daily equity
        last_valid = initial_capital
        for d in range(sim_total_days + 1):
            if np.isnan(daily_equity[d]):
                daily_equity[d] = last_valid
            else:
                last_valid = daily_equity[d]
        
        # Max drawdown calculation
        peak = daily_equity[0]
        max_dd = 0.0
        for d in range(sim_total_days + 1):
            if daily_equity[d] > peak:
                peak = daily_equity[d]
            if peak > 0.0:
                dd_val = (peak - daily_equity[d]) / peak * 100.0
                if dd_val > max_dd:
                    max_dd = dd_val
        max_drawdowns[sim] = max_dd
        
        # Ruin check
        min_eq = daily_equity[0]
        for d in range(1, sim_total_days + 1):
            if daily_equity[d] < min_eq:
                min_eq = daily_equity[d]
        if min_eq <= ruin_threshold:
            ruin_count += 1
        
        # DD counters
        for t_i in range(len(dd_thresholds)):
            if max_dd > dd_thresholds[t_i]:
                dd_counters[t_i] += 1
        
        # Window win rates
        for w_i in range(len(windows_days)):
            w_days = windows_days[w_i]
            if sim_total_days + 1 > w_days:
                for d in range(w_days, sim_total_days + 1):
                    mc_total_counts[w_i] += 1
                    if daily_equity[d] > daily_equity[d - w_days]:
                        mc_win_counts[w_i] += 1
    
    return final_equities, max_drawdowns, ruin_count, dd_counters, mc_win_counts, mc_total_counts

@njit(cache=True)
def _mc_equity_bootstrap_kernel(
    daily_returns,
    initial_capital,
    n_simulations,
    block_size,
    n_blocks,
    sim_days,
    use_ldf, use_pdg,
    ldf_mult_val, pdg_hard, pdg_min
):
    """Monte Carlo Equity Bootstrap kernel — Numba JIT accelerated.
    
    Bootstraps daily equity curve returns in time-blocks to simulate paths,
    preserving autocorrelation and capturing mark-to-market drawdown profiles.
    """
    n_returns = len(daily_returns)
    n_available_blocks = n_returns - block_size + 1
    if n_available_blocks < 1:
        n_available_blocks = 1
    
    final_equities = np.empty(n_simulations, dtype=np.float64)
    max_drawdowns = np.empty(n_simulations, dtype=np.float64)
    all_paths = np.empty((n_simulations, sim_days + 1), dtype=np.float64)
    
    dd_thresholds = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0])
    dd_counters = np.zeros(len(dd_thresholds), dtype=np.int64)
    
    windows_days = np.array([7, 30, 90, 180, 365], dtype=np.int64)
    mc_win_counts = np.zeros(len(windows_days), dtype=np.int64)
    mc_total_counts = np.zeros(len(windows_days), dtype=np.int64)
    
    equity_path = np.empty(sim_days + 1, dtype=np.float64)
    ruin_count = 0
    ruin_threshold = initial_capital * 0.10
    
    for sim in range(n_simulations):
        block_starts = np.random.randint(0, n_available_blocks, size=n_blocks)
        
        equity_path[0] = initial_capital
        all_paths[sim, 0] = initial_capital
        hwm = initial_capital
        idx = 1
        for b in range(n_blocks):
            start = block_starts[b]
            for d in range(block_size):
                if idx <= sim_days:
                    current_equity = equity_path[idx - 1]
                    if current_equity > hwm:
                        hwm = current_equity
                    
                    dd = (hwm - current_equity) / hwm if hwm > 0.0 else 0.0
                    
                    c_mult = 1.0
                    if use_ldf:
                        val = 1.0 - (dd * ldf_mult_val)
                        if val < 0.0:
                            val = 0.0
                        c_mult *= val
                    if use_pdg:
                        val = 1.0 - (dd / pdg_hard)
                        if val < pdg_min:
                            val = pdg_min
                        c_mult *= val
                    
                    new_eq = current_equity * (1.0 + daily_returns[start + d] * c_mult)
                    equity_path[idx] = new_eq
                    all_paths[sim, idx] = new_eq
                    idx += 1
        
        final_equities[sim] = equity_path[sim_days]
        
        # Max drawdown calculation
        peak = equity_path[0]
        max_dd = 0.0
        min_eq = equity_path[0]
        for d in range(sim_days + 1):
            if equity_path[d] > peak:
                peak = equity_path[d]
            if equity_path[d] < min_eq:
                min_eq = equity_path[d]
            if peak > 0.0:
                dd_val = (peak - equity_path[d]) / peak * 100.0
                if dd_val > max_dd:
                    max_dd = dd_val
        max_drawdowns[sim] = max_dd
        
        if min_eq <= ruin_threshold:
            ruin_count += 1
        
        for t_i in range(len(dd_thresholds)):
            if max_dd > dd_thresholds[t_i]:
                dd_counters[t_i] += 1
        
        for w_i in range(len(windows_days)):
            w_days = windows_days[w_i]
            if sim_days >= w_days:
                for d in range(w_days, sim_days + 1):
                    mc_total_counts[w_i] += 1
                    if equity_path[d] > equity_path[d - w_days]:
                        mc_win_counts[w_i] += 1
    
    return final_equities, max_drawdowns, ruin_count, dd_counters, mc_win_counts, mc_total_counts, all_paths

def run_monte_carlo_simulation(trades_df, initial_capital, config=None, n_simulations=10000, equity_curve=None):
    """
    Monte Carlo Simulation (Equity Curve Returns Bootstrap - Numba JIT Optimized).
    
    Bootstraps mark-to-market daily returns to preserve market dynamics,
    naturally incorporating unrealized drawdown risks.
    """
    if equity_curve is None or equity_curve.empty:
        return {}
    
    daily_equity = equity_curve.resample('D').last().dropna()
    if len(daily_equity) < 60:
        return {}
    
    use_ldf = getattr(config.filters, 'enable_linear_drawdown_filter', False) if config else False
    use_pdg = getattr(config.filters, 'enable_prop_drawdown_gate', False) if config else False
    ldf_mult_val = getattr(config.filters, 'linear_drawdown_multiplier', 1.0) if config else 1.0
    pdg_hard = getattr(config.filters, 'prop_drawdown_hard_stop', 0.5) if config else 0.5
    pdg_min = getattr(config.filters, 'prop_drawdown_min_multiplier', 0.1) if config else 0.1

    historical_hwm = daily_equity.cummax()
    historical_dd = (historical_hwm - daily_equity) / historical_hwm
    
    historical_c_mult = np.ones(len(historical_dd))
    if use_ldf:
        val = 1.0 - (historical_dd.values * ldf_mult_val)
        val = np.maximum(val, 0.0)
        historical_c_mult *= val
    if use_pdg:
        val = 1.0 - (historical_dd.values / pdg_hard)
        val = np.maximum(val, pdg_min)
        historical_c_mult *= val
    historical_c_mult = np.maximum(historical_c_mult, 0.001)
    
    raw_returns = daily_equity.pct_change().dropna().values
    c_mult_shifted = historical_c_mult[:-1]
    daily_returns = (raw_returns / c_mult_shifted).astype(np.float64)

    n_days = len(daily_returns)
    block_size = 30
    n_blocks = max(1, n_days // block_size)
    sim_days = n_blocks * block_size
    
    final_equities, max_drawdowns, ruin_count, dd_counters, mc_win_counts, mc_total_counts, all_paths = _mc_equity_bootstrap_kernel(
        daily_returns, float(initial_capital), n_simulations,
        block_size, n_blocks, sim_days,
        use_ldf, use_pdg, ldf_mult_val, pdg_hard, pdg_min
    )
    
    if len(final_equities) == 0:
        return {}
    
    results = {
        'n_simulations': n_simulations,
        'median_equity': float(np.median(final_equities)),
        'worst_case_equity_99': float(np.percentile(final_equities, 1)),
        'best_case_equity_95': float(np.percentile(final_equities, 95)),
        'median_dd': float(np.median(max_drawdowns)),
        'worst_case_dd_99': float(np.percentile(max_drawdowns, 99)),
        'risk_of_ruin_pct': float((ruin_count / n_simulations) * 100),
    }
    
    dd_thresholds = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    for i, t in enumerate(dd_thresholds):
        results[f'prob_dd_over_{t}_pct'] = float((dd_counters[i] / n_simulations) * 100)
    
    windows_names = ['1_week', '1_month', '3_months', '6_months', '12_months']
    for i, w_name in enumerate(windows_names):
        if mc_total_counts[i] > 0:
            results[f'win_rate_{w_name}'] = float((mc_win_counts[i] / mc_total_counts[i]) * 100)
        else:
            results[f'win_rate_{w_name}'] = np.nan

    # Confidence Cone (Fan Chart) Calculations
    init_cap = float(initial_capital)
    p99 = np.percentile(all_paths, 99, axis=0)
    p95 = np.percentile(all_paths, 95, axis=0)
    p75 = np.percentile(all_paths, 75, axis=0)
    p50 = np.percentile(all_paths, 50, axis=0)
    p25 = np.percentile(all_paths, 25, axis=0)
    p5 = np.percentile(all_paths, 5, axis=0)
    p1 = np.percentile(all_paths, 1, axis=0)

    cone_days = np.arange(sim_days + 1)
    start_date = daily_equity.index[0]
    cone_dates = [(start_date + pd.Timedelta(days=int(d))).strftime('%Y-%m-%d') for d in cone_days]

    cone_df = pd.DataFrame({
        'Day_Index': cone_days,
        'Date': cone_dates,
        'Percentile_99': np.round(((p99 / init_cap) - 1.0) * 100.0, 2),
        'Percentile_95': np.round(((p95 / init_cap) - 1.0) * 100.0, 2),
        'Percentile_75': np.round(((p75 / init_cap) - 1.0) * 100.0, 2),
        'Median': np.round(((p50 / init_cap) - 1.0) * 100.0, 2),
        'Percentile_25': np.round(((p25 / init_cap) - 1.0) * 100.0, 2),
        'Percentile_5': np.round(((p5 / init_cap) - 1.0) * 100.0, 2),
        'Percentile_1': np.round(((p1 / init_cap) - 1.0) * 100.0, 2),
        'Equity_P99_USD': np.round(p99, 2),
        'Equity_P95_USD': np.round(p95, 2),
        'Equity_P75_USD': np.round(p75, 2),
        'Equity_Median_USD': np.round(p50, 2),
        'Equity_P25_USD': np.round(p25, 2),
        'Equity_P5_USD': np.round(p5, 2),
        'Equity_P1_USD': np.round(p1, 2),
    })
    results['cone_df'] = cone_df
            
    return results

@njit(cache=True)
def _prop_firm_mc_kernel(
    block_offsets,
    block_durations,
    block_base_rets,
    block_assignments,
    n_blocks,
    block_sec,
    start_ts,
    initial_capital,
    n_simulations,
    max_dd_limit,
    daily_dd_limit,
    use_ldf, use_pdg,
    ldf_mult_val,
    pdg_hard, pdg_min
):
    """Prop Firm Monte Carlo inner kernel — Numba JIT accelerated."""
    final_equities = np.empty(n_simulations, dtype=np.float64)
    prop_max_dds = np.empty(n_simulations, dtype=np.float64)
    prop_daily_dds = np.empty(n_simulations, dtype=np.float64)
    survival_days = np.empty(n_simulations, dtype=np.float64)
    blown_flags = np.zeros(n_simulations, dtype=np.int32)  # 0=survived, 1=max_dd, 2=daily_dd
    
    dd_thresholds = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0])
    dd_counters = np.zeros(len(dd_thresholds), dtype=np.int64)
    
    block_trade_starts = np.zeros(n_blocks + 1, dtype=np.int64)
    block_trade_counts = np.zeros(n_blocks, dtype=np.int64)
    for t in range(len(block_assignments)):
        block_trade_counts[block_assignments[t]] += 1
    cumsum = 0
    for b in range(n_blocks):
        block_trade_starts[b] = cumsum
        cumsum += block_trade_counts[b]
    block_trade_starts[n_blocks] = cumsum
    
    max_trades_in_block = 0
    for b in range(n_blocks):
        if block_trade_counts[b] > max_trades_in_block:
            max_trades_in_block = block_trade_counts[b]
            
    max_trades_in_sim = n_blocks * max_trades_in_block
    
    max_events = 2 * max_trades_in_sim
    ev_times = np.empty(max_events, dtype=np.float64)
    ev_types = np.empty(max_events, dtype=np.int32)
    ev_trade_ids = np.empty(max_events, dtype=np.int32)
    ev_base_rets = np.empty(max_events, dtype=np.float64)
    sort_keys = np.empty(max_events, dtype=np.float64)
    
    ot_equity = np.empty(max_trades_in_sim, dtype=np.float64)
    ot_cmult = np.empty(max_trades_in_sim, dtype=np.float64)
    ot_active = np.zeros(max_trades_in_sim, dtype=np.int32)
    
    for sim in range(n_simulations):
        sampled_indices = np.random.randint(0, n_blocks, size=n_blocks)
        
        ev_count = 0
        trade_id = 0
        
        for t_idx in range(n_blocks):
            b_idx = sampled_indices[t_idx]
            synth_block_start = start_ts + t_idx * block_sec
            b_start = block_trade_starts[b_idx]
            b_end = block_trade_starts[b_idx + 1]
            
            for j in range(b_start, b_end):
                s_entry = synth_block_start + block_offsets[j]
                s_exit = s_entry + block_durations[j]
                
                ev_times[ev_count] = s_entry
                ev_types[ev_count] = 1
                ev_trade_ids[ev_count] = trade_id
                ev_base_rets[ev_count] = block_base_rets[j]
                ev_count += 1
                
                ev_times[ev_count] = s_exit
                ev_types[ev_count] = 0
                ev_trade_ids[ev_count] = trade_id
                ev_base_rets[ev_count] = block_base_rets[j]
                ev_count += 1
                
                trade_id += 1
        
        for k in range(ev_count):
            sort_keys[k] = ev_times[k] * 10.0 + ev_types[k]
        idx_sorted = np.argsort(sort_keys[:ev_count])
        
        cash = initial_capital
        hwm = initial_capital
        
        for k in range(trade_id):
            ot_active[k] = 0
        
        blown = 0
        current_day_idx = 0
        day_start_equity = initial_capital
        min_equity_today = initial_capital
        max_prop_dd_seen = 0.0
        max_daily_dd_seen = 0.0
        day_count = 0
        
        for ev_i in range(ev_count):
            if blown > 0:
                break
            k = idx_sorted[ev_i]
            ev_time = ev_times[k]
            ev_type = ev_types[k]
            t_id = ev_trade_ids[k]
            b_ret = ev_base_rets[k]
            
            ev_day_idx = int((ev_time - start_ts) / 86400.0)
            
            if ev_day_idx != current_day_idx:
                prop_dd_from_capital = (initial_capital - min_equity_today) / initial_capital
                if prop_dd_from_capital > max_prop_dd_seen:
                    max_prop_dd_seen = prop_dd_from_capital
                if prop_dd_from_capital >= max_dd_limit:
                    blown = 1
                    break
                
                daily_dd = (day_start_equity - min_equity_today) / day_start_equity if day_start_equity > 0.0 else 0.0
                if daily_dd > max_daily_dd_seen:
                    max_daily_dd_seen = daily_dd
                if daily_dd >= daily_dd_limit:
                    blown = 2
                    break
                
                days_diff = ev_day_idx - current_day_idx
                day_count += days_diff
                day_start_equity = cash
                min_equity_today = cash
                current_day_idx = ev_day_idx
            
            if ev_type == 1:  # Entry
                current_equity = cash
                if current_equity > hwm:
                    hwm = current_equity
                dd = (hwm - current_equity) / hwm if hwm > 0.0 else 0.0
                
                c_mult = 1.0
                if use_ldf:
                    val = 1.0 - (dd * ldf_mult_val)
                    if val < 0.0:
                        val = 0.0
                    c_mult *= val
                if use_pdg:
                    val = 1.0 - (dd / pdg_hard)
                    if val < pdg_min:
                        val = pdg_min
                    c_mult *= val

                ot_equity[t_id] = current_equity
                ot_cmult[t_id] = c_mult
                ot_active[t_id] = 1
                
            else:  # Exit (ev_type == 0)
                if ot_active[t_id] == 1:
                    pnl = b_ret * ot_cmult[t_id] * ot_equity[t_id]
                    cash += pnl
                    ot_active[t_id] = 0
            
            if cash < min_equity_today:
                min_equity_today = cash
        
        # End of backtest check
        if blown == 0:
            prop_dd_from_capital = (initial_capital - min_equity_today) / initial_capital
            if prop_dd_from_capital > max_prop_dd_seen:
                max_prop_dd_seen = prop_dd_from_capital
            if prop_dd_from_capital >= max_dd_limit:
                blown = 1
            else:
                daily_dd = (day_start_equity - min_equity_today) / day_start_equity if day_start_equity > 0.0 else 0.0
                if daily_dd > max_daily_dd_seen:
                    max_daily_dd_seen = daily_dd
                if daily_dd >= daily_dd_limit:
                    blown = 2
        
        final_equities[sim] = cash
        prop_max_dds[sim] = max_prop_dd_seen * 100.0
        prop_daily_dds[sim] = max_daily_dd_seen * 100.0
        survival_days[sim] = day_count
        blown_flags[sim] = blown
        
        dd_pct = max_prop_dd_seen * 100.0
        for t_i in range(len(dd_thresholds)):
            if dd_pct > dd_thresholds[t_i]:
                dd_counters[t_i] += 1
    
    return final_equities, prop_max_dds, prop_daily_dds, survival_days, blown_flags, dd_counters

def run_prop_firm_monte_carlo(trades_df, initial_capital, max_dd_pct, daily_dd_pct, config=None, n_simulations=10000):
    """
    Prop Firm Monte Carlo Simulation (Time-Block Bootstrapping - Numba JIT Optimized).
    
    Simulates concurrent position paths and calculates drawdown breaches per prop firm rules:
    - Max DD: Static drawdown measured from initial capital floor.
    - Daily DD: Drawdown measured from day-start baseline equity.
    """
    if trades_df is None or trades_df.empty:
        return {}

    df_sorted = trades_df.sort_values(by='entry_dt').copy()
    entry_ts_array = pd.to_datetime(df_sorted['entry_dt'], utc=True).astype('int64').values // 10**9
    exit_ts_array = pd.to_datetime(df_sorted['exit_dt'], utc=True).astype('int64').values // 10**9
    
    start_ts = entry_ts_array.min()
    end_ts = exit_ts_array.max()
    
    if pd.isna(start_ts) or pd.isna(end_ts) or len(df_sorted) < 2:
        return {}
        
    total_sec = end_ts - start_ts
    block_sec = 30 * 24 * 3600
    n_blocks = max(1, int(np.ceil(total_sec / block_sec)))
    
    pnl_usd_list = df_sorted['pnl'].values
    mult_list = df_sorted['combined_mult'].values if 'combined_mult' in df_sorted.columns else np.ones(len(df_sorted))
    total_eq_list = df_sorted['total_equity_at_entry'].values if 'total_equity_at_entry' in df_sorted.columns else np.full(len(df_sorted), initial_capital)
    
    n_trades = len(df_sorted)
    t_block_idx = np.empty(n_trades, dtype=np.int64)
    t_offset = np.empty(n_trades, dtype=np.float64)
    t_duration = np.empty(n_trades, dtype=np.float64)
    t_base_ret = np.empty(n_trades, dtype=np.float64)
    
    for idx in range(n_trades):
        pnl = pnl_usd_list[idx]
        mult = mult_list[idx]
        eq_at_entry = total_eq_list[idx]
        
        if eq_at_entry <= 0:
            base_ret = -1.0
        else:
            base_ret = (pnl / eq_at_entry) / mult if mult > 0 else 0.0
            
        t_entry = entry_ts_array[idx]
        t_exit = exit_ts_array[idx]
        duration = t_exit - t_entry
        
        sec_offset = t_entry - start_ts
        block_idx = min(int(sec_offset // block_sec), n_blocks - 1)
        
        block_start_ts_val = start_ts + block_idx * block_sec
        offset_entry = t_entry - block_start_ts_val
        
        t_block_idx[idx] = block_idx
        t_offset[idx] = offset_entry
        t_duration[idx] = duration
        t_base_ret[idx] = base_ret
    
    sort_order = np.argsort(t_block_idx)
    block_offsets = t_offset[sort_order].astype(np.float64)
    block_durations = t_duration[sort_order].astype(np.float64)
    block_base_rets = t_base_ret[sort_order].astype(np.float64)
    block_assignments = t_block_idx[sort_order].astype(np.int64)
    
    max_dd_limit = max_dd_pct / 100.0
    daily_dd_limit = daily_dd_pct / 100.0
    
    use_ldf = getattr(config.filters, 'enable_linear_drawdown_filter', False) if config else False
    use_pdg = getattr(config.filters, 'enable_prop_drawdown_gate', False) if config else False
    
    ldf_mult_val = getattr(config.filters, 'linear_drawdown_multiplier', 1.0) if config else 1.0
    pdg_hard = getattr(config.filters, 'prop_drawdown_hard_stop', 0.5) if config else 0.5
    pdg_min = getattr(config.filters, 'prop_drawdown_min_multiplier', 0.1) if config else 0.1
    
    final_equities, prop_max_dds, prop_daily_dds, survival_days_arr, blown_flags, dd_counters = _prop_firm_mc_kernel(
        block_offsets, block_durations, block_base_rets, block_assignments,
        n_blocks, float(block_sec), float(start_ts), float(initial_capital),
        n_simulations, max_dd_limit, daily_dd_limit,
        use_ldf, use_pdg,
        ldf_mult_val, pdg_hard, pdg_min
    )

    if len(final_equities) == 0:
        return {}
    
    blown_by_max_dd = int(np.sum(blown_flags == 1))
    blown_by_daily_dd = int(np.sum(blown_flags == 2))
    blown_total = blown_by_max_dd + blown_by_daily_dd
    survived = n_simulations - blown_total
    
    survival_rate = (survived / n_simulations) * 100
    blow_rate = (blown_total / n_simulations) * 100
    
    results = {
        'n_simulations': n_simulations,
        'max_dd_limit': max_dd_pct,
        'daily_dd_limit': daily_dd_pct,
        'survival_rate': survival_rate,
        'blow_rate': blow_rate,
        'blown_by_max_dd_pct': (blown_by_max_dd / n_simulations) * 100,
        'blown_by_daily_dd_pct': (blown_by_daily_dd / n_simulations) * 100,
        'median_max_prop_dd': np.median(prop_max_dds),
        'worst_prop_dd_95': np.percentile(prop_max_dds, 95),
        'worst_prop_dd_99': np.percentile(prop_max_dds, 99),
        'median_daily_dd': np.median(prop_daily_dds),
        'worst_daily_dd_95': np.percentile(prop_daily_dds, 95),
        'worst_daily_dd_99': np.percentile(prop_daily_dds, 99),
        'median_equity': np.median(final_equities),
        'avg_survival_days': np.mean(survival_days_arr),
        'median_survival_days': np.median(survival_days_arr),
    }
    
    dd_thresholds = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    for i, t in enumerate(dd_thresholds):
        results[f'prob_dd_over_{t}_pct'] = (dd_counters[i] / n_simulations) * 100
    
    return results

def calculate_rolling_metrics(equity_curve, window_days=90):
    """
    Calculates Rolling Sharpe ratio to assess strategy stability over time.
    """
    if equity_curve is None or equity_curve.empty: return pd.Series()
    
    returns = equity_curve.pct_change().dropna()
    
    # Estimate bar frequency per day
    bars_per_day = 0
    if len(equity_curve) > 1:
        time_diff = (equity_curve.index[-1] - equity_curve.index[0]).total_seconds() / len(equity_curve)
        bars_per_day = (24 * 3600) / time_diff
    
    if bars_per_day == 0: return pd.Series()
    
    window_bars = int(window_days * bars_per_day)
    if len(returns) < window_bars: return pd.Series()
    
    rolling_mean = returns.rolling(window=window_bars).mean()
    rolling_std = returns.rolling(window=window_bars).std()
    ann_factor = np.sqrt(365 * bars_per_day)
    
    rolling_sharpe = (rolling_mean / rolling_std) * ann_factor
    return rolling_sharpe.dropna()

def analyze_streaks(trades_df):
    """
    Analyzes consecutive winning and losing trade streaks.
    """
    if trades_df is None or trades_df.empty:
        return 0, 0, 0, 0
    
    pnl = trades_df['pnl'].values
    signs = np.sign(pnl)
    
    diff = np.diff(np.concatenate(([0], signs)))
    indices = np.where(diff != 0)[0]
    
    groups = np.split(signs, indices[1:])
    
    winning_streaks = [len(g) for g in groups if len(g) > 0 and g[0] > 0]
    losing_streaks = [len(g) for g in groups if len(g) > 0 and g[0] < 0]
    
    max_win_streak = max(winning_streaks) if winning_streaks else 0
    max_loss_streak = max(losing_streaks) if losing_streaks else 0
    avg_win_streak = np.mean(winning_streaks) if winning_streaks else 0
    avg_loss_streak = np.mean(losing_streaks) if losing_streaks else 0
    
    return max_win_streak, max_loss_streak, avg_win_streak, avg_loss_streak

def get_annualization_factor(interval_str, df_len=None, total_days=None, bar_type='time'):
    if bar_type == 'dollar' and df_len is not None and total_days is not None and total_days > 0:
        return 365 * (df_len / total_days)
        
    if 'm' in interval_str:
        minutes = int(interval_str.replace('m', ''))
        return 365 * 24 * (60 / minutes)
    elif 'h' in interval_str:
        hours = int(interval_str.replace('h', ''))
        return 365 * (24 / hours)
    elif 'd' in interval_str:
        days = int(interval_str.replace('d', ''))
        return 365 / days
    elif 'w' in interval_str:
        weeks = int(interval_str.replace('w', ''))
        return 52 / weeks
    return 365 

def calculate_drawdowns(equity_series):
    if equity_series is None or len(equity_series) < 2: return [], 0, 0, pd.Timedelta(0), pd.Timedelta(0)
    high_water_mark_val = -np.inf; in_drawdown = False; drawdown_start_time = None
    periods = []; dd_magnitudes = []; dd_durations = []
    current_dd_peak_time = equity_series.index[0]
    max_dd_duration = pd.Timedelta(0)
    max_dd_period = {}
    for time, value in equity_series.items():
        if value >= high_water_mark_val:
            if in_drawdown:
                duration = time - drawdown_start_time
                dd_durations.append(duration)
                dd_slice = equity_series.loc[drawdown_start_time:time]
                trough_val = dd_slice.min()
                peak_val = high_water_mark_val
                if peak_val > 0:
                    magnitude = (peak_val - trough_val) / peak_val
                    dd_magnitudes.append(magnitude)
                    if not max_dd_period or magnitude > max_dd_period.get('magnitude', 0):
                        max_dd_period = {'magnitude': magnitude, 'duration': duration}
                in_drawdown = False; drawdown_start_time = None
            high_water_mark_val = value; current_dd_peak_time = time
        else:
            if not in_drawdown: in_drawdown = True; drawdown_start_time = current_dd_peak_time
    if in_drawdown:
        duration = equity_series.index[-1] - drawdown_start_time; dd_durations.append(duration)
        dd_slice = equity_series.loc[drawdown_start_time:]; trough_val = dd_slice.min()
        peak_val = high_water_mark_val
        if peak_val > 0:
            magnitude = (peak_val - trough_val) / peak_val; dd_magnitudes.append(magnitude)
            if not max_dd_period or magnitude > max_dd_period.get('magnitude', 0): max_dd_period = {'magnitude': magnitude, 'duration': duration}
    max_dd = max(dd_magnitudes) * 100 if dd_magnitudes else 0
    avg_dd = np.mean(dd_magnitudes) * 100 if dd_magnitudes else 0
    max_dd_duration = max_dd_period.get('duration', pd.Timedelta(0))
    avg_dd_duration = np.mean(dd_durations) if dd_durations else pd.Timedelta(0)
    return periods, max_dd, avg_dd, max_dd_duration, avg_dd_duration

def calculate_drawdown_series(equity_series: pd.Series) -> pd.Series:
    if equity_series is None or equity_series.empty: return pd.Series(dtype=float)
    high_water_mark = equity_series.cummax()
    peak_nonzero = high_water_mark.replace(0, np.nan)
    drawdown = ((equity_series - peak_nonzero) / peak_nonzero) * 100
    return drawdown.fillna(0)

def calculate_max_idle_duration(trades_df, start_dt, end_dt, config=None):
    """
    Calculates the maximum duration between consecutive trade exit dates.
    Under prop firm rules, inactivity resets upon trade exit.
    """
    effective_start_dt = start_dt
    if config and config.strategy.use_sma_filter:
        interval_str = config.data.interval
        if 'h' in interval_str:
            bar_delta = pd.Timedelta(hours=int(interval_str.replace('h', '')))
        elif 'd' in interval_str:
            bar_delta = pd.Timedelta(days=int(interval_str.replace('d', '')))
        elif 'm' in interval_str:
            bar_delta = pd.Timedelta(minutes=int(interval_str.replace('m', '')))
        else:
            bar_delta = pd.Timedelta(hours=4)
        warmup_time = bar_delta * config.strategy.sma_period
        effective_start_dt = start_dt + warmup_time

    if trades_df is None or trades_df.empty:
        return max(pd.Timedelta(0), end_dt - effective_start_dt)
    
    if 'exit_dt' not in trades_df.columns:
        return pd.Timedelta(0)
    
    valid_exits = trades_df['exit_dt'].dropna().sort_values()
    valid_exits = valid_exits[valid_exits >= effective_start_dt]
    
    if valid_exits.empty:
        return max(pd.Timedelta(0), end_dt - effective_start_dt)
        
    max_idle = pd.Timedelta(0)
    
    # 1. Start date to first exit
    first_idle = valid_exits.iloc[0] - effective_start_dt
    if first_idle > max_idle:
        max_idle = first_idle
        
    # 2. Maximum duration between consecutive exits
    diffs = valid_exits.diff().dropna()
    if not diffs.empty:
        max_diff = diffs.max()
        if max_diff > max_idle:
            max_idle = max_diff
            
    # 3. Last exit to end of backtest
    last_idle = end_dt - valid_exits.iloc[-1]
    if last_idle > max_idle:
        max_idle = last_idle
        
    return max_idle

def calculate_exposure_time(trades_df, start_dt, end_dt):
    """Calculates exposure time percentage using merged intervals."""
    if trades_df is None or trades_df.empty: return 0.0
    total_duration = end_dt - start_dt
    total_seconds = total_duration.total_seconds()
    if total_seconds <= 0: return 0.0
    
    intervals = []
    for _, trade in trades_df.iterrows():
        if pd.notna(trade.get('exit_dt')):
            t_start = trade['entry_dt']
            t_end = trade['exit_dt']
            if t_end > t_start:
                intervals.append((t_start, t_end))
    
    if not intervals:
        return 0.0
    
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for curr_start, curr_end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if curr_start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, curr_end))
        else:
            merged.append((curr_start, curr_end))
    
    exposed_seconds = sum((e - s).total_seconds() for s, e in merged)
    return (exposed_seconds / total_seconds) * 100
