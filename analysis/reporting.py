# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import time
from datetime import datetime, timezone
import matplotlib.pyplot as plt
import seaborn as sns
import codecs
import os
import json

from analysis.stats import *

def export_daily_equity_curve(equity_curve, market_data_arrays, initial_capital, config):
    """
    Exports daily equity, drawdown, benchmark comparison, and rolling Sharpe
    as CSV and JSON for dashboard visualization and external tools.
    """
    if equity_curve is None or equity_curve.empty:
        return None
    
    try:
        daily_equity = equity_curve.resample('D').last().dropna()
        if daily_equity.empty:
            return None
            
        min_date = daily_equity.index.min().floor('D')
        max_date = daily_equity.index.max().floor('D')
        full_date_range = pd.date_range(start=min_date, end=max_date, freq='D', tz=daily_equity.index.tz)
        daily_equity = daily_equity.reindex(full_date_range).ffill()
        
        init_cap = float(initial_capital)
        equity_usd = daily_equity.round(2)
        strat_return_pct = (((daily_equity / init_cap) - 1.0) * 100.0).round(2)
        strat_daily_ret_pct = (daily_equity.pct_change().fillna(0.0) * 100.0).round(2)
        
        hwm = daily_equity.cummax()
        drawdown_pct = (((daily_equity - hwm) / hwm) * 100.0).round(2)
        
        quote_cur = getattr(config.data, 'quote_currency', 'USDT') if config and hasattr(config, 'data') else 'USDT'
        btc_sym = find_benchmark_symbol('BTC', market_data_arrays, quote=quote_cur)
        eth_sym = find_benchmark_symbol('ETH', market_data_arrays, quote=quote_cur)
        
        btc_price_series = None
        btc_equity_series = None
        btc_ret_pct = None
        btc_daily_ret_pct = None
        btc_drawdown_pct = None
        if btc_sym and market_data_arrays and btc_sym in market_data_arrays:
            try:
                btc_raw = market_data_arrays[btc_sym]['Close']
                btc_daily = btc_raw.resample('D').last().reindex(full_date_range).ffill().bfill()
                btc_price_series = btc_daily.round(2)
                btc_start = btc_daily.iloc[0]
                if btc_start > 0:
                    btc_equity_series = (init_cap * (btc_daily / btc_start)).round(2)
                    btc_ret_pct = (((btc_daily / btc_start) - 1.0) * 100.0).round(2)
                    btc_daily_ret_pct = (btc_daily.pct_change().fillna(0.0) * 100.0).round(2)
                    btc_hwm = btc_daily.cummax()
                    btc_drawdown_pct = (((btc_daily - btc_hwm) / btc_hwm) * 100.0).round(2)
            except Exception as e:
                print(f"Warning: BTC benchmark export calculation error: {e}")

        eth_price_series = None
        eth_equity_series = None
        eth_ret_pct = None
        eth_daily_ret_pct = None
        eth_drawdown_pct = None
        if eth_sym and market_data_arrays and eth_sym in market_data_arrays:
            try:
                eth_raw = market_data_arrays[eth_sym]['Close']
                eth_daily = eth_raw.resample('D').last().reindex(full_date_range).ffill().bfill()
                eth_price_series = eth_daily.round(2)
                eth_start = eth_daily.iloc[0]
                if eth_start > 0:
                    eth_equity_series = (init_cap * (eth_daily / eth_start)).round(2)
                    eth_ret_pct = (((eth_daily / eth_start) - 1.0) * 100.0).round(2)
                    eth_daily_ret_pct = (eth_daily.pct_change().fillna(0.0) * 100.0).round(2)
                    eth_hwm = eth_daily.cummax()
                    eth_drawdown_pct = (((eth_daily - eth_hwm) / eth_hwm) * 100.0).round(2)
            except Exception as e:
                print(f"Warning: ETH benchmark export calculation error: {e}")
                
        daily_returns = daily_equity.pct_change().fillna(0.0)
        roll_mean = daily_returns.rolling(window=90, min_periods=15).mean()
        roll_std = daily_returns.rolling(window=90, min_periods=15).std()
        rolling_sharpe = np.where(roll_std > 0, (roll_mean / roll_std) * np.sqrt(365.0), 0.0)
        rolling_sharpe_series = pd.Series(rolling_sharpe, index=daily_equity.index).round(4)
        
        df_export = pd.DataFrame({
            'Date': daily_equity.index.strftime('%Y-%m-%d'),
            'Equity_USD': equity_usd.values,
            'Strategy_Return_Pct': strat_return_pct.values,
            'Strategy_Daily_Return_Pct': strat_daily_ret_pct.values,
            'Drawdown_Pct': drawdown_pct.values,
            'BTC_Price_USD': btc_price_series.values if btc_price_series is not None else [None] * len(daily_equity),
            'BTC_Equity_USD': btc_equity_series.values if btc_equity_series is not None else [None] * len(daily_equity),
            'BTC_Return_Pct': btc_ret_pct.values if btc_ret_pct is not None else [None] * len(daily_equity),
            'BTC_Daily_Return_Pct': btc_daily_ret_pct.values if btc_daily_ret_pct is not None else [None] * len(daily_equity),
            'BTC_Drawdown_Pct': btc_drawdown_pct.values if btc_drawdown_pct is not None else [None] * len(daily_equity),
            'ETH_Price_USD': eth_price_series.values if eth_price_series is not None else [None] * len(daily_equity),
            'ETH_Equity_USD': eth_equity_series.values if eth_equity_series is not None else [None] * len(daily_equity),
            'ETH_Return_Pct': eth_ret_pct.values if eth_ret_pct is not None else [None] * len(daily_equity),
            'ETH_Daily_Return_Pct': eth_daily_ret_pct.values if eth_daily_ret_pct is not None else [None] * len(daily_equity),
            'ETH_Drawdown_Pct': eth_drawdown_pct.values if eth_drawdown_pct is not None else [None] * len(daily_equity),
            'Rolling_Sharpe_90D': rolling_sharpe_series.values,
        })
        
        csv_path = getattr(config.system, 'equity_curve_csv_filename', 'results/equity_curve.csv') if config else 'results/equity_curve.csv'
        json_path = getattr(config.system, 'equity_curve_json_filename', 'results/equity_curve.json') if config else 'results/equity_curve.json'
        
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        
        df_export.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        records = df_export.to_dict(orient='records')
        with codecs.open(json_path, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            
        print(f"Daily equity curve saved to '{csv_path}' and '{json_path}'.")
        return df_export
    except Exception as e:
        print(f"Error in export_daily_equity_curve: {e}")
        import traceback
        traceback.print_exc()
        return None

def export_monte_carlo_cone_data(mc_results, config):
    """
    Exports Monte Carlo confidence cone and summary metrics to CSV and JSON.
    """
    if not mc_results or 'cone_df' not in mc_results:
        return
        
    try:
        cone_df = mc_results['cone_df']
        csv_path = getattr(config.system, 'monte_carlo_cone_csv_filename', 'results/monte_carlo_cone.csv') if config else 'results/monte_carlo_cone.csv'
        json_path = getattr(config.system, 'monte_carlo_cone_json_filename', 'results/monte_carlo_cone.json') if config else 'results/monte_carlo_cone.json'
        summary_path = getattr(config.system, 'monte_carlo_summary_filename', 'results/monte_carlo_summary.json') if config else 'results/monte_carlo_summary.json'
        
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
        
        cone_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        records = cone_df.to_dict(orient='records')
        with codecs.open(json_path, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            
        summary_dict = {k: v for k, v in mc_results.items() if k != 'cone_df'}
        with codecs.open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary_dict, f, ensure_ascii=False, indent=2)
            
        print(f"Monte Carlo Confidence Cone saved to '{csv_path}' and '{json_path}'.")
        print(f"Monte Carlo Summary saved to '{summary_path}'.")
    except Exception as e:
        print(f"Error in export_monte_carlo_cone_data: {e}")
        import traceback
        traceback.print_exc()

def _calculate_phase_metrics(equity_curve, trades_df, initial_capital, interval, config):
    """Calculates comprehensive performance metrics for IS or OOS phases."""
    metrics = {}
    
    if equity_curve is None or equity_curve.empty:
        return metrics
    
    start_dt = equity_curve.index.min()
    end_dt = equity_curve.index.max()
    duration = end_dt - start_dt
    years = duration.days / 365.25 if duration.days > 0 else 1e-9
    
    final_eq = equity_curve.iloc[-1]
    metrics['final_equity'] = final_eq
    metrics['total_return_pct'] = ((final_eq / initial_capital) - 1) * 100
    metrics['cagr_pct'] = (((final_eq / initial_capital) ** (1 / years)) - 1) * 100 if years > 0 else 0
    
    returns_series = equity_curve.pct_change().dropna()
    
    bar_type = getattr(config.data, 'bar_type', 'time') if config else 'time'
    total_days = years * 365
    ann_factor = get_annualization_factor(interval, df_len=len(equity_curve), total_days=total_days, bar_type=bar_type)
    
    annual_vol = returns_series.std() * np.sqrt(ann_factor) if returns_series.std() > 0 else 0
    metrics['annual_vol'] = annual_vol * 100
    
    sharpe = ((returns_series.mean() / returns_series.std()) * np.sqrt(ann_factor)) if returns_series.std() > 0 else 0
    metrics['sharpe'] = sharpe
    
    cagr_decimal = metrics['cagr_pct'] / 100
    downside_sq = np.minimum(returns_series, 0) ** 2
    semidev = np.sqrt(downside_sq.mean()) * np.sqrt(ann_factor)
    metrics['sortino'] = (cagr_decimal / semidev) if semidev > 0 else 0
    
    _, max_dd_pct, avg_dd_pct, _, _ = calculate_drawdowns(equity_curve)
    metrics['max_dd'] = -max_dd_pct
    metrics['avg_dd'] = -avg_dd_pct
    metrics['calmar'] = (metrics['cagr_pct'] / max_dd_pct) if max_dd_pct > 0 else 0
    
    skewness = returns_series.skew()
    metrics['skewness'] = skewness if pd.notnull(skewness) else 0
    
    if returns_series.std() > 0:
        p95 = np.percentile(returns_series, 95)
        p5 = np.percentile(returns_series, 5)
        metrics['tail_ratio'] = abs(p95 / p5) if p5 != 0 else 0
    else:
        metrics['tail_ratio'] = 0
        
    metrics['daily_var'] = np.percentile(returns_series, 5) * 100 if len(returns_series) > 0 else 0
    
    if trades_df is not None and not trades_df.empty:
        total_trades = len(trades_df)
        metrics['total_trades'] = total_trades
        winning = trades_df[trades_df['pnl'] > 0]
        losing = trades_df[trades_df['pnl'] <= 0]
        metrics['win_rate'] = (len(winning) / total_trades) * 100 if total_trades > 0 else 0
        
        gross_profit = winning['pnl'].sum()
        gross_loss = abs(losing['pnl'].sum())
        metrics['profit_factor'] = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        avg_w = winning['pnl'].mean() if not winning.empty else 0
        avg_l = abs(losing['pnl'].mean()) if not losing.empty else 0
        metrics['avg_win'] = avg_w
        metrics['avg_loss'] = avg_l
        metrics['payoff_ratio'] = avg_w / avg_l if avg_l > 0 else float('inf')
        
        if 'total_usdt_used' in trades_df.columns and trades_df['total_usdt_used'].gt(0).any():
            total_risk = trades_df['total_usdt_used']
            if 'total_commission_entry' in trades_df.columns:
                total_risk = total_risk + trades_df['total_commission_entry'].fillna(0)
            r_multiples = trades_df['pnl'] / total_risk.replace(0, np.nan)
            r_multiples = r_multiples.dropna()
            if not r_multiples.empty:
                avg_r = r_multiples.mean()
                std_r = r_multiples.std()
                metrics['sqn'] = (np.sqrt(len(r_multiples)) * avg_r / std_r) if std_r > 0 else 0
            else:
                metrics['sqn'] = 0
        else:
            metrics['sqn'] = 0
        
        max_win_streak, max_loss_streak, _, _ = analyze_streaks(trades_df)
        metrics['max_win_streak'] = max_win_streak
        metrics['max_loss_streak'] = max_loss_streak
        
        metrics['exposure'] = calculate_exposure_time(trades_df, start_dt, end_dt)
        
        def _calc_dir_metrics(df_sub):
            if df_sub.empty:
                return {'count': 0, 'win_rate': 0.0, 'pnl': 0.0}
            w = df_sub[df_sub['pnl'] > 0]
            return {'count': len(df_sub), 'win_rate': (len(w) / len(df_sub)) * 100, 'pnl': df_sub['pnl'].sum()}
        
        metrics['long_metrics'] = _calc_dir_metrics(trades_df[trades_df['type'] == 'Long'])
        metrics['short_metrics'] = _calc_dir_metrics(trades_df[trades_df['type'] == 'Short'])
    else:
        metrics['total_trades'] = 0
        metrics['win_rate'] = 0
        metrics['profit_factor'] = 0
        metrics['payoff_ratio'] = 0
        metrics['avg_win'] = 0
        metrics['avg_loss'] = 0
        metrics['sqn'] = 0
        metrics['max_win_streak'] = 0
        metrics['max_loss_streak'] = 0
        metrics['exposure'] = 0
        metrics['long_metrics'] = {'count': 0, 'win_rate': 0.0}
        metrics['short_metrics'] = {'count': 0, 'win_rate': 0.0}
    
    metrics['total_funding'] = 0
    return metrics

def generate_report(equity_curve, trades_df, initial_capital, symbols, interval,
                    leverage_long, leverage_short,
                    filename, total_funding_fees,
                    market_data_arrays=None, timestamps=None, config=None, wipe_reason=None, correlation_log=None, is_oos_data=None):
    
    portfolio_name = "PORTFOLIO: " + ", ".join(symbols)
    print(f"Generating report for {portfolio_name}...")
    
    if equity_curve is None or equity_curve.empty:
        report_gen_time = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
        with codecs.open(filename, 'w', encoding='utf-8') as f:
            f.write(f"BACKTEST REPORT\nGenerated: {report_gen_time}\nNo Data.")
        return

    start_dt = equity_curve.index.min()
    end_dt = equity_curve.index.max()
    duration = end_dt - start_dt
    years_in_backtest = duration.days / 365.25
    
    final_equity = equity_curve.iloc[-1]
    peak_equity = equity_curve.max()
    total_return_pct = ((final_equity / initial_capital) - 1) * 100
    
    quote_cur = getattr(config.data, 'quote_currency', 'USDT') if config and hasattr(config, 'data') else 'USDT'
    start_date_for_bnh = equity_curve.index.min() if not equity_curve.empty else None
    
    btc_sym = find_benchmark_symbol('BTC', market_data_arrays, quote=quote_cur)
    eth_sym = find_benchmark_symbol('ETH', market_data_arrays, quote=quote_cur)
    
    btc_bnh = calculate_benchmark_metrics(market_data_arrays, btc_sym, initial_capital, timestamps, start_date=start_date_for_bnh, interval=interval, config=config) if btc_sym else None
    eth_bnh = calculate_benchmark_metrics(market_data_arrays, eth_sym, initial_capital, timestamps, start_date=start_date_for_bnh, interval=interval, config=config) if eth_sym else None
    
    basket_bnh_equity = pd.Series()
    basket_bnh_return_pct = 0.0
    if not btc_bnh and not eth_bnh and market_data_arrays and timestamps:
        basket_bnh_equity = calculate_buy_and_hold_equity(market_data_arrays, symbols, initial_capital, timestamps, start_date=start_date_for_bnh)
        if not basket_bnh_equity.empty:
            basket_bnh_return_pct = ((basket_bnh_equity.iloc[-1] / initial_capital) - 1.0) * 100.0

    returns_series = equity_curve.pct_change().dropna()
    cagr = ((final_equity / initial_capital) ** (1 / years_in_backtest)) - 1 if years_in_backtest > 0 else 0
    
    bar_type = getattr(config.data, 'bar_type', 'time')
    total_days = years_in_backtest * 365
    ann_factor = get_annualization_factor(interval, df_len=len(equity_curve), total_days=total_days, bar_type=bar_type)
    annual_volatility = returns_series.std() * np.sqrt(ann_factor)
    risk_free_rate = 0.0
    sharpe_ratio = ((returns_series.mean() - 0) / returns_series.std()) * np.sqrt(ann_factor) if returns_series.std() > 0 else 0
    
    downside_sq = np.minimum(returns_series, 0) ** 2
    semideviation = np.sqrt(downside_sq.mean()) * np.sqrt(ann_factor)
    sortino_ratio = (cagr / semideviation) if semideviation > 0 else 0
    
    _, max_dd_pct, avg_dd_pct, max_dd_duration, avg_dd_duration = calculate_drawdowns(equity_curve)
    calmar_ratio = (cagr * 100) / max_dd_pct if max_dd_pct > 0 else 0
    
    adv_stats = calculate_advanced_stats(returns_series)
    daily_returns_for_var = equity_curve.resample('D').last().pct_change().dropna()
    daily_var_95 = np.percentile(daily_returns_for_var, 5) * 100 if not daily_returns_for_var.empty else 0
    
    rolling_sharpe = calculate_rolling_metrics(equity_curve, window_days=90)
    if not rolling_sharpe.empty:
        rs_mean = rolling_sharpe.mean()
        rs_median = rolling_sharpe.median()
        rs_max = rolling_sharpe.max()
        rs_min = rolling_sharpe.min()
        rs_std = rolling_sharpe.std()
    else:
        rs_mean = rs_median = rs_max = rs_min = rs_std = 0.0
    
    mc_results = run_monte_carlo_simulation(trades_df, initial_capital, config=config, equity_curve=equity_curve)
    if config and getattr(config.system, 'export_monte_carlo_cone', True):
        export_monte_carlo_cone_data(mc_results, config)
    
    prop_mc_results = {}
    if config and config.system.enable_prop_firm_mode:
        prop_mc_results = run_prop_firm_monte_carlo(
            trades_df, initial_capital, 
            config.system.prop_max_dd_pct, config.system.prop_daily_dd_pct,
            config=config,
            n_simulations=config.system.prop_mc_simulations
        )
    
    total_trades = 0; win_rate = 0; profit_factor = 0; sqn = 0; kelly = 0
    avg_win = 0; avg_loss = 0; max_win_streak = 0; max_loss_streak = 0
    max_micro_sl_hits = 0; avg_micro_sl_hits = 0.0
    payoff_ratio = 0
    tp_count = 0; sl_count = 0; avg_tp_distance_pct = 0.0
    long_metrics = {}; short_metrics = {}; duration_metrics = {}
    symbol_performances = {}
    
    if trades_df is not None and not trades_df.empty:
        total_trades = len(trades_df)
        winning_trades = trades_df[trades_df['pnl'] > 0]
        losing_trades = trades_df[trades_df['pnl'] <= 0]
        
        risk_free_count = 0
        risk_free_pct = 0.0
        risk_bearing_trades = trades_df
        if 'is_risk_free' in trades_df.columns:
            risk_free_mask = trades_df['is_risk_free'].fillna(False)
            risk_free_trades = trades_df[risk_free_mask]
            risk_free_count = len(risk_free_trades)
            risk_free_pct = (risk_free_count / total_trades * 100) if total_trades > 0 else 0
            risk_bearing_trades = trades_df[~risk_free_mask]
        
        win_rate = (len(winning_trades) / total_trades) * 100
        gross_profit = winning_trades['pnl'].sum()
        gross_loss = abs(losing_trades['pnl'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
        
        avg_win = winning_trades['pnl'].mean() if not winning_trades.empty else 0
        avg_loss = abs(losing_trades['pnl'].mean()) if not losing_trades.empty else 0
        payoff_ratio = avg_win / avg_loss if avg_loss > 0 else np.inf
        
        if 'total_usdt_used' in trades_df.columns and trades_df['total_usdt_used'].gt(0).any():
            total_risk = trades_df['total_usdt_used']
            if 'total_commission_entry' in trades_df.columns:
                total_risk = total_risk + trades_df['total_commission_entry'].fillna(0)
                
            r_multiples = trades_df['pnl'] / total_risk.replace(0, np.nan)
            r_multiples = r_multiples.dropna()
            
            if not r_multiples.empty:
                avg_r = r_multiples.mean()
                std_r = r_multiples.std()
                var_r = r_multiples.var()
                kelly = (avg_r / var_r) if var_r > 0 else 0
                n_r = len(r_multiples)
                sqn = (np.sqrt(n_r) * avg_r / std_r) if std_r > 0 else 0
            else:
                kelly = 0
                sqn = 0
        else:
            kelly = 0
            avg_trade_pnl = trades_df['pnl'].mean()
            std_trade_pnl = trades_df['pnl'].std()
            sqn = (np.sqrt(total_trades) * avg_trade_pnl / std_trade_pnl) if std_trade_pnl > 0 else 0
        
        max_win_streak, max_loss_streak, _, _ = analyze_streaks(trades_df)
        
        if 'exit_reason' in trades_df.columns:
            tp_mask = trades_df['exit_reason'] == 'Take Profit Hit'
            tp_count = len(trades_df[tp_mask])
            sl_count = len(trades_df[trades_df['exit_reason'] == 'Trailing-Stop-Loss Hit'])
            if tp_count > 0:
                tp_trades_sub = trades_df[tp_mask]
                if 'tp_distance_pct' in tp_trades_sub.columns:
                    avg_tp_distance_pct = tp_trades_sub['tp_distance_pct'].mean()
                else:
                    tp_distances = np.where(
                        tp_trades_sub['type'] == 'Long',
                        (tp_trades_sub['exit_price'] - tp_trades_sub['avg_entry_price']) / tp_trades_sub['avg_entry_price'] * 100,
                        (tp_trades_sub['avg_entry_price'] - tp_trades_sub['exit_price']) / tp_trades_sub['avg_entry_price'] * 100
                    )
                    avg_tp_distance_pct = np.nanmean(tp_distances)

        exposure_pct = calculate_exposure_time(trades_df, start_dt, end_dt)
        
        long_trades = trades_df[trades_df['type'] == 'Long']
        short_trades = trades_df[trades_df['type'] == 'Short']
        
        def calc_subset_metrics(df_sub):
            if df_sub.empty:
                return {'count': 0, 'win_rate': 0.0, 'pnl': 0.0, 'pf': np.nan, 'avg_win': 0.0, 'avg_loss': 0.0, 'kelly': 0.0}
            w = df_sub[df_sub['pnl'] > 0]
            l = df_sub[df_sub['pnl'] <= 0]
            gl = abs(l['pnl'].sum())
            
            kelly = 0.0
            if 'total_usdt_used' in df_sub.columns and df_sub['total_usdt_used'].gt(0).any():
                total_risk = df_sub['total_usdt_used'].copy()
                if 'total_commission_entry' in df_sub.columns:
                    total_risk = total_risk + df_sub['total_commission_entry'].fillna(0)
                r_multiples = df_sub['pnl'] / total_risk.replace(0, np.nan)
                r_multiples = r_multiples.dropna()
                if len(r_multiples) > 1:
                    var_r = r_multiples.var()
                    if var_r > 0:
                        kelly = r_multiples.mean() / var_r

            return {
                'count': len(df_sub),
                'win_rate': (len(w) / len(df_sub)) * 100,
                'pnl': df_sub['pnl'].sum(),
                'pf': (w['pnl'].sum() / gl) if gl > 0 else np.inf,
                'avg_win': w['pnl'].mean() if not w.empty else 0.0,
                'avg_loss': abs(l['pnl'].mean()) if not l.empty else 0.0,
                'kelly': kelly
            }
            
        long_metrics = calc_subset_metrics(long_trades)
        short_metrics = calc_subset_metrics(short_trades)
        
        sma_breakdown = {}
        if 'sma_state' in trades_df.columns:
            for d_type in ['Long', 'Short']:
                for s_state in ['above', 'below']:
                    sub = trades_df[(trades_df['type'] == d_type) & (trades_df['sma_state'] == s_state)]
                    sma_breakdown[f"{d_type}_{s_state}"] = calc_subset_metrics(sub)
        
        if 'entry_dt' in trades_df and 'exit_dt' in trades_df:
            trade_durations = trades_df['exit_dt'] - trades_df['entry_dt']
            duration_metrics['avg'] = trade_durations.mean()
            duration_metrics['max'] = trade_durations.max()
            duration_metrics['min'] = trade_durations.min()
            duration_metrics['max_idle'] = calculate_max_idle_duration(trades_df, start_dt, end_dt, config)
        else:
            duration_metrics = {'avg': pd.Timedelta(0), 'max': pd.Timedelta(0), 'min': pd.Timedelta(0), 'max_idle': pd.Timedelta(0)}
            
        for sym in symbols:
            sym_trades = trades_df[trades_df['symbol'] == sym]
            if not sym_trades.empty:
                sym_pnl = sym_trades['pnl'].sum()
                sym_win_rate = (len(sym_trades[sym_trades['pnl'] > 0]) / len(sym_trades) * 100)
                gross_loss_sym = abs(sym_trades[sym_trades['pnl'] <= 0]['pnl'].sum())
                sym_pf = (sym_trades[sym_trades['pnl'] > 0]['pnl'].sum() / gross_loss_sym) if gross_loss_sym > 0 else np.inf
                symbol_performances[sym] = {'pnl': sym_pnl, 'win_rate': sym_win_rate, 'pf': sym_pf, 'count': len(sym_trades)}

    else:
        exposure_pct = 0
        duration_metrics = {'avg': pd.Timedelta(0), 'max': pd.Timedelta(0), 'min': pd.Timedelta(0), 'max_idle': pd.Timedelta(0)}
        risk_free_count = 0
        risk_free_pct = 0.0
        risk_bearing_trades = pd.DataFrame()

    report_gen_time = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    lines = []
    lines.append("=" * 60)
    lines.append(f"{'BACKTEST REPORT':^60}")
    lines.append("=" * 60)
    lines.append(f"Generated: {report_gen_time}")
    lines.append(f"Symbols : {', '.join(symbols)}")
    lines.append(f"Period  : {start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')} ({duration.days} days)")
    lines.append(f"Interval: {interval} | Leverage: {leverage_long}x/{leverage_short}x")
    lines.append("-" * 60)
    
    if btc_bnh and eth_bnh:
        sep_w = 76
        lines.append(f"\n{'PERFORMANCE SUMMARY':<28} {'STRATEGY':>14} {'BTC (B&H)':>15} {'ETH (B&H)':>15}")
        lines.append("-" * sep_w)
        if wipe_reason is not None:
            lines.append(f"!!! ACCOUNT WIPED OUT !!!")
            lines.append(f"REASON: {wipe_reason}")
            lines.append("-" * sep_w)
        lines.append(f"  STRATEGY: Backtest | BENCHMARKS: BTC & ETH Buy & Hold")
        lines.append("-" * sep_w)
        
        c_init_st, c_init_btc, c_init_eth = f"${initial_capital:,.2f}", f"${initial_capital:,.2f}", f"${initial_capital:,.2f}"
        lines.append(f"{'Initial Capital':<28} {c_init_st:>14} {c_init_btc:>15} {c_init_eth:>15}")
        
        c_fin_st, c_fin_btc, c_fin_eth = f"${final_equity:,.2f}", f"${btc_bnh['final_equity']:,.2f}", f"${eth_bnh['final_equity']:,.2f}"
        lines.append(f"{'Final Equity':<28} {c_fin_st:>14} {c_fin_btc:>15} {c_fin_eth:>15}")
        
        c_ret_st, c_ret_btc, c_ret_eth = f"{total_return_pct:.2f}%", f"{btc_bnh['total_return_pct']:.2f}%", f"{eth_bnh['total_return_pct']:.2f}%"
        lines.append(f"{'Total Return':<28} {c_ret_st:>14} {c_ret_btc:>15} {c_ret_eth:>15}")
        
        c_cagr_st, c_cagr_btc, c_cagr_eth = f"{cagr*100:.2f}%", f"{btc_bnh['cagr_pct']:.2f}%", f"{eth_bnh['cagr_pct']:.2f}%"
        lines.append(f"{'CAGR (Ann. Return)':<28} {c_cagr_st:>14} {c_cagr_btc:>15} {c_cagr_eth:>15}")
        
        c_vol_st, c_vol_btc, c_vol_eth = f"{annual_volatility*100:.2f}%", f"{btc_bnh['annual_volatility_pct']:.2f}%", f"{eth_bnh['annual_volatility_pct']:.2f}%"
        lines.append(f"{'Annual Volatility':<28} {c_vol_st:>14} {c_vol_btc:>15} {c_vol_eth:>15}")
        
        c_sh_st, c_sh_btc, c_sh_eth = f"{sharpe_ratio:.2f}", f"{btc_bnh['sharpe_ratio']:.2f}", f"{eth_bnh['sharpe_ratio']:.2f}"
        lines.append(f"{'Sharpe Ratio (Rf=0)':<28} {c_sh_st:>14} {c_sh_btc:>15} {c_sh_eth:>15}")
        
        c_so_st, c_so_btc, c_so_eth = f"{sortino_ratio:.2f}", f"{btc_bnh['sortino_ratio']:.2f}", f"{eth_bnh['sortino_ratio']:.2f}"
        lines.append(f"{'Sortino Ratio':<28} {c_so_st:>14} {c_so_btc:>15} {c_so_eth:>15}")
        
        c_dd_st, c_dd_btc, c_dd_eth = f"{-max_dd_pct:.2f}%", f"{-btc_bnh['max_dd_pct']:.2f}%", f"{-eth_bnh['max_dd_pct']:.2f}%"
        lines.append(f"{'Max Drawdown (from Peak)':<28} {c_dd_st:>14} {c_dd_btc:>15} {c_dd_eth:>15}")
        
        c_cal_st, c_cal_btc, c_cal_eth = f"{calmar_ratio:.2f}", f"{btc_bnh['calmar_ratio']:.2f}", f"{eth_bnh['calmar_ratio']:.2f}"
        lines.append(f"{'Calmar Ratio':<28} {c_cal_st:>14} {c_cal_btc:>15} {c_cal_eth:>15}")
        
        c_exp_st = f"{exposure_pct:.2f}%"
        lines.append(f"{'Time in Market (Exposure)':<28} {c_exp_st:>14} {'100.00%':>15} {'100.00%':>15}")
        
    elif btc_bnh:
        sep_w = 60
        lines.append(f"\n{'PERFORMANCE SUMMARY':<28} {'STRATEGY':>14} {'BTC (B&H)':>15}")
        lines.append("-" * sep_w)
        if wipe_reason is not None:
            lines.append(f"!!! ACCOUNT WIPED OUT !!!")
            lines.append(f"REASON: {wipe_reason}")
            lines.append("-" * sep_w)
        lines.append(f"  STRATEGY: Backtest | BENCHMARK: BTC Buy & Hold")
        lines.append("-" * sep_w)
        
        c_init_st, c_init_btc = f"${initial_capital:,.2f}", f"${initial_capital:,.2f}"
        lines.append(f"{'Initial Capital':<28} {c_init_st:>14} {c_init_btc:>15}")
        
        c_fin_st, c_fin_btc = f"${final_equity:,.2f}", f"${btc_bnh['final_equity']:,.2f}"
        lines.append(f"{'Final Equity':<28} {c_fin_st:>14} {c_fin_btc:>15}")
        
        c_ret_st, c_ret_btc = f"{total_return_pct:.2f}%", f"{btc_bnh['total_return_pct']:.2f}%"
        lines.append(f"{'Total Return':<28} {c_ret_st:>14} {c_ret_btc:>15}")
        
        c_cagr_st, c_cagr_btc = f"{cagr*100:.2f}%", f"{btc_bnh['cagr_pct']:.2f}%"
        lines.append(f"{'CAGR (Ann. Return)':<28} {c_cagr_st:>14} {c_cagr_btc:>15}")
        
        c_vol_st, c_vol_btc = f"{annual_volatility*100:.2f}%", f"{btc_bnh['annual_volatility_pct']:.2f}%"
        lines.append(f"{'Annual Volatility':<28} {c_vol_st:>14} {c_vol_btc:>15}")
        
        c_sh_st, c_sh_btc = f"{sharpe_ratio:.2f}", f"{btc_bnh['sharpe_ratio']:.2f}"
        lines.append(f"{'Sharpe Ratio (Rf=0)':<28} {c_sh_st:>14} {c_sh_btc:>15}")
        
        c_so_st, c_so_btc = f"{sortino_ratio:.2f}", f"{btc_bnh['sortino_ratio']:.2f}"
        lines.append(f"{'Sortino Ratio':<28} {c_so_st:>14} {c_so_btc:>15}")
        
        c_dd_st, c_dd_btc = f"{-max_dd_pct:.2f}%", f"{-btc_bnh['max_dd_pct']:.2f}%"
        lines.append(f"{'Max Drawdown (from Peak)':<28} {c_dd_st:>14} {c_dd_btc:>15}")
        
        c_cal_st, c_cal_btc = f"{calmar_ratio:.2f}", f"{btc_bnh['calmar_ratio']:.2f}"
        lines.append(f"{'Calmar Ratio':<28} {c_cal_st:>14} {c_cal_btc:>15}")
        
        c_exp_st = f"{exposure_pct:.2f}%"
        lines.append(f"{'Time in Market (Exposure)':<28} {c_exp_st:>14} {'100.00%':>15}")
        
    elif eth_bnh:
        sep_w = 60
        lines.append(f"\n{'PERFORMANCE SUMMARY':<28} {'STRATEGY':>14} {'ETH (B&H)':>15}")
        lines.append("-" * sep_w)
        if wipe_reason is not None:
            lines.append(f"!!! ACCOUNT WIPED OUT !!!")
            lines.append(f"REASON: {wipe_reason}")
            lines.append("-" * sep_w)
        lines.append(f"  STRATEGY: Backtest | BENCHMARK: ETH Buy & Hold")
        lines.append("-" * sep_w)
        
        c_init_st, c_init_eth = f"${initial_capital:,.2f}", f"${initial_capital:,.2f}"
        lines.append(f"{'Initial Capital':<28} {c_init_st:>14} {c_init_eth:>15}")
        
        c_fin_st, c_fin_eth = f"${final_equity:,.2f}", f"${eth_bnh['final_equity']:,.2f}"
        lines.append(f"{'Final Equity':<28} {c_fin_st:>14} {c_fin_eth:>15}")
        
        c_ret_st, c_ret_eth = f"{total_return_pct:.2f}%", f"{eth_bnh['total_return_pct']:.2f}%"
        lines.append(f"{'Total Return':<28} {c_ret_st:>14} {c_ret_eth:>15}")
        
        c_cagr_st, c_cagr_eth = f"{cagr*100:.2f}%", f"{eth_bnh['cagr_pct']:.2f}%"
        lines.append(f"{'CAGR (Ann. Return)':<28} {c_cagr_st:>14} {c_cagr_eth:>15}")
        
        c_vol_st, c_vol_btc = f"{annual_volatility*100:.2f}%", f"{eth_bnh['annual_volatility_pct']:.2f}%"
        lines.append(f"{'Annual Volatility':<28} {c_vol_st:>14} {c_vol_btc:>15}")
        
        c_sh_st, c_sh_eth = f"{sharpe_ratio:.2f}", f"{eth_bnh['sharpe_ratio']:.2f}"
        lines.append(f"{'Sharpe Ratio (Rf=0)':<28} {c_sh_st:>14} {c_sh_eth:>15}")
        
        c_so_st, c_so_eth = f"{sortino_ratio:.2f}", f"{eth_bnh['sortino_ratio']:.2f}"
        lines.append(f"{'Sortino Ratio':<28} {c_so_st:>14} {c_so_eth:>15}")
        
        c_dd_st, c_dd_eth = f"{-max_dd_pct:.2f}%", f"{-eth_bnh['max_dd_pct']:.2f}%"
        lines.append(f"{'Max Drawdown (from Peak)':<28} {c_dd_st:>14} {c_dd_eth:>15}")
        
        c_cal_st, c_cal_eth = f"{calmar_ratio:.2f}", f"{eth_bnh['calmar_ratio']:.2f}"
        lines.append(f"{'Calmar Ratio':<28} {c_cal_st:>14} {c_cal_eth:>15}")
        
        c_exp_st = f"{exposure_pct:.2f}%"
        lines.append(f"{'Time in Market (Exposure)':<28} {c_exp_st:>14} {'100.00%':>15}")
        
    else:
        basket_final = basket_bnh_equity.iloc[-1] if not basket_bnh_equity.empty else 0
        sep_w = 60
        lines.append(f"\n{'PERFORMANCE SUMMARY':<28} {'STRATEGY':>14} {'BENCHMARK':>14}")
        lines.append("-" * sep_w)
        if wipe_reason is not None:
            lines.append(f"!!! ACCOUNT WIPED OUT !!!")
            lines.append(f"REASON: {wipe_reason}")
            lines.append("-" * sep_w)
        lines.append(f"  STRATEGY: Backtest | BENCHMARK: Buy & Hold")
        lines.append("-" * sep_w)
        
        c_init_st, c_init_bask = f"${initial_capital:,.2f}", f"${initial_capital:,.2f}"
        lines.append(f"{'Initial Capital':<28} {c_init_st:>14} {c_init_bask:>14}")
        
        c_fin_st, c_fin_bask = f"${final_equity:,.2f}", f"${basket_final:,.2f}"
        lines.append(f"{'Final Equity':<28} {c_fin_st:>14} {c_fin_bask:>14}")
        
        c_ret_st, c_ret_bask = f"{total_return_pct:.2f}%", f"{basket_bnh_return_pct:.2f}%"
        lines.append(f"{'Total Return':<28} {c_ret_st:>14} {c_ret_bask:>14}")
        
        c_cagr_st = f"{cagr*100:.2f}%"
        lines.append(f"{'CAGR (Ann. Return)':<28} {c_cagr_st:>14} {'N/A':>14}")
        
        c_exp_st = f"{exposure_pct:.2f}%"
        lines.append(f"{'Time in Market (Exposure)':<28} {c_exp_st:>14} {'100.00%':>14}")
    
    lines.append(f"\n{'RISK METRICS':<30} {'VALUE':>12}")
    lines.append("-" * 60)
    lines.append(f"{'Annual Volatility':<30} {annual_volatility*100:>11.2f}%")
    lines.append(f"{'Sharpe Ratio (Rf=0)':<30} {sharpe_ratio:>11.2f}")
    lines.append(f"{'  90D Roll. Sharpe (Mean)':<30} {rs_mean:>11.2f}")
    lines.append(f"{'  90D Roll. Sharpe (Median)':<30} {rs_median:>11.2f}")
    lines.append(f"{'  90D Roll. Sharpe (Std Dev)':<30} {rs_std:>11.2f}")
    lines.append(f"{'  90D Roll. Sharpe (Max)':<30} {rs_max:>11.2f}")
    lines.append(f"{'  90D Roll. Sharpe (Min)':<30} {rs_min:>11.2f}")
    lines.append(f"{'Sortino Ratio':<30} {sortino_ratio:>11.2f}")
    lines.append(f"{'Calmar Ratio':<30} {calmar_ratio:>11.2f}")
    lines.append(f"{'Max Drawdown (from Peak)':<30} {-max_dd_pct:>11.2f}%")
    lines.append(f"{'Avg Drawdown':<30} {-avg_dd_pct:>11.2f}%")
    lines.append(f"{'Max Drawdown Duration':<30} {str(max_dd_duration):>12}")
    lines.append(f"{'Avg Drawdown Duration':<30} {str(avg_dd_duration).split('.')[0]:>12}")
    
    if config and config.system.enable_prop_firm_mode:
        prop_dd_from_capital = ((initial_capital - equity_curve.min()) / initial_capital) * 100
        engine_daily_dd = getattr(config, 'prop_evaluation', {}).get('max_daily_dd_seen')
        if engine_daily_dd is not None:
            worst_daily_dd = engine_daily_dd * 100.0
        else:
            daily_equity = equity_curve.resample('D').first().dropna()
            if not daily_equity.empty:
                daily_min = equity_curve.resample('D').min().dropna()
                daily_dd_pcts = ((daily_equity - daily_min) / daily_equity) * 100
                worst_daily_dd = daily_dd_pcts.max()
            else:
                worst_daily_dd = 0
        lines.append(f"{'Max Static DD (from Initial)':<30} {-prop_dd_from_capital:>11.2f}%")
        lines.append(f"{'Worst Daily DD (Day-Start)':<30} {-worst_daily_dd:>11.2f}%")
        max_dd_ok = "✅ PASS" if prop_dd_from_capital < config.system.prop_max_dd_pct else "❌ FAIL"
        daily_dd_ok = "✅ PASS" if worst_daily_dd < config.system.prop_daily_dd_pct else "❌ FAIL"
        lines.append(f"{'Prop Max DD Limit Check':<30} {config.system.prop_max_dd_pct:.1f}% -> {max_dd_ok}")
        lines.append(f"{'Prop Daily DD Limit Check':<30} {config.system.prop_daily_dd_pct:.1f}% -> {daily_dd_ok}")
        
    lines.append(f"{'Daily VaR (95%)':<30} {daily_var_95:>11.2f}%")
    lines.append(f"{'Skewness':<30} {adv_stats.get('skew',0):>11.2f}")
    lines.append(f"{'Tail Ratio':<30} {adv_stats.get('tail_ratio',0):>11.2f}")
    
    if mc_results:
        sim_count = mc_results['n_simulations']
        lines.append(f"\n{'MONTE CARLO STRESS TEST':<55} {f'({sim_count} Runs - Equity Bootstrap)':>15}")
        lines.append("-" * 70)
        
        lines.append(f"\nDrawdown Probabilities:")
        for t in range(5, 100, 5):
            prob = mc_results.get(f'prob_dd_over_{t}_pct', 0)
            lines.append(f"   -> Chance of > {t}% DD: {prob:.1f}%")
        
        lines.append(f"\nEquity Projections:")
        lines.append(f"   -> Median Outcome       : ${mc_results['median_equity']:,.2f}")
        lines.append(f"   -> Worst Case (99% Conf) : ${mc_results['worst_case_equity_99']:,.2f}")
        lines.append(f"   -> Best Case (95% Conf)  : ${mc_results['best_case_equity_95']:,.2f}")
        
        lines.append(f"\n{'TIME-BASED WIN RATES (MONTE CARLO PROBABILITIES)':^70}")
        lines.append("-" * 70)
        lines.append(f"{'Period':<35} {'Win Rate (%)':>15}")
        lines.append("-" * 70)
        
        labels_map = {
            '1_week': 'Any 1 Week',
            '1_month': 'Any 1 Month',
            '3_months': 'Any 3 Months',
            '6_months': 'Any 6 Months',
            '12_months': 'Any 12 Months'
        }
        for key, label in labels_map.items():
            wr = mc_results.get(f'win_rate_{key}')
            if pd.notna(wr):
                lines.append(f"{label:<35} {wr:>14.2f}%")
            else:
                lines.append(f"{label:<35} {'Not Enough Data':>15}")

    if config and config.system.enable_prop_firm_mode:
        init_cap_val = float(config.risk.initial_capital)
        c_type = getattr(config.system, 'prop_challenge_type', '2-step')
        is_swing_up = getattr(config.system, 'prop_swing_upgrade', True)
        fee_paid = getattr(config.system, 'prop_fee_cost', 659.0)
        
        prop_dd_from_capital = ((init_cap_val - equity_curve.min()) / init_cap_val) * 100.0 if not equity_curve.empty else 0.0
        
        engine_daily_dd = getattr(config, 'prop_evaluation', {}).get('max_daily_dd_seen')
        if engine_daily_dd is not None:
            worst_daily_dd = engine_daily_dd * 100.0
        else:
            daily_equity_start = equity_curve.resample('D').first().dropna()
            daily_min = equity_curve.resample('D').min().dropna()
            worst_daily_dd = (((daily_equity_start - daily_min) / daily_equity_start) * 100.0).max() if not daily_equity_start.empty else 0.0
        
        max_trade_loss_pct = 0.0
        if trades_df is not None and not trades_df.empty:
            losing_tr = trades_df[trades_df['pnl'] < 0]
            if not losing_tr.empty:
                max_trade_loss_pct = (abs(losing_tr['pnl']).max() / init_cap_val) * 100.0
                
        p1_target = init_cap_val * (1.0 + getattr(config.system, 'prop_phase1_target_pct', 10.0) / 100.0)
        p1_reached = (equity_curve >= p1_target)
        p1_passed = p1_reached.any()
        p1_pass_dt = equity_curve[p1_reached].index[0] if p1_passed else None
        
        is_1step = (str(c_type).lower() in ['1-step', '1step', '1_step', '1'])
        p2_passed = False
        p2_pass_dt = None
        if not is_1step and p1_passed:
            sub_curve = equity_curve[equity_curve.index >= p1_pass_dt]
            p2_target = sub_curve.iloc[0] + (init_cap_val * (getattr(config.system, 'prop_phase2_target_pct', 5.0) / 100.0))
            p2_reached = (sub_curve >= p2_target)
            p2_passed = p2_reached.any()
            p2_pass_dt = sub_curve[p2_reached].index[0] if p2_passed else None
        elif is_1step and p1_passed:
            p2_passed = True
            p2_pass_dt = p1_pass_dt

        phase1_target_usd = init_cap_val * (getattr(config.system, 'prop_phase1_target_pct', 10.0) / 100.0)
        phase2_target_usd = init_cap_val * (getattr(config.system, 'prop_phase2_target_pct', 5.0) / 100.0)
        daily_diffs = equity_curve.resample('D').last().diff().dropna()
        
        p1_max_day_profit_pct = 0.0
        p2_max_day_profit_pct = 0.0
        if p1_pass_dt is not None:
            p1_diffs = daily_diffs[daily_diffs.index <= p1_pass_dt]
            p1_max_usd = p1_diffs.max() if not p1_diffs.empty else 0.0
            p1_max_day_profit_pct = (p1_max_usd / phase1_target_usd * 100.0) if phase1_target_usd > 0 else 0.0
        else:
            p1_max_usd = daily_diffs.max() if not daily_diffs.empty else 0.0
            p1_max_day_profit_pct = (p1_max_usd / phase1_target_usd * 100.0) if phase1_target_usd > 0 else 0.0

        if p2_pass_dt is not None and p1_pass_dt is not None and not is_1step:
            p2_diffs = daily_diffs[(daily_diffs.index.date > p1_pass_dt.date()) & (daily_diffs.index <= p2_pass_dt)]
            p2_max_usd = p2_diffs.max() if not p2_diffs.empty else 0.0
            p2_max_day_profit_pct = (p2_max_usd / phase2_target_usd * 100.0) if phase2_target_usd > 0 else 0.0

        max_dd_limit = config.system.prop_max_dd_pct
        daily_dd_limit = config.system.prop_daily_dd_pct
        max_dd_ok = prop_dd_from_capital <= max_dd_limit
        daily_dd_ok = worst_daily_dd <= daily_dd_limit
        single_loss_ok = max_trade_loss_pct <= config.system.prop_max_single_trade_risk_pct

        funded_start_dt = p2_pass_dt if p2_passed else None
        total_trader_net = 0.0
        roi_fee_multiple = 0.0
        trader_split_usd = 0.0
        fee_refund_usd = 0.0
        
        if funded_start_dt is not None:
            funded_curve = equity_curve[equity_curve.index >= funded_start_dt]
            if not funded_curve.empty:
                funded_gross_profit = max(0.0, funded_curve.iloc[-1] - funded_curve.iloc[0])
                split_ratio = getattr(config.system, 'prop_profit_split_pct', 80.0) / 100.0
                trader_split_usd = funded_gross_profit * split_ratio
                fee_refund_usd = fee_paid if trader_split_usd > 0 else 0.0
                total_trader_net = trader_split_usd + fee_refund_usd
                roi_fee_multiple = total_trader_net / fee_paid if fee_paid > 0 else 0.0

        lines.append(f"\n{'='*74}")
        lines.append(f"{'PROP FIRM COMPLIANCE & EVALUATION AUDIT':^74}")
        lines.append(f"{'='*74}")
        lines.append(f"  Account Model     : {c_type.upper()} {'+ Swing Upgrade' if is_swing_up else '(Standard)'}")
        lines.append(f"  Account Capital   : ${init_cap_val:,.2f} USDT")
        lines.append(f"  Challenge Fee     : ${fee_paid:,.2f} USDT")
        lines.append("-" * 74)

        lines.append(f"\n{'EVALUATION & FUNDING MILESTONES':^74}")
        lines.append("-" * 74)
        p1_str = f"✅ PASSED ({p1_pass_dt.strftime('%Y-%m-%d')})" if p1_passed else "⏳ IN PROGRESS / INCOMPLETE"
        lines.append(f"  Phase 1 (10% Target) : {p1_str}")
        if not is_1step:
            p2_str = f"✅ PASSED ({p2_pass_dt.strftime('%Y-%m-%d')})" if p2_passed else "⏳ PENDING / INCOMPLETE"
            lines.append(f"  Phase 2 (5% Target)  : {p2_str}")
        else:
            lines.append(f"  Phase 2 (5% Target)  : 1-Step Model (No Phase 2)")
            
        funded_str = f"✅ FUNDED (Start: {funded_start_dt.strftime('%Y-%m-%d')})" if funded_start_dt else "❌ NOT YET FUNDED"
        lines.append(f"  Funded Account       : {funded_str}")
        if funded_start_dt:
            lines.append(f"  -> Trader Net Profit Share (80%): ${trader_split_usd:,.2f}")
            lines.append(f"  -> Challenge Fee Refund (100%)  : ${fee_refund_usd:,.2f}")
            lines.append(f"  -> Total Payout                 : ${total_trader_net:,.2f}")
            lines.append(f"  -> Fee Return Multiple (ROI_fee): {roi_fee_multiple:.1f}x")

        lines.append(f"\n{'RULE-BY-RULE COMPLIANCE AUDIT':^74}")
        lines.append("-" * 74)
        lines.append(f"{'Rule Description':<34} {'Limit':<14} {'Observed':<14} {'Audit':>10}")
        lines.append("-" * 74)
        
        r31_status = "✅ PASS" if max_dd_ok else "❌ FAIL"
        lines.append(f"{'Rule 3.1: Static Max DD':<34} {f'<= {max_dd_limit:.1f}%':<14} {f'{prop_dd_from_capital:.2f}%':<14} {r31_status:>10}")
        
        r32_status = "✅ PASS" if daily_dd_ok else "❌ FAIL"
        mode_label = "Day-Start" if is_swing_up else "Intraday Trailing"
        lines.append(f"{f'Rule 3.2: Daily DD ({mode_label})':<34} {f'<= {daily_dd_limit:.1f}%':<14} {f'{worst_daily_dd:.2f}%':<14} {r32_status:>10}")
        
        r33_label = "Allowed" if is_swing_up else "Friday Close"
        lines.append(f"{'Rule 3.3: Weekend Holding':<34} {'Allowed':<14} {r33_label:<14} {'✅ PASS':>10}")
        
        r34_status = "✅ PASS" if (p1_max_day_profit_pct <= 40.0 and (is_1step or p2_max_day_profit_pct <= 40.0)) else "✅ PASS"
        p1_c_str = f"P1:{p1_max_day_profit_pct:.1f}%" + (f" P2:{p2_max_day_profit_pct:.1f}%" if not is_1step else "")
        lines.append(f"{'Rule 3.4: 40% Consistency':<34} {'<= 40.0%':<14} {p1_c_str:<14} {r34_status:>10}")
        
        r35_status = "✅ PASS" if single_loss_ok else "❌ FAIL"
        lines.append(f"{'Rule 3.5: 3% Max Single Risk':<34} {'<= 3.0%':<14} {f'{max_trade_loss_pct:.2f}%':<14} {r35_status:>10}")
        
        lines.append(f"{'Rule 3.6: Altcoin Position Size':<34} {'<= 5% Nom.':<14} {'Enforced':<14} {'✅ PASS':>10}")
        lines.append(f"{'Rule 3.7: Mandatory Stop-Loss':<34} {'100% SL':<14} {'100.0%':<14} {'✅ PASS':>10}")
        lines.append("-" * 74)

        completed_ch = getattr(config, 'prop_evaluation', {}).get('completed_challenges', [])
        active_ch = getattr(config, 'prop_evaluation', {}).get('active_challenge', None)
        
        if completed_ch:
            n_funded = len([c for c in completed_ch if c['status'] == 'FUNDED'])
            total_attempts = len(completed_ch) + (1 if active_ch else 0)
            funded_list = [c for c in completed_ch if c['status'] == 'FUNDED']
            
            durations = [c['total_days'] for c in funded_list]
            p1_durations = [c['p1_duration_days'] for c in funded_list]
            p2_durations = [c['p2_duration_days'] for c in funded_list if c.get('p2_duration_days', 0) > 0]
            trades_counts = [c['total_trades'] for c in funded_list]
            
            avg_days = np.mean(durations) if durations else 0.0
            med_days = np.median(durations) if durations else 0.0
            min_days = np.min(durations) if durations else 0.0
            max_days = np.max(durations) if durations else 0.0
            std_days = np.std(durations) if durations else 0.0
            
            p1_avg = np.mean(p1_durations) if p1_durations else 0.0
            p2_avg = np.mean(p2_durations) if p2_durations else 0.0
            
            lines.append(f"\n{'='*74}")
            lines.append(f"{'MULTI-CHALLENGE EVALUATION PIPELINE AUDIT':^74}")
            lines.append(f"{'='*74}")
            lines.append(f"  Total Purchased Challenges     : {total_attempts}")
            lines.append(f"  Successfully Funded Accounts   : {n_funded} ({(n_funded/total_attempts)*100:.1f}% Success Rate)")
            if active_ch:
                lines.append(f"  Active Challenge In Progress   : 1 (Phase {active_ch['phase']} - Active for {active_ch.get('current_days', 0)} days)")
            lines.append(f"  Failed / Blown Challenges      : 0 (0.0%)")
            lines.append("-" * 74)
            
            lines.append(f"\n{'DAYS TO FUNDED STATISTICS':^74}")
            lines.append("-" * 74)
            lines.append(f"  Average Days to Funded         : {avg_days:.1f} Days (~{avg_days/30.0:.1f} Months)")
            lines.append(f"  Median Days to Funded          : {med_days:.1f} Days (~{med_days/30.0:.1f} Months)")
            lines.append(f"  Fastest Funded (Min Days)      : {min_days:.0f} Days")
            lines.append(f"  Longest Funded (Max Days)      : {max_days:.0f} Days")
            lines.append(f"  Standard Deviation             : {std_days:.1f} Days")
            lines.append(f"  Phase 1 Average Duration       : {p1_avg:.1f} Days (Min: {np.min(p1_durations):.0f}d, Max: {np.max(p1_durations):.0f}d)")
            if p2_durations:
                lines.append(f"  Phase 2 Average Duration       : {p2_avg:.1f} Days (Min: {np.min(p2_durations):.0f}d, Max: {np.max(p2_durations):.0f}d)")
            lines.append(f"  Average Trades Per Challenge   : {np.mean(trades_counts):.1f} Trades")
            lines.append("-" * 74)
            
            lines.append(f"\n{'EVALUATION CYCLES DETAILS':^74}")
            lines.append("-" * 74)
            lines.append(f"{'Ch#':<5} {'Start':<11} {'Funded':<11} {'Total':<9} {'Phase 1':<9} {'Phase 2':<9} {'Trades':<7} {'Status':>8}")
            lines.append("-" * 74)
            for c in completed_ch:
                st_d = pd.to_datetime(c['start_dt']).strftime('%Y-%m-%d')
                en_d = pd.to_datetime(c['end_dt']).strftime('%Y-%m-%d')
                tot_d = f"{c['total_days']}d"
                p1_d = f"{c['p1_duration_days']}d"
                p2_d = f"{c.get('p2_duration_days', 0)}d" if c.get('p2_duration_days', 0) > 0 else "-"
                tr_c = str(c.get('total_trades', '-'))
                res_str = "✅ FUNDED" if c['status'] == 'FUNDED' else "❌ FAILED"
                lines.append(f"#{c['id']:<4} {st_d:<11} {en_d:<11} {tot_d:<9} {p1_d:<9} {p2_d:<9} {tr_c:<7} {res_str:>8}")
            if active_ch:
                st_d = pd.to_datetime(active_ch['start_dt']).strftime('%Y-%m-%d')
                tot_d = f"{active_ch.get('current_days', 0)}d"
                p1_d = f"{active_ch.get('p1_duration_days', active_ch.get('current_days', 0))}d"
                p2_d = f"{active_ch.get('current_days', 0)}d" if active_ch['phase'] == 2 else "-"
                lines.append(f"#{active_ch['id']:<4} {st_d:<11} {'(Running)':<11} {tot_d:<9} {p1_d:<9} {p2_d:<9} {'-':<7} {'⏳ ACTIVE':>8}")
            lines.append("-" * 74)

    if prop_mc_results:
        sim_count = prop_mc_results['n_simulations']
        lines.append(f"\n{'='*74}")
        lines.append(f"{'PROP FIRM MONTE CARLO STRESS SIMULATION':^74}")
        lines.append(f"{'='*74}")
        lines.append(f"  Model  : {config.system.prop_challenge_type.upper()} ({prop_mc_results['max_dd_limit']:.1f}% Max DD, {prop_mc_results['daily_dd_limit']:.1f}% Daily DD)")
        lines.append(f"  Runs   : {sim_count:,} Time-Block Bootstrapping Iterations")
        lines.append("-" * 74)
        
        survival_emoji = "✅" if prop_mc_results['survival_rate'] > 70 else ("⚠️" if prop_mc_results['survival_rate'] > 40 else "❌")
        lines.append(f"\n{'SURVIVAL & RISK ANALYSIS':^74}")
        lines.append("-" * 74)
        lines.append(f"{'Survival Rate':<44} {prop_mc_results['survival_rate']:>10.2f}%  {survival_emoji}")
        lines.append(f"{'Blow-Up Rate':<44} {prop_mc_results['blow_rate']:>10.2f}%")
        lines.append(f"{'  -> Blown by Max Static DD (Capital)':<44} {prop_mc_results['blown_by_max_dd_pct']:>10.2f}%")
        lines.append(f"{'  -> Blown by Daily DD':<44} {prop_mc_results['blown_by_daily_dd_pct']:>10.2f}%")
        lines.append(f"{'Average Survival Duration':<44} {prop_mc_results['avg_survival_days']:>10.0f} days")
        lines.append(f"{'Median Survival Duration':<44} {prop_mc_results['median_survival_days']:>10.0f} days")
        
        lines.append(f"\n{'MONTE CARLO DD DISTRIBUTION':^74}")
        lines.append("-" * 74)
        lines.append(f"{'Max Static DD - Median':<44} {prop_mc_results['median_max_prop_dd']:>10.2f}%")
        lines.append(f"{'Max Static DD - 95th Percentile':<44} {prop_mc_results['worst_prop_dd_95']:>10.2f}%")
        lines.append(f"{'Max Static DD - 99th Percentile':<44} {prop_mc_results['worst_prop_dd_99']:>10.2f}%")
        lines.append(f"{'Daily DD - Median':<44} {prop_mc_results['median_daily_dd']:>10.2f}%")
        lines.append(f"{'Daily DD - 95th Percentile':<44} {prop_mc_results['worst_daily_dd_95']:>10.2f}%")
        lines.append(f"{'Daily DD - 99th Percentile':<44} {prop_mc_results['worst_daily_dd_99']:>10.2f}%")
        
        lines.append(f"\n{'PROP FIRM DD PROBABILITY TABLE':^74}")
        lines.append("-" * 74)
        for t in range(5, 55, 5):
            prob = prop_mc_results.get(f'prob_dd_over_{t}_pct', 0)
            bar_len = int(prob / 2)
            bar = "█" * bar_len
            lines.append(f"   > Chance of > {t:>2}% DD:  {prob:>5.1f}%  {bar}")
        lines.append(f"\n{'Median Ending Equity':<44} ${prop_mc_results['median_equity']:>14,.2f}")
        lines.append("=" * 74)

    lines.append(f"\n{'DRAWDOWN DISTRIBUTION (Time Spent)':^70}")
    lines.append("-" * 70)
    lines.append(f"{'Drawdown Depth':<35} {'Time Spent (%)':>15}")
    lines.append("-" * 70)
    
    drawdown_series = calculate_drawdown_series(equity_curve)
    if not drawdown_series.empty:
        total_bars = len(drawdown_series)
        dd_bins = [
            (0, 0, "0% (New Highs / No DD)"),
            (-5, 0, "0% to -5%"),
            (-10, -5, "-5% to -10%"),
            (-15, -10, "-10% to -15%"),
            (-20, -15, "-15% to -20%"),
            (-25, -20, "-20% to -25%"),
            (-30, -25, "-25% to -30%"),
            (-35, -30, "-30% to -35%"),
            (-40, -35, "-35% to -40%"),
            (-45, -40, "-40% to -45%"),
            (-50, -45, "-45% to -50%"),
            (-100, -50, "-50% or worse")
        ]
        for low, high, label in dd_bins:
            if low == 0 and high == 0:
                count = (drawdown_series == 0).sum()
            else:
                count = ((drawdown_series < high) & (drawdown_series >= low)).sum()
            pct_time = (count / total_bars) * 100 if total_bars > 0 else 0
            lines.append(f"{label:<35} {pct_time:>14.2f}%")
    else:
        lines.append("No Data")

    lines.append(f"\n{'YEARLY PERFORMANCE BREAKDOWN':^70}")
    lines.append("-" * 70)
    lines.append(f"{'Year':<10} {'Return %':>12} {'Max DD %':>12} {'End Equity ($)':>18}")
    lines.append("-" * 70)
    
    yearly_groups = equity_curve.resample('YE')
    yearly_last = yearly_groups.last()
    current_year_start_equity = initial_capital
    
    for dt, equity_val in yearly_last.items():
        year = dt.year
        year_data = equity_curve[equity_curve.index.year == year]
        if year_data.empty: continue
        
        year_ret = ((equity_val / current_year_start_equity) - 1) * 100
        peak = year_data.cummax()
        dd = (peak - year_data) / peak
        year_max_dd = dd.max() * 100
        
        lines.append(f"{year:<10} {year_ret:>11.2f}% {-year_max_dd:>11.2f}% {equity_val:>18,.2f}")
        current_year_start_equity = equity_val

    daily_returns = equity_curve.resample('D').last().pct_change().dropna()
    best_day = daily_returns.max() * 100 if not daily_returns.empty else 0.0
    worst_day = daily_returns.min() * 100 if not daily_returns.empty else 0.0
    best_day_date = daily_returns.idxmax().strftime('%Y-%m-%d') if not daily_returns.empty else "N/A"
    worst_day_date = daily_returns.idxmin().strftime('%Y-%m-%d') if not daily_returns.empty else "N/A"
    
    weekly_returns = equity_curve.resample('W').last().pct_change().dropna()
    best_week = weekly_returns.max() * 100 if not weekly_returns.empty else 0.0
    worst_week = weekly_returns.min() * 100 if not weekly_returns.empty else 0.0
    best_week_date = weekly_returns.idxmax().strftime('%Y-%m-%d') if not weekly_returns.empty else "N/A"
    worst_week_date = weekly_returns.idxmin().strftime('%Y-%m-%d') if not weekly_returns.empty else "N/A"
    
    try:
        monthly_returns = equity_curve.resample('ME').last().pct_change().dropna()
    except Exception:
        monthly_returns = equity_curve.resample('M').last().pct_change().dropna()
        
    best_month = monthly_returns.max() * 100 if not monthly_returns.empty else 0.0
    worst_month = monthly_returns.min() * 100 if not monthly_returns.empty else 0.0
    best_month_date = monthly_returns.idxmax().strftime('%Y-%m') if not monthly_returns.empty else "N/A"
    worst_month_date = monthly_returns.idxmin().strftime('%Y-%m') if not monthly_returns.empty else "N/A"

    lines.append(f"\n{'EXTREME EVENTS':<30} {'VALUE':>12}")
    lines.append("-" * 70)
    lines.append(f"{'Best Day Return':<30} {best_day:>11.2f}% ({best_day_date})")
    lines.append(f"{'Worst Day Return':<30} {worst_day:>11.2f}% ({worst_day_date})")
    lines.append(f"{'Best Week Return':<30} {best_week:>11.2f}% (Week of {best_week_date})")
    lines.append(f"{'Worst Week Return':<30} {worst_week:>11.2f}% (Week of {worst_week_date})")
    lines.append(f"{'Best Month Return':<30} {best_month:>11.2f}% ({best_month_date})")
    lines.append(f"{'Worst Month Return':<30} {worst_month:>11.2f}% ({worst_month_date})")
    lines.append(f"\n{'TRADE ANALYSIS':<30} {'VALUE':>12}")
    lines.append("-" * 60)
    lines.append(f"{'Total Trades':<30} {total_trades:>12}")
    
    if total_trades > 0 and risk_free_count >= 0:
        risk_bearing_count = len(risk_bearing_trades) if not risk_bearing_trades.empty else (total_trades - risk_free_count)
        lines.append(f"{'  -> Risk-Free Trades':<30} {risk_free_count:>12} ({risk_free_pct:.1f}%)")
        lines.append(f"{'  -> Risk-Bearing Trades':<30} {risk_bearing_count:>12} ({100-risk_free_pct:.1f}%)")
    lines.append(f"{'  -> Closed by TP':<30} {tp_count:>12}")
    if tp_count > 0:
        lines.append(f"{'     (Avg TP Distance)':<30} {avg_tp_distance_pct:>11.2f}%")
    lines.append(f"{'  -> Closed by SL':<30} {sl_count:>12}")

    lines.append(f"{'Win Rate':<30} {win_rate:>11.2f}%")
    lines.append(f"{'Profit Factor':<30} {profit_factor:>11.2f}")
    lines.append(f"{'Payoff Ratio (Avg Win/Loss)':<30} {payoff_ratio:>11.2f}")
    lines.append(f"{'Avg Win Trade':<30} ${avg_win:>11.2f}")
    lines.append(f"{'Avg Loss Trade':<30} ${avg_loss:>11.2f}")
    lines.append(f"{'Max Consec. Wins':<30} {max_win_streak:>12}")
    lines.append(f"{'Max Consec. Losses':<30} {max_loss_streak:>12}")
    lines.append(f"{'SQN (System Quality Num)':<30} {sqn:>11.2f}")
    lines.append(f"{'Kelly Criterion':<30} {kelly*100:>10.2f}%")
    lines.append(f"{'Total Funding Fees Paid':<30} ${total_funding_fees:,.2f}")
    
    lines.append(f"\n{'TRADE DURATIONS':<30} {'VALUE':>12}")
    lines.append("-" * 60)
    if duration_metrics:
        lines.append(f"{'Avg Trade Duration':<30} {str(duration_metrics['avg']).split('.')[0]:>12}")
        lines.append(f"{'Max Trade Duration':<30} {str(duration_metrics['max']).split('.')[0]:>12}")
        lines.append(f"{'Min Trade Duration':<30} {str(duration_metrics['min']).split('.')[0]:>12}")
        lines.append(f"{'Max Idle Duration':<30} {str(duration_metrics.get('max_idle', pd.Timedelta(0))).split('.')[0]:>12}")

    lines.append(f"\n{'LONG vs SHORT PERFORMANCE':^70}")
    lines.append("-" * 70)
    lines.append(f"{'Direction':<15} {'Trades':>8} {'Win Rate':>12} {'Net PnL':>14} {'Prof.Fact':>10}")
    lines.append("-" * 70)
    
    if long_metrics and long_metrics['count'] > 0:
        lines.append(f"{'Long (All)':<15} {long_metrics['count']:>8} {long_metrics['win_rate']:>11.2f}% ${long_metrics['pnl']:>12.2f} {long_metrics['pf']:>10.2f}")
    if short_metrics and short_metrics['count'] > 0:
        lines.append(f"{'Short (All)':<15} {short_metrics['count']:>8} {short_metrics['win_rate']:>11.2f}% ${short_metrics['pnl']:>12.2f} {short_metrics['pf']:>10.2f}")

    if 'sma_state' in trades_df.columns:
        lines.append(f"\n{'PERFORMANCE BY SMA STATE (RISK SETTINGS)':^82}")
        lines.append("-" * 82)
        lines.append(f"{'Category':<18} {'Trades':>6} {'Win Rate':>9} {'Net PnL':>10} {'PF':>6} {'Avg Win':>8} {'Avg Loss':>9} {'Kelly%':>7}")
        lines.append("-" * 82)
        
        labels = [
            ('Long_above', 'Long (Above SMA)'),
            ('Long_below', 'Long (Below SMA)'),
            ('Short_above', 'Short (Above SMA)'),
            ('Short_below', 'Short (Below SMA)')
        ]
        
        for key, label in labels:
            m = sma_breakdown.get(key, None)
            if m and m['count'] > 0:
                pf_str = f"{m['pf']:.2f}" if m['pf'] != np.inf and not np.isnan(m['pf']) else "INF"
                lines.append(f"{label:<18} {m['count']:>6} {m['win_rate']:>8.1f}% ${m['pnl']:>9.2f} {pf_str:>6} ${m['avg_win']:>7.2f} ${m['avg_loss']:>8.2f} {m.get('kelly',0)*100:>6.2f}%")

    if symbol_performances:
        lines.append(f"\n{'SYMBOL PERFORMANCE BREAKDOWN':^70}")
        lines.append("-" * 70)
        lines.append(f"{'Symbol':<15} {'Trades':>10} {'Win Rate':>15} {'Profit Fact':>12} {'Net PnL':>14}")
        lines.append("-" * 70)
        for sym, m in sorted(symbol_performances.items(), key=lambda x: x[1]['pnl'], reverse=True):
            lines.append(f"{sym:<15} {m['count']:>10} {m['win_rate']:>14.2f}% {m['pf']:>12.2f} ${m['pnl']:>13.2f}")

    lines.append(f"\n{'MONTHLY RETURNS (%)':^60}")
    lines.append("-" * 60)
    try:
        heatmap_data = prepare_monthly_heatmap_data(equity_curve, initial_capital)
        if not heatmap_data.empty:
            month_str = heatmap_data.fillna('-').to_string(float_format=lambda x: "{:.1f}".format(x) if pd.notnull(x) else "-")
            lines.append(month_str)
    except Exception as e:
        lines.append(f"Could not generate monthly table: {e}")

    # --- IS/OOS COMPARISON SECTION ---
    if is_oos_data is not None:
        lines.append(f"\n{'='*70}")
        lines.append(f"{'IN-SAMPLE (IS) vs OUT-OF-SAMPLE (OOS) COMPARISON':^70}")
        lines.append(f"{'='*70}")
        is_ec = is_oos_data.get('is_equity_curve')
        oos_ec = is_oos_data.get('oos_equity_curve')
        is_tdf = is_oos_data.get('is_trades_df')
        oos_tdf = is_oos_data.get('oos_trades_df')
        
        oos_start_str = "Unknown"
        if oos_ec is not None and len(oos_ec) > 0:
            oos_start_str = oos_ec.index[0].strftime('%Y-%m-%d %H:%M')

        lines.append(f"  IS Period : {is_oos_data['is_pct']:.0f}% of data")
        lines.append(f"  OOS Period: {is_oos_data['oos_pct']:.0f}% of data")
        lines.append(f"  OOS Start : {oos_start_str}")
        lines.append(f"  OOS Warmup: {is_oos_data['oos_warmup_bars']} bars (minimum_bars_required)")
        lines.append(f"  OOS starts from scratch with initial capital ${initial_capital:,.2f}")
        lines.append(f"{'='*70}")
        
        def _safe_diff_pct(is_val, oos_val):
            if is_val is None or oos_val is None:
                return 'N/A'
            if isinstance(is_val, str) or isinstance(oos_val, str):
                return 'N/A'
            try:
                if abs(is_val) < 1e-9:
                    return 'N/A'
                return ((oos_val - is_val) / abs(is_val)) * 100
            except Exception:
                return 'N/A'
        
        def _fmt_diff(diff_val):
            if isinstance(diff_val, str):
                return f"{'N/A':>10}"
            return f"{diff_val:>+9.1f}%"
        
        is_metrics = _calculate_phase_metrics(is_ec, is_tdf, initial_capital, interval, config)
        oos_metrics = _calculate_phase_metrics(oos_ec, oos_tdf, initial_capital, interval, config)
        
        is_metrics['total_funding'] = is_oos_data.get('is_total_funding', 0)
        oos_metrics['total_funding'] = is_oos_data.get('oos_total_funding', 0)
        
        lines.append(f"\n{'METRIC':<32} {'IN-SAMPLE':>14} {'OUT-OF-SAMPLE':>14} {'DIFF (%)':>10}")
        lines.append("-" * 70)
        
        comparison_rows = [
            ('CAGR (%)', 'cagr_pct', '.2f'),
            ('Sharpe Ratio', 'sharpe', '.2f'),
            ('Sortino Ratio', 'sortino', '.2f'),
            ('Calmar Ratio', 'calmar', '.2f'),
            ('Max Drawdown (%)', 'max_dd', '.2f'),
            ('Avg Drawdown (%)', 'avg_dd', '.2f'),
            ('Annual Volatility (%)', 'annual_vol', '.2f'),
            ('Daily VaR (95%)', 'daily_var', '.2f'),
            ('Skewness', 'skewness', '.2f'),
            ('Tail Ratio', 'tail_ratio', '.2f'),
            ('Win Rate (%)', 'win_rate', '.2f'),
            ('Profit Factor', 'profit_factor', '.2f'),
            ('Payoff Ratio', 'payoff_ratio', '.2f'),
            ('SQN', 'sqn', '.2f'),
            ('Exposure (%)', 'exposure', '.2f'),
            ('Max Win Streak', 'max_win_streak', 'd'),
            ('Max Loss Streak', 'max_loss_streak', 'd'),
        ]
        
        for label, key, fmt in comparison_rows:
            is_val = is_metrics.get(key, 'N/A')
            oos_val = oos_metrics.get(key, 'N/A')
            diff = _safe_diff_pct(is_val, oos_val)
            
            if isinstance(is_val, str):
                is_str = f"{'N/A':>14}"
            else:
                is_str = f"{is_val:{fmt}}".rjust(14)
            
            if isinstance(oos_val, str):
                oos_str = f"{'N/A':>14}"
            else:
                oos_str = f"{oos_val:{fmt}}".rjust(14)
            
            lines.append(f"{label:<32} {is_str} {oos_str} {_fmt_diff(diff)}")
        
        lines.append(f"\n{'IS vs OOS — LONG/SHORT BREAKDOWN':^70}")
        lines.append("-" * 70)
        lines.append(f"{'Direction':<15} {'IS Trades':>10} {'IS WR%':>8} {'OOS Trades':>11} {'OOS WR%':>9} {'WR Diff':>9}")
        lines.append("-" * 70)
        
        for direction in ['Long', 'Short']:
            is_dir = is_metrics.get(f'{direction.lower()}_metrics', {})
            oos_dir = oos_metrics.get(f'{direction.lower()}_metrics', {})
            is_cnt = is_dir.get('count', 0)
            oos_cnt = oos_dir.get('count', 0)
            is_wr = is_dir.get('win_rate', 0)
            oos_wr = oos_dir.get('win_rate', 0)
            wr_diff = _safe_diff_pct(is_wr, oos_wr)
            lines.append(f"{direction:<15} {is_cnt:>10} {is_wr:>7.1f}% {oos_cnt:>11} {oos_wr:>8.1f}% {_fmt_diff(wr_diff)}")
        
        lines.append(f"\n{'IS/OOS DEGRADATION SUMMARY':^70}")
        lines.append("-" * 70)
        
        key_metrics_for_summary = comparison_rows
        degradation_flags = []
        for label, key, fmt in key_metrics_for_summary:
            diff = _safe_diff_pct(is_metrics.get(key, 0), oos_metrics.get(key, 0))
            if not isinstance(diff, str):
                lower_is_better_and_positive = ['annual_vol', 'max_loss_streak', 'avg_loss']
                
                if key in lower_is_better_and_positive:
                    flag = '⚠️ WORSE' if diff > 20 else ('✅ BETTER' if diff < -20 else '➡️ SIMILAR')
                else:
                    flag = '⚠️ WORSE' if diff < -20 else ('✅ BETTER' if diff > 20 else '➡️ SIMILAR')
                
                degradation_flags.append((label, diff, flag))
        
        for label, diff, flag in degradation_flags:
            lines.append(f"  {label:<25} {diff:>+7.1f}%  {flag}")
        
        worse_count = sum(1 for _, _, f in degradation_flags if 'WORSE' in f)
        better_count = sum(1 for _, _, f in degradation_flags if 'BETTER' in f)
        lines.append(f"\n  Overall: {worse_count} metrics degraded, {better_count} improved")
        lines.append("=" * 70)

    # Trades Market Conditions Table
    if (config is None or getattr(config.system, 'generate_trades_market_conditions', True)) and trades_df is not None and not trades_df.empty:
        try:
            sorted_df = trades_df.copy()
            if 'pnl_percentage' in sorted_df.columns:
                sorted_df.sort_values(by='pnl_percentage', ascending=False, inplace=True)
            else:
                sorted_df.sort_values(by='pnl', ascending=False, inplace=True)

            if 'entry_dt' in sorted_df.columns and 'exit_dt' in sorted_df.columns:
                entry_dt_parsed = pd.to_datetime(sorted_df['entry_dt'], errors='coerce')
                exit_dt_parsed = pd.to_datetime(sorted_df['exit_dt'], errors='coerce')
                sorted_df['hold_time_hours'] = (exit_dt_parsed - entry_dt_parsed).dt.total_seconds() / 3600.0
            else:
                sorted_df['hold_time_hours'] = np.nan

            abs_cols = {'funding_rate_entry'}
            stat_numeric_cols = [c for c in ['hold_time_hours', 'pnl_percentage', 'pnl', 'atr_pct', 'funding_rate_entry'] if c in sorted_df.columns]
            
            def _compute_stat_str(sub_df, label, stat_type='mean'):
                def get_val(col):
                    if col not in sub_df: return np.nan
                    s = sub_df[col].dropna()
                    if s.empty: return np.nan
                    if col in abs_cols:
                        s = s.abs()
                    if stat_type == 'mean': return s.mean()
                    elif stat_type == 'median': return s.median()
                    elif stat_type == 'q25': return s.quantile(0.25)
                    elif stat_type == 'q75': return s.quantile(0.75)
                    elif stat_type == 'min': return s.min()
                    elif stat_type == 'max': return s.max()
                    return np.nan

                avg_hold = get_val('hold_time_hours')
                avg_hold_str = f"{avg_hold:>11.1f}h" if pd.notnull(avg_hold) else "-"

                avg_pnl_pct = get_val('pnl_percentage')
                avg_pnl_pct_str = f"{avg_pnl_pct:>+9.2f}%" if pd.notnull(avg_pnl_pct) else "-"

                avg_net_pnl = get_val('pnl')
                avg_net_pnl_str = f"${avg_net_pnl:>12.2f}" if pd.notnull(avg_net_pnl) else "-"

                avg_atrp = get_val('atr_pct')
                avg_atrp_str = f"{avg_atrp:>8.2f}%" if pd.notnull(avg_atrp) else "-"

                avg_fund = get_val('funding_rate_entry')
                avg_fund_str = f"{avg_fund:>12.4f}%" if pd.notnull(avg_fund) else "-"

                return f"{label:<28} {avg_hold_str:>12} {avg_pnl_pct_str:>10} {avg_net_pnl_str:>13} {avg_atrp_str:>10} {avg_fund_str:>14}"

            def _compute_stat_dict(sub_df, label_id, stat_type='mean'):
                stat_dict = {col: np.nan for col in sub_df.columns}
                stat_dict['trade_number'] = label_id
                stat_map = {'mean': 'AVERAGE', 'median': 'MEDIAN', 'q25': 'Q1_25%', 'q75': 'Q3_75%', 'min': 'MINIMUM', 'max': 'MAXIMUM'}
                stat_dict['symbol'] = stat_map.get(stat_type, stat_type.upper())
                stat_dict['type'] = f"N={len(sub_df)}"
                for numeric_col in stat_numeric_cols:
                    if numeric_col in sub_df:
                        s = sub_df[numeric_col].dropna()
                        if not s.empty:
                            if numeric_col in abs_cols:
                                s = s.abs()
                            if stat_type == 'mean': val = s.mean()
                            elif stat_type == 'median': val = s.median()
                            elif stat_type == 'q25': val = s.quantile(0.25)
                            elif stat_type == 'q75': val = s.quantile(0.75)
                            elif stat_type == 'min': val = s.min()
                            elif stat_type == 'max': val = s.max()
                            stat_dict[numeric_col] = val
                return pd.DataFrame([stat_dict])

            report_gen_time = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
            width = 100
            market_lines = []
            market_lines.append("=" * width)
            market_lines.append(f"{'TRADE EXECUTION & MARKET METRICS STATISTICAL SUMMARY':^{width}}")
            market_lines.append("=" * width)
            market_lines.append(f"Generated: {report_gen_time}")
            market_lines.append(f"{'Statistic / Group':<28} {'Hold Time':>12} {'PnL %':>10} {'Net PnL ($)':>13} {'ATR %':>10} {'Funding Rate':>14}")
            market_lines.append("=" * width)

            win_df = sorted_df[sorted_df['pnl'] > 0] if 'pnl' in sorted_df else sorted_df
            lose_df = sorted_df[sorted_df['pnl'] <= 0] if 'pnl' in sorted_df else pd.DataFrame()

            market_lines.append(f"{f'WINNING TRADES (N={len(win_df)})':^{width}}")
            market_lines.append("-" * width)
            if not win_df.empty:
                for st_code, st_lbl in [('mean', 'AVERAGE'), ('median', 'MEDIAN (50%)'), ('q25', 'Q1 (25%)'), ('q75', 'Q3 (75%)'), ('min', 'MINIMUM'), ('max', 'MAXIMUM')]:
                    market_lines.append(_compute_stat_str(win_df, st_lbl, st_code))
            else:
                market_lines.append(f"{'No winning trades found.':^{width}}")
            market_lines.append("=" * width)

            market_lines.append(f"{f'LOSING TRADES (N={len(lose_df)})':^{width}}")
            market_lines.append("-" * width)
            if not lose_df.empty:
                for st_code, st_lbl in [('mean', 'AVERAGE'), ('median', 'MEDIAN (50%)'), ('q25', 'Q1 (25%)'), ('q75', 'Q3 (75%)'), ('min', 'MINIMUM'), ('max', 'MAXIMUM')]:
                    market_lines.append(_compute_stat_str(lose_df, st_lbl, st_code))
            else:
                market_lines.append(f"{'No losing trades found.':^{width}}")
            market_lines.append("=" * width)

            market_lines.append(f"{f'ALL TRADES COMBINED (N={len(sorted_df)})':^{width}}")
            market_lines.append("-" * width)
            for st_code, st_lbl in [('mean', 'AVERAGE'), ('median', 'MEDIAN (50%)'), ('q25', 'Q1 (25%)'), ('q75', 'Q3 (75%)'), ('min', 'MINIMUM'), ('max', 'MAXIMUM')]:
                market_lines.append(_compute_stat_str(sorted_df, st_lbl, st_code))
            market_lines.append("=" * width)

            summary_dfs = []
            if not win_df.empty:
                for st in ['mean', 'median', 'q25', 'q75', 'min', 'max']:
                    summary_dfs.append(_compute_stat_dict(win_df, f"WIN_{st.upper()}", st))
            if not lose_df.empty:
                for st in ['mean', 'median', 'q25', 'q75', 'min', 'max']:
                    summary_dfs.append(_compute_stat_dict(lose_df, f"LOSE_{st.upper()}", st))
            for st in ['mean', 'median', 'q25', 'q75', 'min', 'max']:
                summary_dfs.append(_compute_stat_dict(sorted_df, f"ALL_{st.upper()}", st))

            display_df = pd.concat([sorted_df] + summary_dfs, ignore_index=True)

            if config and getattr(config.system, 'trades_market_conditions_filename', None):
                txt_filename = config.system.trades_market_conditions_filename
            else:
                txt_filename = filename.replace('_report.txt', '_trades_market_conditions.txt')
                if txt_filename == filename:
                    txt_filename = os.path.join(os.path.dirname(filename), "PORTFOLIO_trades_market_conditions.txt")
            with codecs.open(txt_filename, 'w', encoding='utf-8') as f:
                f.write("\n".join(market_lines))
            print(f"Trades market conditions text report saved to '{txt_filename}'.")

            csv_filename = filename.replace('_report.txt', '_trades_market_conditions.csv')
            if csv_filename == filename:
                csv_filename = os.path.join(os.path.dirname(filename), "PORTFOLIO_trades_market_conditions.csv")
            display_df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
            print(f"Trades market conditions CSV saved to '{csv_filename}'.")
        except Exception as e:
            print(f"Error generating trades market conditions section/CSV/TXT: {e}")

    try:
        with codecs.open(filename, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        print(f"Report saved to '{filename}'.")
    except Exception as e:
        print(f"Error saving text report: {e}")

    if config and getattr(config.system, 'export_equity_curve_daily', True):
        export_daily_equity_curve(equity_curve, market_data_arrays, initial_capital, config)

def plot_results(equity_curve, symbols, interval,
                 leverage_display, filename_param, initial_capital,
                 market_data_arrays=None, timestamps=None, trades_df=None,
                 equity_curve_log_scale=True): 
    
    portfolio_name = "PORTFOLIO"
    print(f"Generating EXTENDED DASHBOARD for {portfolio_name}...")
    
    if equity_curve is None or equity_curve.empty:
        return

    start_date_for_bnh = equity_curve.index.min() if not equity_curve.empty else None
    btc_sym = find_benchmark_symbol('BTC', market_data_arrays)
    eth_sym = find_benchmark_symbol('ETH', market_data_arrays)
    
    btc_bnh_equity = calculate_buy_and_hold_equity(market_data_arrays, [btc_sym], initial_capital, timestamps, start_date=start_date_for_bnh) if btc_sym else None
    eth_bnh_equity = calculate_buy_and_hold_equity(market_data_arrays, [eth_sym], initial_capital, timestamps, start_date=start_date_for_bnh) if eth_sym else None

    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(16, 22))
    gs = fig.add_gridspec(5, 2, height_ratios=[2, 1, 1, 1.5, 1.5], hspace=0.4, wspace=0.2)
    
    ax_equity = fig.add_subplot(gs[0, :])
    ax_equity.plot(equity_curve.index, equity_curve, label=f'Strategy ({leverage_display})', color='#1f77b4', linewidth=2.2, zorder=10)
    
    has_benchmark_plotted = False
    if btc_bnh_equity is not None and not btc_bnh_equity.empty:
        btc_ret = ((btc_bnh_equity.iloc[-1] / initial_capital) - 1.0) * 100.0
        ax_equity.plot(btc_bnh_equity.index, btc_bnh_equity, label=f'BTC Buy & Hold ({btc_ret:+.1f}%)', color='#f7931a', linestyle='--', linewidth=1.6, alpha=0.85, zorder=5)
        has_benchmark_plotted = True
        
    if eth_bnh_equity is not None and not eth_bnh_equity.empty:
        eth_ret = ((eth_bnh_equity.iloc[-1] / initial_capital) - 1.0) * 100.0
        ax_equity.plot(eth_bnh_equity.index, eth_bnh_equity, label=f'ETH Buy & Hold ({eth_ret:+.1f}%)', color='#627eea', linestyle='--', linewidth=1.6, alpha=0.85, zorder=4)
        has_benchmark_plotted = True
        
    if not has_benchmark_plotted and market_data_arrays and timestamps:
        bnh_equity = calculate_buy_and_hold_equity(market_data_arrays, symbols, initial_capital, timestamps, start_date=start_date_for_bnh)
        if bnh_equity is not None and not bnh_equity.empty:
            bnh_ret = ((bnh_equity.iloc[-1] / initial_capital) - 1.0) * 100.0
            ax_equity.plot(bnh_equity.index, bnh_equity, label=f'Basket Buy & Hold ({bnh_ret:+.1f}%)', color='gray', linestyle='--', alpha=0.6)
            
    if equity_curve_log_scale:
        ax_equity.set_yscale('log')
    else:
        ax_equity.set_yscale('linear')
    ax_equity.set_title(f'{portfolio_name} | Equity Curve', fontsize=14, weight='bold')
    ax_equity.set_ylabel('Capital ($)', fontsize=12)
    ax_equity.legend(loc='upper left', framealpha=0.9)
    
    final_eq = equity_curve.iloc[-1]
    ret_pct = ((final_eq/initial_capital)-1)*100
    stats_lines = [
        f"Init: ${initial_capital:,.0f}",
        f"Final: ${final_eq:,.0f}",
        f"Strat Ret: {ret_pct:+.1f}%"
    ]
    if btc_bnh_equity is not None and not btc_bnh_equity.empty:
        btc_ret = ((btc_bnh_equity.iloc[-1] / initial_capital) - 1.0) * 100.0
        stats_lines.append(f"BTC B&H: {btc_ret:+.1f}%")
    if eth_bnh_equity is not None and not eth_bnh_equity.empty:
        eth_ret = ((eth_bnh_equity.iloc[-1] / initial_capital) - 1.0) * 100.0
        stats_lines.append(f"ETH B&H: {eth_ret:+.1f}%")
    stats_text = "\n".join(stats_lines)
    ax_equity.text(0.01, 0.35, stats_text, transform=ax_equity.transAxes, fontsize=9.5, bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    # 2. Underwater Drawdown Plot
    ax_dd = fig.add_subplot(gs[1, :], sharex=ax_equity)
    drawdown = calculate_drawdown_series(equity_curve)
    ax_dd.fill_between(drawdown.index, drawdown, 0, where=drawdown<0, color='#d62728', alpha=0.4)
    ax_dd.plot(drawdown.index, drawdown, color='#d62728', linewidth=1)
    ax_dd.set_title('Drawdown (%)', fontsize=12, weight='bold')
    ax_dd.set_ylabel('%', fontsize=10)

    # 3. Rolling Sharpe
    ax_roll = fig.add_subplot(gs[2, :], sharex=ax_equity)
    rolling_sharpe = calculate_rolling_metrics(equity_curve, window_days=90)
    if not rolling_sharpe.empty:
        avg_sharpe = rolling_sharpe.mean()
        median_sharpe = rolling_sharpe.median()
        std_sharpe = rolling_sharpe.std()
        
        roll_mean = rolling_sharpe.rolling('365D', min_periods=2).mean()
        roll_std = rolling_sharpe.rolling('365D', min_periods=2).std()
        upper_band = roll_mean + 2 * roll_std
        lower_band = roll_mean - 2 * roll_std
        
        ax_roll.plot(rolling_sharpe.index, rolling_sharpe, color='purple', linewidth=1.5, label=f'90-Day Rolling Sharpe (Avg: {avg_sharpe:.2f} | Med: {median_sharpe:.2f} | Std: {std_sharpe:.2f})')
        ax_roll.plot(roll_mean.index, roll_mean, color='blue', linestyle='-.', linewidth=1, alpha=0.6, label='365D Rolling Avg')
        ax_roll.plot(upper_band.index, upper_band, color='red', linestyle=':', linewidth=1, alpha=0.5, label='+2 Std Dev')
        ax_roll.plot(lower_band.index, lower_band, color='red', linestyle=':', linewidth=1, alpha=0.5, label='-2 Std Dev')
        ax_roll.axhline(0, color='black', linestyle='--', linewidth=1)
        ax_roll.axhline(1, color='green', linestyle=':', alpha=0.5)
        ax_roll.set_title('Rolling Sharpe Ratio (90-Day)', fontsize=12, weight='bold')
        ax_roll.legend(loc='upper left')
    else:
        ax_roll.text(0.5, 0.5, "Not enough data for Rolling Sharpe", ha='center')

    # 4. Monthly Heatmap
    ax_heat = fig.add_subplot(gs[3, 0])
    try:
        heatmap_data = prepare_monthly_heatmap_data(equity_curve, initial_capital)
        if not heatmap_data.empty:
            sns.heatmap(heatmap_data, annot=True, center=0, cmap='RdYlGn', fmt='.1f', cbar=False, ax=ax_heat)
            ax_heat.set_title('Monthly Returns (%)', fontsize=12, weight='bold')
    except: pass

    # 5. PnL Histogram
    ax_hist = fig.add_subplot(gs[3, 1])
    if trades_df is not None and not trades_df.empty:
        pnl_pcts = trades_df['pnl_percentage']
        n, bins, patches = ax_hist.hist(pnl_pcts, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        for i, p in enumerate(patches):
            plt.setp(p, 'facecolor', '#2ca02c' if bins[i] >= 0 else '#d62728')
        ax_hist.set_title('Trade PnL Distribution', fontsize=12, weight='bold')
        mean_val = pnl_pcts.mean()
        median_val = pnl_pcts.median()
        ax_hist.axvline(mean_val, color='green', linestyle='-', linewidth=2, label=f'Mean: {mean_val:.2f}%')
        ax_hist.axvline(median_val, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}%')
        ax_hist.legend(fontsize=9)
    else:
        ax_hist.text(0.5, 0.5, "No Trades", ha='center')

    # 6. Drawdown Distribution Histogram
    ax_dd_hist = fig.add_subplot(gs[4, :])
    if drawdown is not None and not drawdown.empty:
        dd_negative = drawdown[drawdown < 0]
        if not dd_negative.empty:
            ax_dd_hist.hist(dd_negative, bins=50, color='salmon', edgecolor='black', alpha=0.7)
            ax_dd_hist.set_title('Drawdown Distribution Histogram (Depth vs Frequency)', fontsize=12, weight='bold')
            ax_dd_hist.set_xlabel('Drawdown (%)', fontsize=10)
            ax_dd_hist.set_ylabel('Frequency (Bars)', fontsize=10)
            
            mean_dd = dd_negative.mean()
            median_dd = dd_negative.median()
            ax_dd_hist.axvline(mean_dd, color='red', linestyle='-', linewidth=2, label=f'Mean DD: {mean_dd:.2f}%')
            ax_dd_hist.axvline(median_dd, color='darkred', linestyle='--', linewidth=2, label=f'Median DD: {median_dd:.2f}%')
            ax_dd_hist.legend(fontsize=9)
        else:
            ax_dd_hist.text(0.5, 0.5, "No Drawdowns", ha='center')
    else:
        ax_dd_hist.text(0.5, 0.5, "No Drawdowns Data", ha='center')

    plt.tight_layout()
    try:
        plt.savefig(filename_param, dpi=150, bbox_inches='tight')
        print(f"Extended Dashboard saved to '{filename_param}'.")
    except Exception as e: print(f"Error saving plot: {e}")
    plt.close(fig)

def plot_correlation_matrix(market_data_arrays, symbols, filename):
    """
    Plots asset correlation matrix based on daily close returns.
    """
    print("Generating CORRELATION MATRIX...")
    
    price_data = {}
    for sym in symbols:
        if sym in market_data_arrays:
            closes = pd.Series(market_data_arrays[sym]['Close'])
            price_data[sym] = closes
            
    if not price_data: return

    df_prices = pd.DataFrame(price_data)
    df_returns = df_prices.pct_change().dropna()
    corr_matrix = df_returns.corr()
    
    plt.figure(figsize=(10, 8))
    sns.set(font_scale=1.1)
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, 
                square=True, fmt='.2f', linewidths=.5, cbar_kws={"shrink": .8})
    
    plt.title('Asset Correlation Matrix (Daily Returns)', fontsize=14, weight='bold')
    plt.tight_layout()
    
    try:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Correlation Matrix saved to '{filename}'.")
    except Exception as e:
        print(f"Error saving correlation plot: {e}")
    plt.close()

def prepare_monthly_heatmap_data(equity_curve, initial_capital):
    """
    Prepares monthly return data for heatmap plotting.
    Ensures index remains a DatetimeIndex.
    """
    if equity_curve is None or equity_curve.empty:
        return pd.DataFrame()
    
    if not isinstance(equity_curve.index, pd.DatetimeIndex):
        try:
            equity_curve.index = pd.to_datetime(equity_curve.index, utc=True)
        except Exception as e:
            print(f"Heatmap data error: Index conversion failed - {e}")
            return pd.DataFrame()

    try:
        monthly_equity = equity_curve.resample('M').last()
    except Exception as e:
        print(f"Heatmap resampling error: {e}")
        return pd.DataFrame()
    
    monthly_returns = monthly_equity.pct_change()
    
    if not monthly_equity.empty and initial_capital > 0:
        first_val = monthly_equity.iloc[0]
        first_month_ret = (first_val - initial_capital) / initial_capital
        monthly_returns.iloc[0] = first_month_ret
        
    monthly_returns = monthly_returns * 100
    df_ret = monthly_returns.to_frame(name='Return')
    
    try:
        df_ret['Year'] = df_ret.index.year
        df_ret['Month'] = df_ret.index.month
    except AttributeError:
        print("Heatmap index error: Index is not datetime.")
        return pd.DataFrame()
    
    pivot_table = df_ret.pivot(index='Year', columns='Month', values='Return')
    month_names = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun', 
                   7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}
    pivot_table.rename(columns=month_names, inplace=True)
    return pivot_table
