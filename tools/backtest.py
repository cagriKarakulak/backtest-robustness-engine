# -*- coding: utf-8 -*-

import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import pandas as pd
import warnings
import urllib3

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=RuntimeWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
pd.options.mode.chained_assignment = None

from config.config import BacktestConfig
from core.data import DataManager
from core.engine import BacktestEngine
from analysis.reporting import generate_report, plot_results
from analysis.replay import export_replay_data

if __name__ == "__main__":
    config = BacktestConfig()
    dm = DataManager(config)
    
    all_ind, all_fund, m_times, valid = dm.prepare_data()
    
    # --- IS/OOS Split Mode ---
    if config.system.enable_is_oos_split:
        split_pct = config.system.is_oos_split_pct / 100.0
        split_bar = int(len(m_times) * split_pct)
        warmup_bars = config.strategy.minimum_bars_required
        
        print(f"\n{'='*60}")
        print(f"IS/OOS SPLIT MODE ENABLED")
        print(f"Total bars: {len(m_times)}, IS: {split_bar} bars ({config.system.is_oos_split_pct:.0f}%), OOS: {len(m_times) - split_bar} bars ({100 - config.system.is_oos_split_pct:.0f}%)")
        print(f"OOS warmup: {warmup_bars} bars (minimum_bars_required)")
        print(f"{'='*60}\n")
        
        temp_engine = BacktestEngine(config, dm)
        _, full_fund = temp_engine.precalculate_masks(all_ind, all_fund, m_times, valid)
        
        is_fund = {i: full_fund[i] for i in range(split_bar) if i in full_fund}
        oos_fund = {i - split_bar: full_fund[i] for i in range(split_bar, len(m_times)) if i in full_fund}

        # --- IS (In-Sample) Backtest ---
        print(f"{'='*60}")
        print(f"PHASE 1: IN-SAMPLE (IS) BACKTEST")
        print(f"{'='*60}")
        is_timestamps = m_times[:split_bar]
        
        engine_is = BacktestEngine(config, dm)
        is_eq_curve, is_tdf, is_final_eq, is_tot_fund, is_wipe_reason, is_corr_log = engine_is.run(
            all_ind, all_fund, is_timestamps, valid,
            precalc_funding_map=is_fund
        )
        
        # --- OOS (Out-of-Sample) Backtest ---
        print(f"\n{'='*60}")
        print(f"PHASE 2: OUT-OF-SAMPLE (OOS) BACKTEST")
        print(f"{'='*60}")
        oos_timestamps = m_times[split_bar:]
        
        engine_oos = BacktestEngine(config, dm)
        oos_eq_curve, oos_tdf, oos_final_eq, oos_tot_fund, oos_wipe_reason, oos_corr_log = engine_oos.run(
            all_ind, all_fund, oos_timestamps, valid,
            precalc_funding_map=oos_fund,
            oos_warmup_bars=warmup_bars
        )
        
        print(f"\n{'='*60}")
        print(f"IS/OOS RESULTS SUMMARY")
        print(f"{'='*60}")
        if is_eq_curve is not None and not is_eq_curve.empty:
            is_ret = ((is_eq_curve.iloc[-1] / config.risk.initial_capital) - 1) * 100
            print(f"IS  Final Equity: ${is_eq_curve.iloc[-1]:,.2f} (Return: {is_ret:.2f}%)")
        if oos_eq_curve is not None and not oos_eq_curve.empty:
            oos_ret = ((oos_eq_curve.iloc[-1] / config.risk.initial_capital) - 1) * 100
            print(f"OOS Final Equity: ${oos_eq_curve.iloc[-1]:,.2f} (Return: {oos_ret:.2f}%)")
        
        eq_curve = is_eq_curve
        tdf = is_tdf
        tot_fund = is_tot_fund
        wipe_reason = is_wipe_reason
        corr_log = is_corr_log
        
        if config.system.generate_report_file:
            try:
                generate_report(eq_curve, tdf, config.risk.initial_capital, valid, config.data.interval, config.risk.leverage_long, config.risk.leverage_short, config.system.report_filename, tot_fund, market_data_arrays=all_ind, timestamps=m_times, config=config, wipe_reason=wipe_reason, correlation_log=corr_log,
                    is_oos_data={
                        'is_equity_curve': is_eq_curve,
                        'is_trades_df': is_tdf,
                        'oos_equity_curve': oos_eq_curve,
                        'oos_trades_df': oos_tdf,
                        'is_pct': config.system.is_oos_split_pct,
                        'oos_pct': 100 - config.system.is_oos_split_pct,
                        'oos_warmup_bars': warmup_bars,
                        'is_total_funding': is_tot_fund,
                        'oos_total_funding': oos_tot_fund,
                    }
                )
            except Exception as e:
                import traceback
                print("\nERROR IN generate_report:")
                traceback.print_exc()
        
        if config.system.generate_plot_file:
            try:
                plot_results(eq_curve, valid, config.data.interval, f"{config.risk.leverage_long}L/{config.risk.leverage_short}S", config.system.plot_filename, config.risk.initial_capital, market_data_arrays=all_ind, timestamps=m_times, trades_df=tdf, equity_curve_log_scale=config.system.equity_curve_log_scale)
            except Exception as e:
                import traceback
                print("\nERROR IN plot_results:")
                traceback.print_exc()
                
        if getattr(config.system, 'generate_replay_data', True):
            try:
                export_replay_data(all_ind, tdf, m_times, valid, config)
            except Exception as e:
                import traceback
                print("\nERROR IN export_replay_data:")
                traceback.print_exc()
    
    else:
        engine = BacktestEngine(config, dm)
        eq_curve, tdf, final_eq, tot_fund, wipe_reason, corr_log = engine.run(all_ind, all_fund, m_times, valid)

        if eq_curve is not None and not eq_curve.empty:
            print("\nBacktest completed. Processing results...")
            
            if config.system.generate_report_file:
                try:
                    generate_report(eq_curve, tdf, config.risk.initial_capital, valid, config.data.interval, config.risk.leverage_long, config.risk.leverage_short, config.system.report_filename, tot_fund, market_data_arrays=all_ind, timestamps=m_times, config=config, wipe_reason=wipe_reason, correlation_log=corr_log)
                except Exception as e:
                    import traceback
                    print("\nERROR IN generate_report:")
                    traceback.print_exc()
            
            if config.system.generate_plot_file:
                try:
                    plot_results(eq_curve, valid, config.data.interval, f"{config.risk.leverage_long}L/{config.risk.leverage_short}S", config.system.plot_filename, config.risk.initial_capital, market_data_arrays=all_ind, timestamps=m_times, trades_df=tdf, equity_curve_log_scale=config.system.equity_curve_log_scale)
                except Exception as e:
                    import traceback
                    print("\nERROR IN plot_results:")
                    traceback.print_exc()

            if getattr(config.system, 'generate_replay_data', True):
                try:
                    export_replay_data(all_ind, tdf, m_times, valid, config)
                except Exception as e:
                    import traceback
                    print("\nERROR IN export_replay_data:")
                    traceback.print_exc()
            
    print("\nAll portfolio backtesting processes are complete.")
    try:
        import winsound
        winsound.Beep(1000, 300)
        winsound.Beep(1200, 300)
        winsound.Beep(1000, 300)
    except Exception:
        pass
