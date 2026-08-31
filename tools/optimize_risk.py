# -*- coding: utf-8 -*-

import sys
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
import os
import time
from datetime import datetime, timezone
import numpy as np
import optuna
import winsound
import warnings
import argparse
import subprocess
import pickle
from tqdm import tqdm

warnings.filterwarnings("ignore", message="no explicit representation of timezones available for np.datetime64")

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from config.config import BacktestConfig
from core.data import DataManager
from core.engine import BacktestEngine

optuna.logging.set_verbosity(optuna.logging.ERROR)

MAX_DD_LIMIT = 0.35
STORAGE_NAME = "sqlite:///risk_optimization.db"
FAST_CACHE_PATH = os.path.join(parent_dir, "data_cache", "worker_fast_cache.pkl")

def get_objective():
    """Loads fast cached data and returns Optuna objective function."""
    print("[WORKER] Loading fast cache from disk...")
    try:
        with open(FAST_CACHE_PATH, "rb") as f:
            cache_data = pickle.load(f)
    except Exception as e:
        print(f"[WORKER ERROR] Failed to load cache: {e}")
        sys.exit(1)
        
    all_ind = cache_data['all_ind']
    all_fund = cache_data['all_fund']
    timestamps_to_use = cache_data['timestamps_to_use']
    valid = cache_data['valid']
    precalc_funding_map = cache_data['precalc_funding_map']
    
    config = BacktestConfig()
    config.system.generate_report_file = False
    config.system.generate_plot_file = False
    config.system.generate_replay_data = False
    config.system.generate_trade_log = False
    config.system.generate_trades_market_conditions = False
    dm = DataManager(config)
    
    def objective(trial):
        trial_config = BacktestConfig()
        trial_config.data.symbols_to_test = valid.copy() if hasattr(valid, 'copy') else list(valid)
        trial_config.system.generate_report_file = False
        trial_config.system.generate_plot_file = False
        trial_config.system.generate_replay_data = False
        trial_config.system.generate_trade_log = False
        trial_config.system.generate_trades_market_conditions = False
        
        risk_pct = trial.suggest_float('risk_per_trade_pct', 0.5, 3.0, step=0.25)
        tp_pct = trial.suggest_float('take_profit_pct', 2.0, 10.0, step=0.5)
        atr_sl_mult = trial.suggest_float('atr_sl_multiplier', 1.0, 4.0, step=0.5)
        
        trial_config.risk.default_settings['risk_per_trade_pct'] = risk_pct
        trial_config.exit.take_profit_pct = tp_pct
        trial_config.exit.atr_sl_multiplier = atr_sl_mult
        
        engine = BacktestEngine(trial_config, dm)
        eq_curve, trades_df, final_eq, tot_fund, wipe_reason, corr_log = engine.run(
            all_ind, all_fund, timestamps_to_use, valid,
            precalc_funding_map=precalc_funding_map
        )
        
        if wipe_reason or trades_df is None or len(trades_df) < 20:
            return -np.inf, -np.inf
            
        running_max = eq_curve.cummax()
        drawdowns = (running_max - eq_curve) / running_max
        max_dd = drawdowns.max()
        
        if max_dd > MAX_DD_LIMIT:
            return -np.inf, -np.inf
            
        days_duration = (eq_curve.index[-1] - eq_curve.index[0]).days
        years = days_duration / 365.25 if days_duration > 0 else 1.0
        cagr = ((final_eq / trial_config.risk.initial_capital) ** (1 / years)) - 1
        
        calmar = cagr / max_dd if max_dd > 0 else 0
        
        daily_eq = eq_curve.groupby(eq_curve.index.date).last()
        daily_returns = daily_eq.pct_change().dropna()
        mean_ret = daily_returns.mean()
        std_ret = daily_returns.std()
        sharpe = (mean_ret / std_ret) * np.sqrt(365) if std_ret > 0 else 0
        
        trial.set_user_attr('cagr', cagr * 100)
        trial.set_user_attr('max_dd', max_dd * 100)
        
        return calmar, sharpe

    return objective

def run_worker(n_trials):
    objective = get_objective()
    study = optuna.load_study(study_name="Risk_Optimization", storage=STORAGE_NAME)
    study.optimize(objective, n_trials=n_trials, n_jobs=1)

def run_master(n_trials, n_workers):
    print("=" * 80)
    print(f"RISK HYPERPARAMETER OPTIMIZER ({n_workers} WORKERS PARALLEL SIMULATION)")
    print("=" * 80)
    
    try:
        optuna.delete_study(study_name="Risk_Optimization", storage=STORAGE_NAME)
    except:
        pass
        
    study = optuna.create_study(
        directions=["maximize", "maximize"], 
        study_name="Risk_Optimization",
        storage=STORAGE_NAME
    )
    
    trials_per_worker = n_trials // n_workers
    remainder = n_trials % n_workers
    
    print("\n[INFO] Master is pre-fetching and preparing data to avoid worker collisions...")
    master_config = BacktestConfig()
    master_config.system.generate_report_file = False
    master_config.system.generate_plot_file = False
    master_config.system.generate_trade_log = False
    
    master_dm = DataManager(master_config)
    all_ind, all_fund, m_times, valid = master_dm.prepare_data()
    
    if master_config.system.enable_is_oos_split:
        split_pct = master_config.system.is_oos_split_pct / 100.0
        split_bar = int(len(m_times) * split_pct)
        timestamps_to_use = m_times[:split_bar]
    else:
        timestamps_to_use = m_times
        
    engine_precalc = BacktestEngine(master_config, master_dm)
    _, precalc_funding_map = engine_precalc.precalculate_masks(
        all_ind, all_fund, timestamps_to_use, valid
    )
    
    cache_data = {
        'all_ind': all_ind,
        'all_fund': all_fund,
        'timestamps_to_use': timestamps_to_use,
        'valid': valid,
        'precalc_funding_map': precalc_funding_map
    }
    
    os.makedirs(os.path.dirname(FAST_CACHE_PATH), exist_ok=True)
    with open(FAST_CACHE_PATH, "wb") as f:
        pickle.dump(cache_data, f)
        
    print(f"[INFO] Data cached successfully to {FAST_CACHE_PATH}.")
    print(f"\n[INFO] Starting {n_workers} background workers for {n_trials} total trials...")
    
    processes = []
    python_exe = sys.executable
    script_path = os.path.abspath(__file__)
    
    results_dir = os.path.join(parent_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    for i in range(n_workers):
        worker_trials = trials_per_worker + (1 if i < remainder else 0)
        cmd = [python_exe, script_path, '--worker', '--trials', str(worker_trials)]
        
        log_file = open(os.path.join(results_dir, f'worker_{i}.log'), 'w')
        p = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        processes.append((p, log_file))
        
    print("[INFO] Workers are running. Monitoring progress...\n")
    
    with tqdm(total=n_trials, desc="Optimizing Risk", unit="trial") as pbar:
        while True:
            try:
                curr_study = optuna.load_study(study_name="Risk_Optimization", storage=STORAGE_NAME)
                completed = len([t for t in curr_study.trials if t.state.is_finished()])
                
                if completed > pbar.n:
                    pbar.update(completed - pbar.n)
                
                if completed >= n_trials or all(p[0].poll() is not None for p in processes):
                    pbar.n = completed
                    pbar.refresh()
                    break
            except Exception:
                pass
                
            time.sleep(2.0)
            
    print("\nOptimization completed.")
    
    for p, f in processes:
        try:
            f.close()
        except:
            pass
            
    curr_study = optuna.load_study(study_name="Risk_Optimization", storage=STORAGE_NAME)
    valid_trials = [t for t in curr_study.trials if t.values is not None and t.values[0] != -np.inf]
    
    if not valid_trials:
        print("No valid configurations found (all exceeded Max DD limit or failed).")
        return
        
    calmar_ratios = np.array([t.values[0] for t in valid_trials])
    sharpe_ratios = np.array([t.values[1] for t in valid_trials])
    
    c_min, c_max = np.min(calmar_ratios), np.max(calmar_ratios)
    s_min, s_max = np.min(sharpe_ratios), np.max(sharpe_ratios)
    
    combined_scores = []
    for t in valid_trials:
        c_val = t.values[0]
        s_val = t.values[1]
        
        c_norm = (c_val - c_min) / (c_max - c_min + 1e-9)
        s_norm = (s_val - s_min) / (s_max - s_min + 1e-9)
        score = c_norm + s_norm
        
        combined_scores.append({
            'trial': t,
            'score': score,
            'calmar': c_val,
            'sharpe': s_val,
            'cagr': t.user_attrs.get('cagr', 0),
            'max_dd': t.user_attrs.get('max_dd', 0)
        })
        
    combined_scores.sort(key=lambda x: x['score'], reverse=True)
    
    unique_scores = []
    seen_params = set()
    for item in combined_scores:
        p = item['trial'].params
        param_key = (p.get('risk_per_trade_pct'), p.get('take_profit_pct'), p.get('atr_sl_multiplier'))
        if param_key not in seen_params:
            seen_params.add(param_key)
            unique_scores.append(item)
            
    combined_scores = unique_scores
    
    report_gen_time = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    result_str = "\n" + "=" * 95 + "\n"
    result_str += f"TOP 10 CONFIGURATIONS BY COMBINED SCORE (Normalized Calmar + Sharpe) [Max DD <= {MAX_DD_LIMIT*100:.0f}%]\n"
    result_str += "=" * 95 + "\n"
    result_str += f"Generated: {report_gen_time}\n"
    result_str += f"{'Risk %':<10} | {'Take Profit %':<14} | {'ATR SL Mult':<12} | {'Score':<8} | {'Calmar':<8} | {'Sharpe':<8} | {'Max DD':<8} | {'CAGR':<8}\n"
    result_str += "-" * 95 + "\n"
    
    for item in combined_scores[:10]:
        t = item['trial']
        p = t.params
        r_p = p.get('risk_per_trade_pct', 0.0)
        tp_p = p.get('take_profit_pct', 0.0)
        sl_m = p.get('atr_sl_multiplier', 0.0)
        result_str += f"{r_p:>8.2f}% | {tp_p:>12.2f}% | {sl_m:>10.2f}x | {item['score']:>8.2f} | {item['calmar']:>8.2f} | {item['sharpe']:>8.2f} | {-item['max_dd']:>7.2f}% | {item['cagr']:>7.2f}%\n"
        
    result_str += "\nNote: Optimization performed via full backtest engine execution with active risk filters.\n"
    
    print(result_str)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(results_dir, exist_ok=True)
    result_file = os.path.join(results_dir, f'risk_optimization_{timestamp}.txt')
    with open(result_file, "w", encoding="utf-8") as f:
        f.write(result_str)
    print(f"\nResults successfully saved to '{result_file}'.")
    
    try:
        winsound.Beep(1000, 1000)
    except Exception:
        pass

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Optuna Risk Optimizer")
    parser.add_argument('--worker', action='store_true', help='Run in worker mode')
    parser.add_argument('--trials', type=int, default=500, help='Number of trials')
    parser.add_argument('--workers', type=int, default=8, help='Number of parallel workers')
    
    args = parser.parse_args()
    
    if args.worker:
        run_worker(args.trials)
    else:
        run_master(args.trials, args.workers)
