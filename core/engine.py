# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
import time
import matplotlib.pyplot as plt
import seaborn as sns
import codecs
from core.portfolio import Portfolio
from core.strategy import Strategy
from core.risk import RiskManager
from analysis.stats import *
from analysis.reporting import *

class BacktestEngine:
    def __init__(self, config, data_manager):
        self.config = config
        self.dm = data_manager
        self.portfolio = Portfolio(config)
        self.strategy = Strategy(config)
        self.risk_manager = RiskManager(config)

    def precalculate_masks(self, all_indicator_data, all_funding_rates, all_timestamps, valid_symbols):
        master_index = pd.Index(all_timestamps)
        funding_events_map = {i: [] for i in range(len(all_timestamps))}
        for symbol in valid_symbols:
            df_fund = all_funding_rates.get(symbol)
            if df_fund is not None and not df_fund.empty:
                idxs = master_index.searchsorted(df_fund.index)
                for f_idx, master_idx in enumerate(idxs):
                    if master_idx > 0 and master_idx < len(master_index):
                        f_time = df_fund.index[f_idx]
                        if master_index[master_idx-1] < f_time <= master_index[master_idx]:
                            funding_events_map[master_idx].append({'symbol': symbol, 'rate': df_fund['fundingRate'].iloc[f_idx], 'time': f_time})

        return None, funding_events_map

    def run(self, all_indicator_data, all_funding_rates, all_timestamps, valid_symbols, precalc_dynamic_mask=None, precalc_funding_map=None, historical_equity=None, oos_warmup_bars=0):
        if precalc_dynamic_mask is None and precalc_funding_map is None:
            print(f"Starting OPTIMIZED PORTFOLIO backtest for: {', '.join(valid_symbols)}...")
        
        start_time = time.time()
        
        # --- Pre-allocation: Pass num_bars to Portfolio ---
        num_bars = len(all_timestamps)
        self.portfolio = Portfolio(self.config, num_bars=num_bars, historical_equity=historical_equity)
        
        market_data_arrays = {}
        master_index = pd.Index(all_timestamps)
        for symbol in valid_symbols:
            df_aligned = all_indicator_data[symbol].reindex(master_index)
            is_missing = df_aligned['Close'].isna()
            df_aligned.ffill(inplace=True)
            if is_missing.any():
                df_aligned.loc[is_missing, 'Open'] = df_aligned.loc[is_missing, 'Close']
                df_aligned.loc[is_missing, 'High'] = df_aligned.loc[is_missing, 'Close']
                df_aligned.loc[is_missing, 'Low'] = df_aligned.loc[is_missing, 'Close']
                df_aligned.loc[is_missing, 'Volume'] = 0.0
                if 'Quote_asset_volume' in df_aligned.columns:
                    df_aligned.loc[is_missing, 'Quote_asset_volume'] = 0.0
                
            end_time = all_indicator_data[symbol].index[-1]
            is_live_arr = (master_index <= end_time)

            if all_funding_rates and symbol in all_funding_rates and all_funding_rates[symbol] is not None and not all_funding_rates[symbol].empty:
                fund_series = all_funding_rates[symbol]['fundingRate']
                fund_series = fund_series.loc[~fund_series.index.duplicated(keep='last')]
                df_fund_aligned = fund_series.reindex(master_index, method='ffill').fillna(0.0).values
            else:
                df_fund_aligned = np.zeros(len(master_index))

            sym_arrs = {col: df_aligned[col].values for col in df_aligned.columns}
            sym_arrs['funding_rate'] = df_fund_aligned
            sym_arrs['is_live'] = is_live_arr
            market_data_arrays[symbol] = sym_arrs

        if precalc_funding_map is not None:
            funding_events_map = precalc_funding_map
        else:
            funding_events_map = {i: [] for i in range(len(all_timestamps))}
            for symbol in valid_symbols:
                df_fund = all_funding_rates.get(symbol)
                if df_fund is not None and not df_fund.empty:
                    idxs = master_index.searchsorted(df_fund.index)
                    for f_idx, master_idx in enumerate(idxs):
                        if master_idx > 0 and master_idx < len(master_index):
                            f_time = df_fund.index[f_idx]
                            if master_index[master_idx-1] < f_time <= master_index[master_idx]:
                                funding_events_map[master_idx].append({'symbol': symbol, 'rate': df_fund['fundingRate'].iloc[f_idx], 'time': f_time})

        if precalc_funding_map is not None:
            funding_events_map = precalc_funding_map
        else:
            funding_events_map = {i: [] for i in range(len(all_timestamps))}
            for symbol in valid_symbols:
                df_fund = all_funding_rates.get(symbol)
                if df_fund is not None and not df_fund.empty:
                    idxs = master_index.searchsorted(df_fund.index)
                    for f_idx, master_idx in enumerate(idxs):
                        if master_idx > 0 and master_idx < len(master_index):
                            f_time = df_fund.index[f_idx]
                            if master_index[master_idx-1] < f_time <= master_index[master_idx]:
                                funding_events_map[master_idx].append({'symbol': symbol, 'rate': df_fund['fundingRate'].iloc[f_idx], 'time': f_time})

        pos = {s: 0 for s in valid_symbols}
        trades = {s: {} for s in valid_symbols}
        history = {s: [] for s in valid_symbols}
        cooldowns = {s: -1 for s in valid_symbols}
        open_positions_set = set()
        
        parsed_filter_date = pd.to_datetime(self.config.data.filtered_date_str, utc=True) if getattr(self.config.data, 'filtered_date_str', None) else None
        
        volume_rank_multiplier_map = {sym: np.ones(len(all_timestamps)) for sym in valid_symbols}
        symbol_settings_map = {sym: self.config.get_symbol_settings(sym) for sym in valid_symbols}
        
        log_file_path = getattr(self.config.system, 'trade_log_filename', 'trade_log.txt')
        if not log_file_path:
            log_file_path = 'trade_log.txt'
        os.makedirs(os.path.dirname(os.path.abspath(log_file_path)), exist_ok=True)
        
        with codecs.open(log_file_path, 'w', encoding='utf-8') as trade_log_file:
            trade_log_file.write(f"=== BACKTEST EXECUTION LOG STARTED AT {datetime.now(timezone.utc)} ===\n\n")
            
            universe_symbols_per_bar = {i: list(valid_symbols) for i in range(len(all_timestamps))}
            
            initial_date = all_timestamps[0] - timedelta(microseconds=1)
            if self.portfolio._num_bars > 0:
                self.portfolio.dates_over_time[0] = np.datetime64(initial_date)
            else:
                self.portfolio.dates_over_time = [initial_date]
            
            last_closed_trade_dt = all_timestamps[0]
            anti_inactivity_active_symbol = None
            wipe_reason = None
            
            # --- Pre-cache config flags for hot loop performance ---
            _cfg_enable_take_profit = self.config.exit.enable_take_profit
            _cfg_leverage_long = self.config.risk.leverage_long
            _cfg_leverage_short = self.config.risk.leverage_short
            _cfg_maintenance_margin_rate = self.config.system.maintenance_margin_rate
            _cfg_commission_rate = self.config.system.commission_rate
            _cfg_max_open_positions = self.config.strategy.max_open_positions
            _cfg_min_position_size_threshold = self.config.system.min_position_size_threshold
            _cfg_enable_prop_firm_mode = getattr(self.config.system, 'enable_prop_firm_mode', False)
            _cfg_prop_swing_upgrade = getattr(self.config.system, 'prop_swing_upgrade', True)
            _cfg_prop_challenge_type = getattr(self.config.system, 'prop_challenge_type', '2-step')
            _cfg_prop_max_dd_limit = getattr(self.config.system, 'prop_max_dd_pct', 10.0) / 100.0
            _cfg_prop_daily_dd_limit = getattr(self.config.system, 'prop_daily_dd_pct', 5.0) / 100.0
            _cfg_prop_daily_profit_cap = getattr(self.config.system, 'prop_daily_profit_cap_pct', 3.5) / 100.0
            _cfg_prop_initial_cap = float(self.config.risk.initial_capital)

            _cfg_enable_pdg = getattr(self.config.filters, 'enable_prop_drawdown_gate', False)
            _cfg_enable_ldf = getattr(self.config.filters, 'enable_linear_drawdown_filter', False)
            _cfg_interval = self.config.data.interval
            _cfg_generate_trade_log = self.config.system.generate_trade_log
            
            _portfolio = self.portfolio
            _strategy = self.strategy
            _min_bars_cfg = self.config.strategy.minimum_bars_required if getattr(self.config.strategy, 'enable_minimum_bar_rule', True) else 0
            _warmup_bars = max(oos_warmup_bars, _min_bars_cfg)

            # --- Prop Firm Evaluation Tracker ---
            prop_evaluation = {
                'challenge_type': _cfg_prop_challenge_type,
                'swing_upgrade': _cfg_prop_swing_upgrade,
                'initial_capital': _cfg_prop_initial_cap,
                'phase1_target_pct': getattr(self.config.system, 'prop_phase1_target_pct', 10.0),
                'phase2_target_pct': getattr(self.config.system, 'prop_phase2_target_pct', 5.0),
                'min_trading_days': getattr(self.config.system, 'prop_min_trading_days', 5),
                'current_phase': 1,
                'phase1_start_dt': all_timestamps[0],
                'phase1_pass_dt': None,
                'phase1_trading_days': 0,
                'phase1_trades_count': 0,
                'phase2_start_dt': None,
                'phase2_pass_dt': None,
                'phase2_trading_days': 0,
                'phase2_trades_count': 0,
                'funded_start_dt': None,
                'total_payouts_usd': 0.0,
                'payout_count': 0,
                'fee_refunded': False,
                'consistency_violations': 0,
                'max_single_trade_loss_pct': 0.0,
                'max_prop_dd_seen': 0.0,
                'max_daily_dd_seen': 0.0,
                'active_trading_days': set(),
                'daily_pnls': {},
                'completed_challenges': [],
            }
            self.prop_evaluation = prop_evaluation
            self.portfolio.prop_evaluation = prop_evaluation

            current_cal_day = None
            day_start_equity = _cfg_prop_initial_cap
            daily_high_equity = _cfg_prop_initial_cap
            daily_profit_cap_active = False
            active_challenge = None
            
            num_bars = len(all_timestamps)
            for i in range(1, num_bars):
                current_date = all_timestamps[i]
                bar_cal_date = current_date.date()

                _portfolio.process_cash_flow(current_date, trade_log_file)
                
                open_unrealized_pnl = 0.0
                for symbol in open_positions_set:
                    prev_close = market_data_arrays[symbol]['Close'][i-1]
                    if not np.isnan(prev_close):
                        entry = trades[symbol]['avg_entry_price']
                        open_unrealized_pnl += (prev_close - entry if pos[symbol] == 1 else entry - prev_close) * trades[symbol]['size']
                            
                current_equity_for_entry = _portfolio.cash + _portfolio.total_margin_used + open_unrealized_pnl
                realized_equity = _portfolio.get_realized_equity()

                # Daily boundary and PnL tracking (UTC 00:00)
                if bar_cal_date != current_cal_day:
                    if current_cal_day is not None and _cfg_enable_prop_firm_mode:
                        day_pnl = current_equity_for_entry - day_start_equity
                        prop_evaluation['daily_pnls'][current_cal_day] = day_pnl
                        phase_target_usd = _cfg_prop_initial_cap * (prop_evaluation['phase1_target_pct'] / 100.0)
                        if phase_target_usd > 0 and day_pnl > (0.40 * phase_target_usd):
                            prop_evaluation['consistency_violations'] += 1
                            if trade_log_file:
                                trade_log_file.write(f"WARNING {current_date}: Day {current_cal_day} profit (${day_pnl:,.2f}) exceeded 40% of target (${phase_target_usd*0.4:,.2f}) - Consistency Rule Alert!\n")
                    
                    current_cal_day = bar_cal_date
                    day_start_equity = current_equity_for_entry
                    daily_high_equity = current_equity_for_entry
                    daily_profit_cap_active = False
                
                bar_start_risk_bearing_count = self.risk_manager.count_risk_bearing_positions(pos, trades, market_data_arrays, i, open_positions_set)
                current_risk_bearing_count = bar_start_risk_bearing_count
                pdg_mult_bar = self.risk_manager.get_proportional_drawdown_multiplier(_portfolio)
                ldf_mult_bar = self.risk_manager.get_linear_drawdown_multiplier(_portfolio)
                
                base_mult_str_parts = []
                if _cfg_enable_pdg and pdg_mult_bar != 1.0:
                    base_mult_str_parts.append(f"PDG: {pdg_mult_bar:.2f}x")
                if _cfg_enable_ldf and ldf_mult_bar != 1.0:
                    base_mult_str_parts.append(f"LDF: {ldf_mult_bar:.2f}x")
                
                self._process_funding_fees(i, funding_events_map, open_positions_set, market_data_arrays, pos, trades, trade_log_file)

                # Prop Firm Standard Model: Mandatory weekend close (Friday evening)
                if _cfg_enable_prop_firm_mode and not _cfg_prop_swing_upgrade:
                    is_friday_close = (current_date.weekday() == 4 and current_date.hour >= 20)
                    if is_friday_close and open_positions_set:
                        for sym_wknd in list(open_positions_set):
                            c_p = market_data_arrays[sym_wknd]['Close'][i]
                            tr_wk = trades[sym_wknd]
                            pos_side_wk = pos[sym_wknd]
                            final_leg_pnl = ((c_p - tr_wk['avg_entry_price'] if pos_side_wk == 1 else tr_wk['avg_entry_price'] - c_p) * tr_wk['size']) - (tr_wk['size'] * c_p * _cfg_commission_rate)
                            partial_pnl = tr_wk.get('realized_partial_pnl', 0.0)
                            margin_rel = tr_wk['total_usdt_used']
                            _portfolio.cash += margin_rel + final_leg_pnl
                            _portfolio.total_margin_used -= margin_rel
                            
                            comm_entry = tr_wk.get('total_commission_entry', 0.0)
                            consumed_comm_entry = tr_wk.get('consumed_commission_entry', 0.0)
                            remaining_comm_entry = comm_entry - consumed_comm_entry
                            
                            total_funding = tr_wk.get('accumulated_funding_fees', 0.0)
                            consumed_funding = tr_wk.get('consumed_funding_fees', 0.0)
                            remaining_funding = total_funding - consumed_funding
                            
                            net_pnl = partial_pnl + final_leg_pnl - remaining_comm_entry - remaining_funding
                            init_margin = tr_wk.get('initial_margin', margin_rel)
                            
                            tr_wk.update({'exit_dt': current_date, 'exit_price': c_p, 'pnl': net_pnl, 'commission_exit': tr_wk['size'] * c_p * _cfg_commission_rate, 'exit_reason': 'Weekend Close (Prop Firm Rule)', 'symbol': sym_wknd, 'is_risk_free': net_pnl > 0, 'pnl_percentage': (net_pnl / init_margin) * 100 if init_margin > 0 else 0})
                            _portfolio.trades.append(tr_wk)
                            history[sym_wknd].append({'pnl': net_pnl, 'exit_reason': 'Weekend Close (Prop Firm Rule)'})
                            trade_log_file.write(f"{tr_wk.get('trade_number', '?')}) {current_date}: [{sym_wknd}] WEEKEND CLOSE {tr_wk['type']} @ {c_p:.4f}. Net PnL: {net_pnl:.2f}. Free Cash: {_portfolio.cash:.2f}\n")
                            pos[sym_wknd] = 0
                            trades[sym_wknd] = {}
                            open_positions_set.remove(sym_wknd)

                # Process open positions first (freeing up slots), then potential new candidates
                symbols_to_process = list(open_positions_set) + [s for s in universe_symbols_per_bar[i] if s not in open_positions_set]

                for symbol in symbols_to_process:
                    sym_data = market_data_arrays[symbol]
                    if np.isnan(sym_data['Close'][i]): continue
                    
                    if not sym_data['is_live'][i]:
                        if pos[symbol] == 0:
                            for future_i in range(i, num_bars):
                                if symbol in universe_symbols_per_bar[future_i]:
                                    universe_symbols_per_bar[future_i].remove(symbol)
                            continue
                    
                    # Strategy State Update Hook (Optional)
                    if hasattr(_strategy, 'update_state'):
                        _strategy.update_state(
                            symbol, sym_data, i, pos[symbol], trades.get(symbol, {})
                        )

                    closed_this_bar = False
                    just_entered = False
                    
                    # Warmup: Skip entries during initial N warmup bars
                    if i <= _warmup_bars:
                        pass
                    else:
                        current_risk_bearing_count, just_entered = self._process_entries(
                            i, current_date, symbol, sym_data, pos, trades, open_positions_set, 
                            market_data_arrays, current_risk_bearing_count, cooldowns, 
                            parsed_filter_date, volume_rank_multiplier_map, 
                            trade_log_file, symbol_settings_map, base_mult_str_parts, current_equity_for_entry, closed_this_bar, 0, bar_start_risk_bearing_count,
                            daily_profit_cap_active=daily_profit_cap_active
                        )
                    
                    closed_direction = 0
                    if pos[symbol] != 0:
                        closed_this_bar, current_risk_bearing_count, last_closed_trade_dt, anti_inactivity_active_symbol, closed_direction = self._process_exits(
                            i, current_date, symbol, sym_data, pos, trades, open_positions_set, 
                            just_entered, trade_log_file, universe_symbols_per_bar, 
                            history, cooldowns, current_risk_bearing_count, num_bars, last_closed_trade_dt, anti_inactivity_active_symbol
                        )
                        if self.portfolio.cash <= 0 and self.portfolio.total_margin_used <= 0: break
                        
                    if closed_this_bar and pos[symbol] == 0 and i > _warmup_bars:
                        current_risk_bearing_count, _ = self._process_entries(
                            i, current_date, symbol, sym_data, pos, trades, open_positions_set, 
                            market_data_arrays, current_risk_bearing_count, cooldowns, 
                            parsed_filter_date, volume_rank_multiplier_map, 
                            trade_log_file, symbol_settings_map, base_mult_str_parts, current_equity_for_entry, closed_this_bar, closed_direction, bar_start_risk_bearing_count,
                            daily_profit_cap_active=daily_profit_cap_active
                        )
                        if self.portfolio.cash <= 0 and self.portfolio.total_margin_used <= 0: break

                # Prop Firm Inactivity Check (30 days inactivity limit)
                if self.config.system.enable_prop_firm_mode and self.portfolio.cash > 0:
                    if len(open_positions_set) > 0 or i <= _warmup_bars or (parsed_filter_date and current_date < parsed_filter_date):
                        last_closed_trade_dt = current_date
                    else:
                        days_since_last_close = (current_date - last_closed_trade_dt).days
                        if days_since_last_close >= 30:
                            self.portfolio.cash = 0
                            self.portfolio.total_margin_used = 0
                            wipe_reason = "Prop Firm Inactivity Limit (30 Days without closed trade or open position)"
                            trade_log_file.write(f"{current_date}: {wipe_reason}. STOPPING BACKTEST.\n")
                            break
                
                end_of_bar_unrealized_pnl = 0.0
                for symbol in open_positions_set:
                    c_close = market_data_arrays[symbol]['Close'][i]
                    if not np.isnan(c_close):
                        entry = trades[symbol]['avg_entry_price']
                        end_of_bar_unrealized_pnl += (c_close - entry if pos[symbol] == 1 else entry - c_close) * trades[symbol]['size']
                _portfolio.log_equity(current_date, end_of_bar_unrealized_pnl)
                
                # --- Prop Firm Real-Time Drawdown & Rule Evaluation ---
                if _cfg_enable_prop_firm_mode and _portfolio.cash > 0:
                    mark_equity = _portfolio.cash + _portfolio.total_margin_used + end_of_bar_unrealized_pnl
                    daily_high_equity = max(daily_high_equity, mark_equity)
                    
                    # Rule 3.1: Static Max Drawdown Limit
                    static_dd = (_cfg_prop_initial_cap - mark_equity) / _cfg_prop_initial_cap
                    if static_dd > prop_evaluation['max_prop_dd_seen']:
                        prop_evaluation['max_prop_dd_seen'] = static_dd
                        
                    if static_dd >= _cfg_prop_max_dd_limit:
                        wipe_reason = f"Prop Firm Rule Breach: Max Static Drawdown ({_cfg_prop_max_dd_limit*100:.1f}%) Exceeded! Equity dropped to ${mark_equity:,.2f}"
                        trade_log_file.write(f"\n{'!'*80}\n{current_date}: {wipe_reason}\n{'!'*80}\n")
                        _portfolio.cash = 0
                        _portfolio.total_margin_used = 0
                        break

                    # Rule 3.2: Daily Drawdown Limit
                    if _cfg_prop_swing_upgrade:
                        daily_dd = (day_start_equity - mark_equity) / day_start_equity if day_start_equity > 0 else 0.0
                    else:
                        daily_dd = (daily_high_equity - mark_equity) / daily_high_equity if daily_high_equity > 0 else 0.0

                    if daily_dd > prop_evaluation['max_daily_dd_seen']:
                        prop_evaluation['max_daily_dd_seen'] = daily_dd
                        
                    if daily_dd >= _cfg_prop_daily_dd_limit:
                        mode_str = "Day-Start" if _cfg_prop_swing_upgrade else "Intraday Trailing"
                        wipe_reason = f"Prop Firm Rule Breach: Daily {mode_str} Drawdown ({_cfg_prop_daily_dd_limit*100:.1f}%) Exceeded! Daily Drop: {daily_dd*100:.2f}%"
                        trade_log_file.write(f"\n{'!'*80}\n{current_date}: {wipe_reason}\n{'!'*80}\n")
                        _portfolio.cash = 0
                        _portfolio.total_margin_used = 0
                        break

                    # Rule 3.4 Consistency Protection: 40% daily profit cap in evaluation phases
                    curr_phase = prop_evaluation['current_phase']
                    if curr_phase == 1:
                        p_target_usd = _cfg_prop_initial_cap * (prop_evaluation['phase1_target_pct'] / 100.0)
                        daily_cap_usd = p_target_usd * 0.38
                    elif curr_phase == 2:
                        p_target_usd = _cfg_prop_initial_cap * (prop_evaluation['phase2_target_pct'] / 100.0)
                        daily_cap_usd = p_target_usd * 0.38
                    else:
                        daily_cap_usd = _cfg_prop_initial_cap * (_cfg_prop_daily_profit_cap / 100.0)

                    day_profit_now = mark_equity - day_start_equity
                    if day_profit_now >= daily_cap_usd:
                        daily_profit_cap_active = True
                        
                        if curr_phase in [1, 2] and open_positions_set:
                            for sym_lock in list(open_positions_set):
                                c_p = market_data_arrays[sym_lock]['Close'][i]
                                tr_lk = trades[sym_lock]
                                pos_side_lk = pos[sym_lock]
                                final_leg_pnl = ((c_p - tr_lk['avg_entry_price'] if pos_side_lk == 1 else tr_lk['avg_entry_price'] - c_p) * tr_lk['size']) - (tr_lk['size'] * c_p * _cfg_commission_rate)
                                partial_pnl = tr_lk.get('realized_partial_pnl', 0.0)
                                margin_rel = tr_lk['total_usdt_used']
                                _portfolio.cash += margin_rel + final_leg_pnl
                                _portfolio.total_margin_used -= margin_rel
                                
                                comm_entry = tr_lk.get('total_commission_entry', 0.0)
                                consumed_comm_entry = tr_lk.get('consumed_commission_entry', 0.0)
                                remaining_comm_entry = comm_entry - consumed_comm_entry
                                
                                total_funding = tr_lk.get('accumulated_funding_fees', 0.0)
                                consumed_funding = tr_lk.get('consumed_funding_fees', 0.0)
                                remaining_funding = total_funding - consumed_funding
                                
                                net_pnl = partial_pnl + final_leg_pnl - remaining_comm_entry - remaining_funding
                                init_margin = tr_lk.get('initial_margin', margin_rel)
                                
                                tr_lk.update({'exit_dt': current_date, 'exit_price': c_p, 'pnl': net_pnl, 'commission_exit': tr_lk['size'] * c_p * _cfg_commission_rate, 'exit_reason': 'Consistency Profit Lock', 'symbol': sym_lock, 'is_risk_free': net_pnl > 0, 'pnl_percentage': (net_pnl / init_margin) * 100 if init_margin > 0 else 0})
                                _portfolio.trades.append(tr_lk)
                                history[sym_lock].append({'pnl': net_pnl, 'exit_reason': 'Consistency Profit Lock'})
                                trade_log_file.write(f"{tr_lk.get('trade_number', '?')}) {current_date}: [{sym_lock}] CONSISTENCY PROFIT LOCK {tr_lk['type']} @ {c_p:.4f}. Net PnL: {net_pnl:.2f}. Free Cash: {_portfolio.cash:.2f}\n")
                                pos[sym_lock] = 0
                                trades[sym_lock] = {}
                                open_positions_set.remove(sym_lock)

                    # --- Challenge Progression Tracking (Phase 1, Phase 2, Funded) ---
                    if len(open_positions_set) > 0:
                        prop_evaluation['active_trading_days'].add(bar_cal_date)
                        if prop_evaluation['current_phase'] == 2:
                            prop_evaluation.setdefault('phase2_active_days', set()).add(bar_cal_date)
                        elif prop_evaluation['current_phase'] == 3:
                            prop_evaluation.setdefault('funded_active_days', set()).add(bar_cal_date)

                    # Phase 1 Evaluation
                    if prop_evaluation['current_phase'] == 1:
                        p1_target = _cfg_prop_initial_cap * (1.0 + prop_evaluation['phase1_target_pct'] / 100.0)
                        p1_days = len(prop_evaluation['active_trading_days'])
                        if mark_equity >= p1_target and p1_days >= prop_evaluation['min_trading_days']:
                            prop_evaluation['phase1_pass_dt'] = current_date
                            prop_evaluation['phase1_trading_days'] = p1_days
                            prop_evaluation['phase1_trades_count'] = len(_portfolio.trades)
                            if prop_evaluation['challenge_type'] == '1-step':
                                prop_evaluation['current_phase'] = 3
                                prop_evaluation['funded_start_dt'] = current_date
                                prop_evaluation['funded_hwm'] = mark_equity
                                trade_log_file.write(f"\n{'*'*80}\n{current_date}: *** PROP 1-STEP CHALLENGE PASSED! ACCOUNT FUNDED! *** (Days: {p1_days}, Final Equity: ${mark_equity:,.2f})\n{'*'*80}\n")
                            else:
                                prop_evaluation['current_phase'] = 2
                                prop_evaluation['phase2_start_dt'] = current_date
                                prop_evaluation['phase2_base_equity'] = mark_equity
                                prop_evaluation['phase2_active_days'] = set()
                                day_start_equity = mark_equity
                                daily_high_equity = mark_equity
                                daily_profit_cap_active = False
                                trade_log_file.write(f"\n{'*'*80}\n{current_date}: *** PROP PHASE 1 PASSED! *** (Days: {p1_days}, Equity: ${mark_equity:,.2f}) -> ADVANCING TO PHASE 2\n{'*'*80}\n")

                    # Phase 2 Evaluation
                    elif prop_evaluation['current_phase'] == 2:
                        p2_base = prop_evaluation.get('phase2_base_equity', _cfg_prop_initial_cap)
                        p2_target = p2_base + (_cfg_prop_initial_cap * (prop_evaluation['phase2_target_pct'] / 100.0))
                        p2_days = len(prop_evaluation.get('phase2_active_days', set()))
                        if mark_equity >= p2_target and p2_days >= prop_evaluation['min_trading_days']:
                            prop_evaluation['phase2_pass_dt'] = current_date
                            prop_evaluation['phase2_trading_days'] = p2_days
                            prop_evaluation['phase2_trades_count'] = len(_portfolio.trades) - prop_evaluation['phase1_trades_count']
                            prop_evaluation['current_phase'] = 3
                            prop_evaluation['funded_start_dt'] = current_date
                            prop_evaluation['funded_hwm'] = mark_equity
                            day_start_equity = mark_equity
                            daily_high_equity = mark_equity
                            daily_profit_cap_active = False
                            trade_log_file.write(f"\n{'*'*80}\n{current_date}: *** PROP PHASE 2 PASSED! ACCOUNT FUNDED! *** (Days: {p2_days}, Equity: ${mark_equity:,.2f})\n{'*'*80}\n")

                    # Funded Account Payout Simulation
                    elif prop_evaluation['current_phase'] == 3:
                        if current_date.day == 1 and current_date.hour == 0:
                            hwm = prop_evaluation.get('funded_hwm', mark_equity)
                            profit = mark_equity - hwm
                            if profit >= (_cfg_prop_initial_cap * 0.01):
                                split = getattr(self.config.system, 'prop_profit_split_pct', 80.0) / 100.0
                                trader_split = profit * split
                                fee_ref = 0.0
                                if not prop_evaluation.get('fee_refunded', False):
                                    fee_ref = getattr(self.config.system, 'prop_fee_cost', 659.0)
                                    prop_evaluation['fee_refunded'] = True
                                payout_total = trader_split + fee_ref
                                prop_evaluation['total_payouts_usd'] += payout_total
                                prop_evaluation['payout_count'] += 1
                                prop_evaluation['funded_hwm'] = mark_equity
                                trade_log_file.write(f"{current_date}: [PROP PAYOUT #{prop_evaluation['payout_count']}] Trader Share ({split*100:.0f}%): ${trader_split:,.2f}" + (f" + Fee Refund: ${fee_ref:,.2f}" if fee_ref > 0 else "") + f" -> Total Paid: ${payout_total:,.2f}\n")

                    # --- Multi-Challenge Evaluation Pipeline Simulator ---
                    if i > _warmup_bars:
                        if active_challenge is None:
                            active_challenge = {
                                'id': len(prop_evaluation['completed_challenges']) + 1,
                                'start_dt': current_date,
                                'phase': 1,
                                'p1_start_dt': current_date,
                                'p1_days': set(),
                                'p1_start_trades': len(_portfolio.trades),
                                'p1_base_equity': mark_equity,
                                'p2_start_dt': None,
                                'p2_days': set(),
                                'p2_start_trades': 0,
                                'p2_base_equity': 0.0,
                                'status': 'IN_PROGRESS'
                            }
                        
                        if len(open_positions_set) > 0:
                            if active_challenge['phase'] == 1:
                                active_challenge['p1_days'].add(bar_cal_date)
                            elif active_challenge['phase'] == 2:
                                active_challenge['p2_days'].add(bar_cal_date)
                                
                        if active_challenge['phase'] == 1:
                            p1_gain = mark_equity - active_challenge['p1_base_equity']
                            p1_target_usd = _cfg_prop_initial_cap * (prop_evaluation['phase1_target_pct'] / 100.0)
                            if p1_gain >= p1_target_usd and len(active_challenge['p1_days']) >= prop_evaluation['min_trading_days']:
                                active_challenge['p1_pass_dt'] = current_date
                                active_challenge['p1_duration_days'] = max(1, (current_date - active_challenge['p1_start_dt']).days)
                                active_challenge['p1_trades'] = len(_portfolio.trades) - active_challenge['p1_start_trades']
                                
                                if prop_evaluation['challenge_type'] == '1-step':
                                    active_challenge['status'] = 'FUNDED'
                                    active_challenge['end_dt'] = current_date
                                    active_challenge['total_days'] = active_challenge['p1_duration_days']
                                    active_challenge['p2_duration_days'] = 0
                                    active_challenge['total_trades'] = active_challenge['p1_trades']
                                    prop_evaluation['completed_challenges'].append(active_challenge)
                                    active_challenge = None
                                else:
                                    active_challenge['phase'] = 2
                                    active_challenge['p2_start_dt'] = current_date
                                    active_challenge['p2_base_equity'] = mark_equity
                                    active_challenge['p2_start_trades'] = len(_portfolio.trades)
                                    active_challenge['p2_days'] = set()

                        elif active_challenge['phase'] == 2:
                            p2_gain = mark_equity - active_challenge['p2_base_equity']
                            p2_target_usd = _cfg_prop_initial_cap * (prop_evaluation['phase2_target_pct'] / 100.0)
                            if p2_gain >= p2_target_usd and len(active_challenge['p2_days']) >= prop_evaluation['min_trading_days']:
                                active_challenge['status'] = 'FUNDED'
                                active_challenge['end_dt'] = current_date
                                active_challenge['p2_pass_dt'] = current_date
                                active_challenge['p2_duration_days'] = max(1, (current_date - active_challenge['p2_start_dt']).days)
                                active_challenge['p2_trades'] = len(_portfolio.trades) - active_challenge['p2_start_trades']
                                active_challenge['total_days'] = max(1, (current_date - active_challenge['start_dt']).days)
                                active_challenge['total_trades'] = len(_portfolio.trades) - active_challenge['p1_start_trades']
                                prop_evaluation['completed_challenges'].append(active_challenge)
                                active_challenge = None
                
                if _portfolio.cash <= 0 and _portfolio.total_margin_used <= 0:
                    if wipe_reason is None:
                        trade_log_file.write(f"{current_date}: PORTFOLIO WIPED OUT. STOPPING BACKTEST.\n")
                    break
            
            if active_challenge is not None and _cfg_enable_prop_firm_mode:
                active_challenge['current_days'] = (all_timestamps[-1] - active_challenge['start_dt']).days
                prop_evaluation['active_challenge'] = active_challenge
                    
            last_dt = all_timestamps[-1]
            final_cash = self.portfolio.cash
            for symbol in valid_symbols:
                if pos[symbol] != 0:
                    tr = trades[symbol]
                    l_price = market_data_arrays[symbol]['Close'][-1]
                    final_leg_pnl = ((l_price - tr['avg_entry_price'] if pos[symbol] == 1 else tr['avg_entry_price'] - l_price) * tr['size']) - (tr['size'] * l_price * self.config.system.commission_rate)
                    partial_pnl = tr.get('realized_partial_pnl', 0.0)
                    
                    margin_rel = tr['total_usdt_used']
                    final_cash += margin_rel + final_leg_pnl
                    
                    comm_entry = tr.get('total_commission_entry', 0.0)
                    consumed_comm_entry = tr.get('consumed_commission_entry', 0.0)
                    remaining_comm_entry = comm_entry - consumed_comm_entry
                    
                    total_funding = tr.get('accumulated_funding_fees', 0.0)
                    consumed_funding = tr.get('consumed_funding_fees', 0.0)
                    remaining_funding = total_funding - consumed_funding
                    
                    net_pnl = partial_pnl + final_leg_pnl - remaining_comm_entry - remaining_funding
                    
                    init_margin = tr.get('initial_margin', margin_rel)
                    tr.update({'exit_dt': last_dt, 'exit_price': l_price, 'pnl': net_pnl, 'exit_reason': 'End of Backtest', 'symbol': symbol, 'pnl_percentage': (net_pnl / init_margin) * 100 if init_margin > 0 else 0})
                    self.portfolio.trades.append(tr)
                    trade_log_file.write(f"{tr.get('trade_number', '?')}) {last_dt}: [{symbol}] Closing open {tr['type']} @ {l_price:.4f} (End of Backtest). Final Cash Balance: {final_cash:.2f}\n" + "=" * 80 + "\n")
                    
            if self.portfolio._num_bars > 0:
                idx = self.portfolio._equity_idx
                if idx == 0:
                    self.portfolio.equity_over_time[0] = final_cash
                    self.portfolio.dates_over_time[0] = np.datetime64(last_dt)
                else:
                    self.portfolio.equity_over_time[idx] = final_cash
            else:
                if not self.portfolio.equity_over_time or not self.portfolio.dates_over_time:
                    self.portfolio.equity_over_time.append(final_cash); self.portfolio.dates_over_time.append(last_dt)
                else: self.portfolio.equity_over_time[-1] = final_cash
            
            self.portfolio.trim_equity_arrays()
            
        print(f"Portfolio backtest completed. Duration: {time.time() - start_time:.2f} seconds.")
        
        if self.portfolio._num_bars > 0:
            eq_values = self.portfolio.equity_over_time
            dt_index = pd.DatetimeIndex(self.portfolio.dates_over_time, tz='UTC')
            equity_df = pd.DataFrame({'equity': eq_values}, index=dt_index)
        else:
            equity_df = pd.DataFrame({'equity': self.portfolio.equity_over_time}, index=pd.to_datetime(self.portfolio.dates_over_time, utc=True))
        equity_curve = equity_df[~equity_df.index.duplicated(keep='last')].squeeze()
        tdf = pd.DataFrame(self.portfolio.trades)
        if not tdf.empty:
            for c in ['entry_dt', 'exit_dt']:
                if c in tdf: tdf[c] = pd.to_datetime(tdf[c], utc=True)
                
        if getattr(self.config.system, 'generate_trade_log', True) and getattr(self.config.system, 'trade_log_filename', ''):
            if self.config.system.trade_log_filename.endswith('.csv'):
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(self.config.system.trade_log_filename)), exist_ok=True)
                    tdf.to_csv(self.config.system.trade_log_filename, index=False, encoding='utf-8-sig')
                    print(f"Trade log CSV saved to '{self.config.system.trade_log_filename}'.")
                except Exception as e:
                    print(f"Error saving trade log CSV: {e}")

        self.config.prop_evaluation = prop_evaluation
        return equity_curve, tdf, equity_curve.iloc[-1] if not equity_curve.empty else self.config.risk.initial_capital, self.portfolio.total_funding_fees, wipe_reason, self.risk_manager.correlation_log

    def _get_entry_market_conditions(self, symbol, market_data_arrays, i, is_long=None):
        arrs = market_data_arrays.get(symbol, {})
        if not arrs:
            return {}
        idx = i - 1 if i > 0 else 0
        c_close = arrs.get('Close', np.full(idx+1, np.nan))[idx]
        c_atr = arrs.get('atr', np.full(idx+1, np.nan))[idx] if 'atr' in arrs else np.nan
        c_fund = arrs.get('funding_rate', np.zeros(idx+1))[idx]
        
        fund_pct = float(c_fund * 100.0) if not np.isnan(c_fund) else np.nan
        atr_pct = float((c_atr / c_close) * 100.0) if (not np.isnan(c_atr) and not np.isnan(c_close) and c_close > 0) else np.nan

        return {
            'close_entry': float(c_close) if not np.isnan(c_close) else np.nan,
            'atr_pct': atr_pct,
            'funding_rate_entry': fund_pct,
        }

    def _process_funding_fees(self, i, funding_events_map, open_positions_set, market_data_arrays, pos, trades, trade_log_file):
        if funding_events_map[i]:
            for fe in funding_events_map[i]:
                sym = fe['symbol']
                if sym in open_positions_set:
                    price_for_fund = market_data_arrays[sym]['Open'][i]
                    if np.isnan(price_for_fund): price_for_fund = market_data_arrays[sym]['Close'][i-1]
                    cost_impact = pos[sym] * trades[sym]['size'] * price_for_fund * fe['rate']
                    
                    trades[sym]['total_usdt_used'] -= cost_impact
                    self.portfolio.total_margin_used -= cost_impact
                    self.portfolio.total_funding_fees += cost_impact
                    trades[sym]['accumulated_funding_fees'] = trades[sym].get('accumulated_funding_fees', 0.0) + cost_impact
                    
                    nominal_value = trades[sym]['size'] * trades[sym]['avg_entry_price']
                    margin_ratio = trades[sym]['total_usdt_used'] / nominal_value if nominal_value > 0 else 0
                    maint_margin = self.config.system.maintenance_margin_rate
                    if pos[sym] == 1:
                        trades[sym]['liquidation_price'] = trades[sym]['avg_entry_price'] * (1 - margin_ratio + maint_margin)
                    else:
                        trades[sym]['liquidation_price'] = trades[sym]['avg_entry_price'] * (1 + margin_ratio - maint_margin)

                    trade_log_file.write(f"{fe['time']}: [{sym}] FUNDING. Rate: {fe['rate']:.8f}, Fee: {cost_impact:.4f}. Margin after: {trades[sym]['total_usdt_used']:.2f}, New Liq: {trades[sym]['liquidation_price']:.4f}\n")
                    if self.portfolio.cash <= 0 and self.portfolio.total_margin_used <= 0:
                        trade_log_file.write(f"{fe['time']}: [{sym}] !!! CAPITAL WIPED OUT by Funding Fee !!!\n")

    def _process_entries(self, i, current_date, symbol, sym_data, pos, trades, open_positions_set, 
                         market_data_arrays, current_risk_bearing_count, cooldowns, 
                         parsed_filter_date, volume_rank_multiplier_map, 
                         trade_log_file, symbol_settings_map, base_mult_str_parts, current_equity_for_entry, closed_this_bar, closed_direction=0, bar_start_risk_bearing_count=None,
                         daily_profit_cap_active=False):
        just_entered = False
        can_enter = False
        if self.portfolio.cash > 0:
            if pos[symbol] == 0:
                can_enter = True
            elif self.strategy.can_scale_in(trades.get(symbol, {})):
                can_enter = True

        # Prop firm rules protection
        if getattr(self.config.system, 'enable_prop_firm_mode', False):
            if daily_profit_cap_active:
                return current_risk_bearing_count, False
            if not getattr(self.config.system, 'prop_swing_upgrade', True):
                if current_date.weekday() == 5 or current_date.weekday() == 6 or (current_date.weekday() == 4 and current_date.hour >= 20):
                    return current_risk_bearing_count, False

        if can_enter:
            if current_risk_bearing_count is None:
                current_risk_bearing_count = self.risk_manager.count_risk_bearing_positions(pos, trades, market_data_arrays, i, open_positions_set)
            
            is_new_external_entry = (pos[symbol] == 0 and not closed_this_bar)
            if pos[symbol] == 0 and (
                current_risk_bearing_count >= self.config.strategy.max_open_positions or
                (is_new_external_entry and bar_start_risk_bearing_count is not None and bar_start_risk_bearing_count >= self.config.strategy.max_open_positions)
            ):
                pass
            elif i < cooldowns[symbol] or (parsed_filter_date and current_date < parsed_filter_date):
                pass
            else:
                sym_cfg = symbol_settings_map[symbol]
                vol_rank_mult = volume_rank_multiplier_map[symbol][i]
                entry_signals = self.strategy.check_entry_signal(symbol, sym_data, i, pos[symbol], trades.get(symbol, {}), sym_cfg, market_data_arrays, portfolio=self.portfolio)
                
                # Prevent re-entering same direction on same bar if stopped out
                if closed_direction != 0:
                    entry_signals = [s for s in entry_signals if not (
                        (closed_direction == 1 and 'Long' in s['type']) or
                        (closed_direction == -1 and 'Short' in s['type'])
                    )]
                
                for signal in entry_signals:
                    td, combined_mult, total_risk, log_prefix, mults = self.risk_manager.get_position_size(
                        self.strategy, self.portfolio, signal, current_date, symbol, sym_data, i, vol_rank_mult, trade_log_file, market_data_arrays,
                        pos=pos, trades=trades, open_positions_set=open_positions_set
                    )
                    
                    sig_type = signal['type']
                    exec_entry = signal['exec_entry']
                    sl = signal['initial_sl']
                    meta = signal['metadata']
                    sma_state_str = meta.get('sma_state', 'None')
                    is_long = 'Long' in sig_type
                    is_scale_in = 'ScaleIn' in sig_type
                    leverage = self.config.risk.leverage_long if is_long else self.config.risk.leverage_short
                    direction = 1 if is_long else -1
                    type_str = 'Long' if is_long else 'Short'
                    triggered_legs = meta.get('triggered_legs')
                    base_risk_val = total_risk / combined_mult if combined_mult > 0 else signal.get('base_risk', 0)
                    risk_unit = '%'

                    mult_str_parts = []
                    if getattr(self.config.filters, 'enable_dynamic_sharpe_scaling', False) and mults.get('dss', 1.0) != 1.0:
                        mult_str_parts.append(f"DSS: {mults['dss']:.2f}x")
                    if getattr(self.config.filters, 'enable_prop_drawdown_gate', False) and mults.get('pdg', 1.0) != 1.0:
                        mult_str_parts.append(f"PDG: {mults['pdg']:.2f}x")
                    if getattr(self.config.filters, 'enable_linear_drawdown_filter', False) and mults.get('ldf', 1.0) != 1.0:
                        mult_str_parts.append(f"LDF: {mults['ldf']:.2f}x")
                    if getattr(self.config.filters, 'enable_net_risk_exposure_filter', False) and mults.get('nre', 1.0) != 1.0:
                        mult_str_parts.append(f"NRE: {mults['nre']:.2f}x")
                    if mults.get('vol', 1.0) != 1.0:
                        mult_str_parts.append(f"VOL: {mults['vol']:.2f}x")

                    ecf_str = f" [{', '.join(mult_str_parts)}]" if mult_str_parts else ""
                    
                    if td:
                        just_entered = True
                        if not is_scale_in:
                            self.portfolio.trade_counter += 1
                            pos[symbol] = direction
                            open_positions_set.add(symbol)
                            self.portfolio.cash -= (td['margin'] + td['commission_entry'])
                            self.portfolio.total_margin_used += td['margin']
                            if is_long:
                                liq = exec_entry * (1 - (1 / leverage) + self.config.system.maintenance_margin_rate)
                            else:
                                liq = exec_entry * (1 + (1 / leverage) - self.config.system.maintenance_margin_rate)
                            m_cond = self._get_entry_market_conditions(symbol, market_data_arrays, i, is_long=is_long)
                            trade_dict = {'trade_number': self.portfolio.trade_counter, 'entry_dt': current_date, 'avg_entry_price': exec_entry, 'size': td['size'], 'type': type_str, 'initial_sl': sl, 'leverage': leverage, 'total_usdt_used': td['margin'], 'risked_cash_usd': td['risked_cash_usd'], 'liquidation_price': liq, 'entry_bar_index': i, 'total_commission_entry': td['commission_entry'], 'sma_state': sma_state_str, 'combined_mult': combined_mult, 'total_equity_at_entry': current_equity_for_entry, **m_cond}
                            if triggered_legs:
                                trade_dict['multi_legs_entered'] = triggered_legs.copy()
                                trade_dict['multi_legs_active'] = triggered_legs.copy()
                            trades[symbol] = trade_dict
                            
                            if triggered_legs:
                                trade_log_file.write(f"{self.portfolio.trade_counter}) {current_date}: [{symbol}] MULTI ENTER {type_str.upper()} (Legs {triggered_legs}) @ {exec_entry:.4f}. Units: {td['size']:.6f}, Margin: {td['margin']:.2f}, Base Risk: {base_risk_val:.2f}{risk_unit}, Final Risk: {total_risk:.2f}{risk_unit}{ecf_str}. PnL Risk: {td['risked_cash_usd']:.2f}. Free Cash after: {self.portfolio.cash:.2f}\n" + '-' * 80 + "\n")
                                if current_risk_bearing_count is not None and not self.risk_manager.is_position_risk_free(symbol, pos, trades): current_risk_bearing_count += 1
                            else:
                                is_risk_free = self.risk_manager.is_position_risk_free(symbol, pos, trades)
                                risk_status_str = " [RISK-FREE]" if is_risk_free else ""
                                if current_risk_bearing_count is not None and not is_risk_free: current_risk_bearing_count += 1
                                disp_count = current_risk_bearing_count if current_risk_bearing_count is not None else '?'
                                position_count_str = f"(Risk-bearing: {disp_count}/{self.config.strategy.max_open_positions})"
                                trade_log_file.write(f"{self.portfolio.trade_counter}) {current_date}: [{symbol}] ENTER {type_str.upper()} @ {exec_entry:.4f}. Units: {td['size']:.6f}, Margin: {td['margin']:.2f}, Base Risk: {base_risk_val:.2f}{risk_unit}, Final Risk: {total_risk:.2f}{risk_unit}{ecf_str}{risk_status_str} {position_count_str}. PnL Risk: {td['risked_cash_usd']:.2f}. Free Cash after: {self.portfolio.cash:.2f}\n" + '-' * 80 + "\n")
                        else:
                            tr_existing = trades[symbol]
                            if self.portfolio.cash >= (td['margin'] + td['commission_entry']):
                                self.portfolio.cash -= (td['margin'] + td['commission_entry'])
                                self.portfolio.total_margin_used += td['margin']
                                old_size = tr_existing['size']
                                old_entry = tr_existing['avg_entry_price']
                                new_size = old_size + td['size']
                                tr_existing['avg_entry_price'] = ((old_entry * old_size) + (exec_entry * td['size'])) / new_size
                                tr_existing['size'] = new_size
                                tr_existing['total_usdt_used'] += td['margin']
                                tr_existing['risked_cash_usd'] = tr_existing.get('risked_cash_usd', 0.0) + td['risked_cash_usd']
                                tr_existing['total_commission_entry'] = tr_existing.get('total_commission_entry', 0.0) + td['commission_entry']
                                nominal_value = tr_existing['size'] * tr_existing['avg_entry_price']
                                margin_ratio = tr_existing['total_usdt_used'] / nominal_value if nominal_value > 0 else 0
                                if is_long:
                                    tr_existing['liquidation_price'] = tr_existing['avg_entry_price'] * (1 - margin_ratio + self.config.system.maintenance_margin_rate)
                                else:
                                    tr_existing['liquidation_price'] = tr_existing['avg_entry_price'] * (1 + margin_ratio - self.config.system.maintenance_margin_rate)
                                if triggered_legs:
                                    tr_existing['multi_legs_entered'].extend(triggered_legs)
                                    tr_existing['multi_legs_active'].extend(triggered_legs)
                                trade_log_file.write(f"SCALE IN {current_date}: [{symbol}] MULTI ENTER {type_str.upper()} (Legs {triggered_legs}) @ {exec_entry:.4f}. Added Units: {td['size']:.6f}, Margin: {td['margin']:.2f}, New Avg Entry: {tr_existing['avg_entry_price']:.4f}\n")
        return current_risk_bearing_count, just_entered

    def _process_exits(self, i, current_date, symbol, sym_data, pos, trades, open_positions_set, 
                       just_entered, trade_log_file, universe_symbols_per_bar, 
                       history, cooldowns, current_risk_bearing_count, num_bars, last_closed_trade_dt, anti_inactivity_active_symbol):
        closed_this_bar = False
        closed_direction = 0
        tr = trades[symbol]
        
        exit_signal, exit_price, exit_reason, tp_dist, partial_exits = self.strategy.check_exit_signal(
            symbol, sym_data, i, pos[symbol], tr, just_entered, current_date, dm=self.dm
        )
        
        for pe in partial_exits:
            success = self.portfolio.apply_partial_close(
                symbol, tr, pos[symbol], pe['exec_exit'], pe['close_fraction'],
                pe['reason'], current_date, trade_log_file
            )
            if success:
                pe_meta = pe.get('metadata', {})
                if 'remove_leg' in pe_meta:
                    tr.get('multi_legs_active', []).remove(pe_meta['remove_leg'])
        
        if not sym_data['is_live'][i]:
            exit_signal, exit_price, exit_reason = True, sym_data['Close'][i], "Delisted"
            tp_dist = np.nan
            for future_i in range(i, num_bars):
                if symbol in universe_symbols_per_bar[future_i]:
                    universe_symbols_per_bar[future_i].remove(symbol)
                
        if exit_signal:
            if 'Liquidation' in exit_reason:
                init_margin_for_liq = tr.get('initial_margin', tr['total_usdt_used'])
                if 'initial_margin' not in tr:
                    init_margin_for_liq = tr['total_usdt_used']
                
                remaining_margin = tr['total_usdt_used']
                raw_pnl = (exit_price - tr['avg_entry_price'] if pos[symbol] == 1 else tr['avg_entry_price'] - exit_price) * tr['size']
                if raw_pnl < -remaining_margin:
                    exit_price_clamped = exit_price
                    final_leg_pnl = -remaining_margin
                    comm_exit = 0.0
                    trade_log_file.write(f"   -> [{symbol}] ISOLATED MARGIN CLAMP: Raw loss {raw_pnl:.2f} clamped to -{remaining_margin:.2f} (margin limit)\n")
                else:
                    final_leg_pnl = raw_pnl
                    comm_exit = tr['size'] * exit_price * self.config.system.commission_rate
                    final_leg_pnl -= comm_exit
            else:
                final_leg_pnl = (exit_price - tr['avg_entry_price'] if pos[symbol] == 1 else tr['avg_entry_price'] - exit_price) * tr['size']
                comm_exit = tr['size'] * exit_price * self.config.system.commission_rate
                final_leg_pnl -= comm_exit
            
            partial_pnl = tr.get('realized_partial_pnl', 0.0)
            
            margin_rel = tr['total_usdt_used']
            self.portfolio.cash += margin_rel + final_leg_pnl
            self.portfolio.total_margin_used -= margin_rel
            
            comm_entry = tr.get('total_commission_entry', 0.0)
            consumed_comm_entry = tr.get('consumed_commission_entry', 0.0)
            remaining_comm_entry = comm_entry - consumed_comm_entry
            
            total_funding = tr.get('accumulated_funding_fees', 0.0)
            consumed_funding = tr.get('consumed_funding_fees', 0.0)
            remaining_funding = total_funding - consumed_funding
            
            net_pnl = partial_pnl + final_leg_pnl - remaining_comm_entry - remaining_funding
            
            is_risk_free = net_pnl > 0
            init_margin = tr.get('initial_margin', margin_rel)
                    
            tr.update({'exit_dt': current_date, 'exit_price': exit_price, 'pnl': net_pnl, 'commission_exit': comm_exit, 'exit_reason': exit_reason, 'symbol': symbol, 'is_risk_free': is_risk_free, 'pnl_percentage': (net_pnl / init_margin) * 100 if init_margin > 0 else 0, 'tp_distance_pct': tp_dist})
            
            # Prop firm single trade loss tracker
            if getattr(self.config.system, 'enable_prop_firm_mode', False) and net_pnl < 0:
                init_cap_val = float(getattr(self.config.risk, 'initial_capital', 100_000.0))
                loss_pct_of_cap = (abs(net_pnl) / init_cap_val) * 100.0
                tr['loss_pct_of_capital'] = loss_pct_of_cap
                if hasattr(self, 'prop_evaluation'):
                    if loss_pct_of_cap > self.prop_evaluation.get('max_single_trade_loss_pct', 0.0):
                        self.prop_evaluation['max_single_trade_loss_pct'] = loss_pct_of_cap

            self.portfolio.trades.append(tr)
            history[symbol].append({'pnl': net_pnl, 'exit_reason': exit_reason})
            
            t_num = tr.get('trade_number', '?')
            trade_log_file.write(f"{t_num}) {current_date}: [{symbol}] FULL EXIT {tr['type']} @ {exit_price:.4f} ({exit_reason}). Net PnL: {net_pnl:.2f}. New Free Cash: {self.portfolio.cash:.2f}\n")
            
            last_closed_trade_dt = current_date
            if symbol == anti_inactivity_active_symbol:
                anti_inactivity_active_symbol = None
            
            if exit_reason == "Take Profit Hit" and tr['type'] == 'Short':
                cd_until = i + self.config.exit.short_tp_cooldown_bars
                cooldowns[symbol] = cd_until
                trade_log_file.write(f"   -> [{symbol}] Short TP Hit. Trading PAUSED for {self.config.exit.short_tp_cooldown_bars} bars until index {cd_until}.\n")
                
            trade_log_file.write('-' * 80 + "\n")
            closed_direction = 1 if tr['type'] == 'Long' else -1
            pos[symbol] = 0; trades[symbol] = {}; closed_this_bar = True
            current_risk_bearing_count = None
            if symbol in open_positions_set:
                open_positions_set.remove(symbol)
                
        return closed_this_bar, current_risk_bearing_count, last_closed_trade_dt, anti_inactivity_active_symbol, closed_direction
