# -*- coding: utf-8 -*-
import numpy as np

class RiskManager:
    def __init__(self, config):
        self.config = config
        self._enable_ghost_margin = getattr(config.strategy, 'enable_ghost_margin', True)
        self.correlation_log = []  # Correlation records captured upon trade entry

    def get_proportional_drawdown_multiplier(self, portfolio):
        cfg = self.config
        if not cfg.filters.enable_prop_drawdown_gate:
            return 1.0
        if portfolio._num_bars > 0:
            current_equity = portfolio._ecf_window[portfolio._ecf_window_idx] if portfolio._ecf_window_idx >= 0 else portfolio.cash + portfolio.total_margin_used
        else:
            current_equity = portfolio._ecf_window[-1] if len(portfolio._ecf_window) > 0 else portfolio.cash + portfolio.total_margin_used
        if portfolio.hwm <= 0:
            return 1.0
        current_dd = (portfolio.hwm - current_equity) / portfolio.hwm
        hard_stop = cfg.filters.prop_drawdown_hard_stop
        multiplier = max(cfg.filters.prop_drawdown_min_multiplier, 1.0 - (current_dd / hard_stop))
        return multiplier

    def get_linear_drawdown_multiplier(self, portfolio):
        cfg = self.config
        if not cfg.filters.enable_linear_drawdown_filter:
            return 1.0
        if portfolio._num_bars > 0:
            current_equity = portfolio._ecf_window[portfolio._ecf_window_idx] if portfolio._ecf_window_idx >= 0 else portfolio.cash + portfolio.total_margin_used
        else:
            current_equity = portfolio._ecf_window[-1] if len(portfolio._ecf_window) > 0 else portfolio.cash + portfolio.total_margin_used
        if portfolio.hwm <= 0:
            return 1.0
        current_dd = (portfolio.hwm - current_equity) / portfolio.hwm
        
        dd_multiplier = cfg.filters.linear_drawdown_multiplier
        effective_dd = current_dd * dd_multiplier
        
        multiplier = 1.0 - effective_dd
        return max(0.0, multiplier)

    def get_dynamic_sharpe_scaling_multiplier(self, portfolio):
        cfg = self.config
        if not getattr(cfg.filters, 'enable_dynamic_sharpe_scaling', False):
            return 1.0
            
        interval = getattr(cfg.data, 'interval', '4h')
        if getattr(cfg.data, 'bar_type', 'time') == 'dollar':
            bars_per_day = getattr(cfg.data, 'dollar_target_bars_per_day', 6)
        else:
            if interval.endswith('h'):
                bars_per_day = 24 / int(interval[:-1])
            elif interval.endswith('m'):
                bars_per_day = 1440 / int(interval[:-1])
            elif interval.endswith('d'):
                bars_per_day = 1 / int(interval[:-1])
            else:
                bars_per_day = 6
                
        period_days = getattr(cfg.filters, 'dynamic_sharpe_scaling_period', 90)
        lookback_days = getattr(cfg.filters, 'dynamic_sharpe_lookback_period', 365)
        
        period_bars = int(period_days * bars_per_day)
        lookback_bars = int(lookback_days * bars_per_day)
        total_required_bars = period_bars + lookback_bars
        
        ecf_count = portfolio._ecf_window_idx + 1
        if ecf_count <= period_bars:
            return 1.0
            
        total_bars_to_fetch = min(ecf_count, total_required_bars)
        
        if portfolio._num_bars > 0:
            start = portfolio._ecf_window_idx + 1 - total_bars_to_fetch
            end = portfolio._ecf_window_idx + 1
            start = max(0, start)
            window_equity = portfolio._ecf_window[start:end]
        else:
            window_equity = portfolio._ecf_window[-(total_bars_to_fetch+1):]
            
        if len(window_equity) <= period_bars:
            return 1.0
            
        window_equity_arr = np.array(window_equity)
        with np.errstate(divide='ignore', invalid='ignore'):
            returns = np.diff(window_equity_arr) / window_equity_arr[:-1]
            returns = np.where(np.isnan(returns) | np.isinf(returns), 0.0, returns)
            
        # Vectorized sliding window view for high performance
        windows = np.lib.stride_tricks.sliding_window_view(returns, window_shape=period_bars)
        
        roll_mean = windows.mean(axis=-1)
        roll_std = windows.std(axis=-1, ddof=1)
        
        # Epsilon protection against zero variance
        roll_std = np.where(roll_std < 1e-8, np.nan, roll_std)
        
        with np.errstate(invalid='ignore'):
            sharpe_series = roll_mean / roll_std
            
        bars_per_year = bars_per_day * 365
        annualized_sharpe_series = sharpe_series * np.sqrt(bars_per_year)
        
        valid_mask = ~np.isnan(annualized_sharpe_series)
        valid_sharpe = annualized_sharpe_series[valid_mask]
        
        if len(valid_sharpe) < 2:
            return 1.0
            
        current_sharpe = valid_sharpe[-1]
        mean_sharpe = valid_sharpe.mean()
        std_sharpe = valid_sharpe.std(ddof=1)
        
        if np.isnan(std_sharpe) or std_sharpe < 1e-8:
            return 1.0
            
        z_score = (current_sharpe - mean_sharpe) / std_sharpe
        
        target_z = getattr(cfg.filters, 'dynamic_sharpe_zscore_target', 0.0)
        ext_low_z = getattr(cfg.filters, 'dynamic_sharpe_zscore_extreme_low', -2.0)
        ext_high_z = getattr(cfg.filters, 'dynamic_sharpe_zscore_extreme_high', 2.0)
        max_m = getattr(cfg.filters, 'dynamic_sharpe_max_multiplier', 2.0)
        min_m = getattr(cfg.filters, 'dynamic_sharpe_min_multiplier', 0.5)
        
        if z_score == target_z:
            return 1.0
        elif z_score < target_z:
            if z_score <= ext_low_z:
                return max_m
            else:
                ratio = (target_z - z_score) / (target_z - ext_low_z)
                return 1.0 + ratio * (max_m - 1.0)
        else: # z_score > target_z
            if z_score >= ext_high_z:
                return min_m
            else:
                ratio = (z_score - target_z) / (ext_high_z - target_z)
                return 1.0 - ratio * (1.0 - min_m)

    def count_risk_bearing_positions(self, positions, trades, market_data_arrays=None, bar_index=None, open_positions_set=None):
        """
        Ghost Margin: Counts only risk-bearing positions.
        Risk-free positions (e.g. SL >= entry) do not consume slot limits.
        """
        if not self._enable_ghost_margin:
            if open_positions_set is not None:
                return len(open_positions_set)
            return sum(1 for p in positions.values() if p != 0)
        
        symbols_to_check = open_positions_set if open_positions_set is not None else [
            s for s, p in positions.items() if p != 0
        ]
        
        risk_bearing_count = 0
        for symbol in symbols_to_check:
            pos_side = positions[symbol]
            if pos_side == 0:
                continue
            
            tr = trades.get(symbol, {})
            if not tr:
                risk_bearing_count += 1
                continue
            
            if 'exit_price' in tr:
                if not tr.get('is_risk_free', False):
                    risk_bearing_count += 1
            else:
                entry = tr.get('avg_entry_price')
                sl = tr.get('initial_sl')
                if entry is None or sl is None or np.isnan(entry) or np.isnan(sl):
                    risk_bearing_count += 1
                    continue
                    
                if pos_side == 1:
                    if sl < entry:
                        risk_bearing_count += 1
                else:
                    if sl > entry:
                        risk_bearing_count += 1
        
        return risk_bearing_count
    
    def is_position_risk_free(self, symbol, positions, trades):
        """
        Checks whether an active position is currently risk-free.
        """
        if not getattr(self.config.strategy, 'enable_ghost_margin', True):
            return False
        
        pos_side = positions.get(symbol, 0)
        if pos_side == 0:
            return False
        
        tr = trades.get(symbol, {})
        if not tr:
            return False
        
        entry = tr.get('avg_entry_price')
        sl = tr.get('initial_sl')
        
        if entry is None or sl is None:
            return False
        
        if pos_side == 1:
            return sl >= entry
        elif pos_side == -1:
            return sl <= entry
        
        return False

    def get_net_risk_exposure_multiplier(self, is_long, incoming_risk_usd, positions=None, trades=None, open_positions_set=None):
        cfg = self.config
        if not getattr(cfg.filters, 'enable_net_risk_exposure_filter', False):
            return 1.0
        if positions is None or trades is None or incoming_risk_usd <= 0:
            return 1.0
            
        symbols_to_check = open_positions_set if open_positions_set is not None else [
            s for s, p in positions.items() if p != 0
        ]
        if not symbols_to_check:
            return 1.0
            
        total_long_risk_usd = 0.0
        total_short_risk_usd = 0.0
        
        for sym in symbols_to_check:
            pos_side = positions.get(sym, 0)
            if pos_side == 0:
                continue
            tr = trades.get(sym, {})
            val = tr.get('risked_cash_usd', tr.get('total_usdt_used', 0.0))
            if pos_side == 1:
                total_long_risk_usd += val
            elif pos_side == -1:
                total_short_risk_usd += val
                
        if total_long_risk_usd == 0.0 and total_short_risk_usd == 0.0:
            return 1.0
            
        increase_pct = getattr(cfg.filters, 'net_risk_exposure_increase_pct', 50.0)
        max_mult = 1.0 + (increase_pct / 100.0)
        
        if is_long:
            imbalance = total_short_risk_usd - total_long_risk_usd
            if imbalance > 0:
                target_mult = imbalance / incoming_risk_usd
                return max(1.0, min(max_mult, target_mult))
        else:
            imbalance = total_long_risk_usd - total_short_risk_usd
            if imbalance > 0:
                target_mult = imbalance / incoming_risk_usd
                return max(1.0, min(max_mult, target_mult))
                
        return 1.0

    def get_position_size(self, strategy, portfolio, signal, current_date, symbol, sym_data, bar_index, volume_rank_mult, trade_log_file, all_ind=None, pos=None, trades=None, open_positions_set=None):
        """
        Calculates position sizing and risk multipliers.
        """
        sig_type = signal['type']
        is_long = 'Long' in sig_type
        type_str = 'Long' if is_long else 'Short'

        dss_mult = self.get_dynamic_sharpe_scaling_multiplier(portfolio)
        pdg_mult = self.get_proportional_drawdown_multiplier(portfolio)
        ldf_mult = self.get_linear_drawdown_multiplier(portfolio)
        strat_m1, strat_m2 = strategy.get_indicator_risk_multipliers(sym_data, bar_index) if hasattr(strategy, 'get_indicator_risk_multipliers') else (1.0, 1.0)
        
        pre_nre_mult = dss_mult * pdg_mult * ldf_mult * strat_m1 * strat_m2 * volume_rank_mult
        
        base_risk = signal['base_risk']
        base_equity = getattr(self.config.risk, 'initial_capital', 1000.0) if getattr(self.config.risk, 'use_fixed_capital', False) else portfolio.get_realized_equity()
        incoming_risk_usd = base_equity * ((base_risk * pre_nre_mult) / 100.0)
        
        nre_mult = self.get_net_risk_exposure_multiplier(is_long, incoming_risk_usd, pos, trades, open_positions_set)
        combined_mult = pre_nre_mult * nre_mult
            
        total_risk = base_risk * combined_mult
        pos_type_str = f"Initial {type_str}"
        log_prefix = f"{current_date}: [{symbol}] {type_str.upper()}"

        # Max Risk Cap
        sym_settings = getattr(self.config.risk, 'symbol_specific_settings', {}).get(symbol, {})
        default_settings = getattr(self.config.risk, 'default_settings', {})
        cap_key = 'max_position_risk_pct'
        
        max_risk_cap = sym_settings.get(cap_key, default_settings.get(cap_key, 100.0))
        
        # Prop Firm Rule: Single trade risk cap
        if getattr(self.config.system, 'enable_prop_firm_mode', False):
            prop_cap = getattr(self.config.system, 'prop_max_single_trade_risk_pct', 3.0)
            max_risk_cap = min(max_risk_cap, prop_cap)

        if total_risk > max_risk_cap:
            if trade_log_file:
                trade_log_file.write(f"{log_prefix} WARNING: Total risk ({total_risk:.2f}%) exceeded cap ({max_risk_cap:.2f}%), capping at {max_risk_cap:.2f}%\n")
            total_risk = float(max_risk_cap)
            
        leverage = self.config.risk.leverage_long if is_long else self.config.risk.leverage_short
        base_equity = getattr(self.config.risk, 'initial_capital', 1000.0) if getattr(self.config.risk, 'use_fixed_capital', False) else portfolio.get_realized_equity()
        
        # Mandatory Stop-Loss check
        sl_val = signal.get('initial_sl')
        if sl_val is None or np.isnan(sl_val) or abs(signal['exec_entry'] - sl_val) <= 1e-9:
            if trade_log_file:
                trade_log_file.write(f"{log_prefix} REJECTED: Mandatory Stop-Loss is missing or invalid.\n")
            return None, combined_mult, total_risk, log_prefix, {
                'dss': dss_mult, 'pdg': pdg_mult, 'ldf': ldf_mult, 'strat_m1': strat_m1, 'strat_m2': strat_m2, 'vol': volume_rank_mult, 'nre': nre_mult
            }

        td = strategy.calculate_position_details(
            portfolio.cash, total_risk, base_equity,
            signal['exec_entry'], sl_val, leverage, symbol, 
            pos_type_str, log_prefix, trade_log_file
        )

        # Prop Firm Mode: Low Liquidity Altcoin Position Sizing Constraint
        if td is not None and getattr(self.config.system, 'enable_prop_firm_mode', False):
            low_mcap_list = getattr(self.config.system, 'prop_low_mcap_symbols', [])
            if symbol in low_mcap_list:
                max_allowed_nominal = base_equity * (getattr(self.config.system, 'prop_low_mcap_max_pos_pct', 5.0) / 100.0)
                current_nominal = td['size'] * signal['exec_entry']
                if current_nominal > max_allowed_nominal:
                    scale = max_allowed_nominal / current_nominal
                    td['size'] *= scale
                    td['margin'] *= scale
                    td['commission_entry'] *= scale
                    td['risked_cash_usd'] *= scale
                    if trade_log_file:
                        trade_log_file.write(f"{log_prefix} [PROP RULE] Low-Mcap Token Position Capped at ${max_allowed_nominal:.2f} (5% max nominal).\n")

        mults_dict = {
            'dss': dss_mult,
            'pdg': pdg_mult,
            'ldf': ldf_mult,
            'strat_m1': strat_m1,
            'strat_m2': strat_m2,
            'vol': volume_rank_mult,
            'nre': nre_mult
        }
        return td, combined_mult, total_risk, log_prefix, mults_dict
