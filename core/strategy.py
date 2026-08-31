# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import traceback
from ta.trend import SMAIndicator
from ta.volatility import AverageTrueRange

class Strategy:
    """
    Generic Strategy Template
    =========================
    Provides a modular and standardized interface for implementing quantitative
    trading signals, risk management, and execution logic.
    """
    def __init__(self, config):
        self.config = config

    def calculate_indicators(self, df, symbol=None):
        """
        Calculates technical indicators and appends them to the DataFrame.
        Default Template: Fast SMA (fast_period), Slow SMA (slow_period), and ATR (atr_period).
        """
        if df is None or df.empty:
            return None
            
        close = df['Close'].dropna()
        high = df['High'].dropna()
        low = df['Low'].dropna()
        
        if close.empty or high.empty or low.empty:
            return df
            
        try:
            fast_p = getattr(self.config.strategy, 'fast_period', 20)
            slow_p = getattr(self.config.strategy, 'slow_period', 50)
            atr_p = getattr(self.config.exit, 'atr_period', 14)
            
            # Fast & Slow SMA
            df['sma_fast'] = SMAIndicator(close=close, window=fast_p, fillna=False).sma_indicator()
            df['sma_slow'] = SMAIndicator(close=close, window=slow_p, fillna=False).sma_indicator()
            
            # ATR (For volatility metrics and dynamic SL/TP)
            atr_indicator = AverageTrueRange(high=high, low=low, close=close, window=atr_p, fillna=False)
            df['atr'] = atr_indicator.average_true_range()
            df['atr_pct'] = (df['atr'] / df['Close']) * 100.0
            
        except Exception as e:
            traceback.print_exc()
            
        return df

    def get_indicator_risk_multipliers(self, sym_data, i):
        """
        Strategy-level dynamic risk multiplier hook.
        Allows custom market regime or volatility adjustments.
        Default: 1.0, 1.0 (Neutral risk).
        """
        return 1.0, 1.0

    def can_scale_in(self, tr):
        """
        Determines whether scale-in / pyramid entries are permitted for an active trade.
        Default: False (Single entry per trade).
        """
        return False

    def calculate_position_details(self, free_cash, risk_val, total_equity, entry_price, sl_price, leverage, symbol, position_type_str, log_prefix, trade_log_file):
        """
        Calculates position size and margin requirements based on stop-loss distance and risk target.
        
        Formulas:
        - Cash to Risk = Total Equity * (Risk% / 100)
        - Risk per Unit = |Entry Price - Stop Loss Price|
        - Ideal Position Size = Cash to Risk / Risk per Unit
        """
        cash_to_risk = total_equity * (risk_val / 100.0)
        risk_per_unit_unleveraged = abs(entry_price - sl_price)
        
        if risk_per_unit_unleveraged <= 1e-9:
            if trade_log_file:
                trade_log_file.write(f"{log_prefix} Entry SKIPPED (Risk per unit too small or zero).\n")
            return None
            
        ideal_size_units = cash_to_risk / risk_per_unit_unleveraged
        ideal_nominal = ideal_size_units * entry_price
        ideal_margin_req = ideal_nominal / leverage
        ideal_commission = ideal_nominal * self.config.system.commission_rate
        
        # 1. If sufficient free cash is available, execute ideal size
        if ideal_margin_req + ideal_commission <= free_cash and ideal_size_units > self.config.system.min_position_size_threshold:
            if ideal_nominal < 10.0:
                if trade_log_file:
                    trade_log_file.write(f"{log_prefix} Entry SKIPPED (Nominal size {ideal_nominal:.2f} < $10).\n")
                return None
            return {
                "size": ideal_size_units,
                "margin": ideal_margin_req,
                "commission_entry": ideal_commission,
                "risked_cash_usd": cash_to_risk
            }
            
        # 2. If free cash is insufficient, constrain size to available cash
        denom = 1 + (leverage * self.config.system.commission_rate)
        if denom <= 1e-9:
            return None
        max_margin = free_cash / denom
        if max_margin <= 0:
            return None
            
        nominal = max_margin * leverage
        size = nominal / entry_price
        comm = nominal * self.config.system.commission_rate
        total_cost = max_margin + comm
        
        if size > self.config.system.min_position_size_threshold and total_cost <= free_cash + 1e-6:
            if nominal < 10.0:
                if trade_log_file:
                    trade_log_file.write(f"{log_prefix} Entry SKIPPED (Nominal size {nominal:.2f} < $10).\n")
                return None
            risked = size * risk_per_unit_unleveraged
            if risked <= cash_to_risk + 1e-6:
                return {
                    "size": size,
                    "margin": max_margin,
                    "commission_entry": comm,
                    "risked_cash_usd": risked
                }
        return None

    def check_entry_signal(self, symbol, sym_data, i, current_pos, tr, sym_cfg, market_data_arrays=None, portfolio=None):
        """
        Evaluates entry conditions.
        
        Returns:
            actions: List of dicts [{'type': 'Long'/'Short', 'exec_entry': price, 'initial_sl': sl, 'base_risk': risk_val, 'metadata': dict}]
        """
        actions = []
        c_open = sym_data['Open'][i]
        c_high = sym_data['High'][i]
        c_low = sym_data['Low'][i]
        c_close = sym_data['Close'][i]
        
        p_close = sym_data['Close'][i-1]
        p_sma_fast = sym_data['sma_fast'][i-1] if 'sma_fast' in sym_data else np.nan
        p_sma_slow = sym_data['sma_slow'][i-1] if 'sma_slow' in sym_data else np.nan
        p_atr = sym_data['atr'][i-1] if 'atr' in sym_data else np.nan
        
        if np.isnan(p_close) or np.isnan(p_sma_fast) or np.isnan(p_sma_slow) or np.isnan(p_atr):
            return actions
            
        base_risk = sym_cfg.get('risk_per_trade_pct', 1.0)
        atr_sl_mult = getattr(self.config.exit, 'atr_sl_multiplier', 2.0)
        
        # Template Strategy: Fast SMA > Slow SMA Trend
        # --- LONG ENTRY ---
        if sym_cfg.get('enable_long', True) and current_pos == 0:
            if p_sma_fast > p_sma_slow and p_close > p_sma_fast:
                exec_entry = c_open
                sl = exec_entry - (p_atr * atr_sl_mult)
                if sl > 0 and sl < exec_entry:
                    actions.append({
                        'type': 'Long',
                        'exec_entry': exec_entry,
                        'initial_sl': sl,
                        'base_risk': base_risk,
                        'metadata': {'trend': 'bullish'}
                    })
                    
        # --- SHORT ENTRY ---
        if sym_cfg.get('enable_short', True) and current_pos == 0:
            if p_sma_fast < p_sma_slow and p_close < p_sma_fast:
                exec_entry = c_open
                sl = exec_entry + (p_atr * atr_sl_mult)
                if sl > exec_entry:
                    actions.append({
                        'type': 'Short',
                        'exec_entry': exec_entry,
                        'initial_sl': sl,
                        'base_risk': base_risk,
                        'metadata': {'trend': 'bearish'}
                    })
                    
        return actions

    def check_exit_signal(self, symbol, sym_data, i, pos_dir, tr, just_entered, current_date, mstate=None, dm=None):
        """
        Evaluates exit conditions (Take Profit, Stop Loss, Liquidation, Partial Exits).
        
        Returns:
            exit_signal: bool
            exit_price: float
            exit_reason: str
            tp_dist: float (Take profit distance %)
            partial_exits: list of dicts [{'exec_exit': price, 'close_fraction': frac, 'reason': str, 'metadata': dict}]
        """
        c_open = sym_data['Open'][i]
        c_high = sym_data['High'][i]
        c_low = sym_data['Low'][i]
        c_close = sym_data['Close'][i]
        
        exit_signal, exit_price, exit_reason = False, 0.0, ""
        tp_trig, tp_price = False, 0.0
        sl_trig, sl_price = False, 0.0
        liq_trig, liq_price = False, 0.0
        tp_dist = np.nan
        partial_exits = []
        
        entry_price = tr['avg_entry_price']
        
        # --- 1. Take Profit ---
        if getattr(self.config.exit, 'enable_take_profit', True):
            tp_pct = getattr(self.config.exit, 'take_profit_pct', 5.0)
            if pos_dir == 1:
                tp_price = entry_price * (1.0 + tp_pct / 100.0)
                if c_high >= tp_price:
                    tp_trig = True
            elif pos_dir == -1:
                tp_price = entry_price * (1.0 - tp_pct / 100.0)
                if c_low <= tp_price:
                    tp_trig = True
                    
        # --- 2. Liquidation Check ---
        if pd.notna(tr.get('liquidation_price')):
            liq_price = tr['liquidation_price']
            if (pos_dir == 1 and c_low <= liq_price) or (pos_dir == -1 and c_high >= liq_price):
                liq_trig = True
                
        # --- 3. Stop Loss / Trailing Stop ---
        current_sl = tr.get('initial_sl', None)
        if current_sl is not None and not np.isnan(current_sl):
            if pos_dir == 1 and c_low <= current_sl:
                sl_trig = True
                sl_price = current_sl
            elif pos_dir == -1 and c_high >= current_sl:
                sl_trig = True
                sl_price = current_sl
                
        # --- 4. Intrabar Exit Priority Resolution (OHLC Path) ---
        prev_sl = tr.get('initial_sl', None)
        t_entry = entry_price if just_entered else None
        
        if pos_dir == 1:
            exit_signal, exit_price, exit_reason = self.resolve_long_full_exit(
                c_open, c_high, c_low, c_close,
                tp_trig, tp_price, sl_trig, sl_price, liq_trig, liq_price,
                just_entered, t_entry, prev_sl
            )
        else:
            exit_signal, exit_price, exit_reason = self.resolve_short_full_exit(
                c_open, c_high, c_low, c_close,
                tp_trig, tp_price, sl_trig, sl_price, liq_trig, liq_price,
                just_entered, t_entry, prev_sl
            )
            
        if exit_signal and 'Take Profit' in exit_reason:
            if pos_dir == 1 and entry_price > 0:
                tp_dist = (exit_price - entry_price) / entry_price * 100.0
            elif pos_dir == -1 and entry_price > 0:
                tp_dist = (entry_price - exit_price) / entry_price * 100.0
                
        return exit_signal, exit_price, exit_reason, tp_dist, partial_exits

    @staticmethod
    def resolve_long_full_exit(open_p, high_p, low_p, close_p, tp_trig, tp_price, sl_trig, sl_price, liq_trig, liq_price, just_entered=False, entry_price=None, prev_sl=None):
        """Intrabar exit priority and slippage handling for Long positions."""
        is_doji = (abs(close_p - open_p) / max(open_p, 1e-9)) < 0.0005

        # Clamp gap openings to Open price
        if sl_trig and prev_sl is not None and open_p <= prev_sl:
            sl_price = open_p
        elif sl_trig and prev_sl is None and open_p <= sl_price:
            sl_price = open_p
        if tp_trig and open_p >= tp_price:
            tp_price = open_p
        if liq_trig and open_p <= liq_price:
            liq_price = open_p
            
        # Bar bounds protection
        if sl_trig: sl_price = max(sl_price, low_p)
        if tp_trig: tp_price = min(tp_price, high_p)
        if liq_trig: liq_price = max(liq_price, low_p)

        downside = []
        if sl_trig: downside.append((sl_price, "Stop Loss Hit"))
        if liq_trig: downside.append((liq_price, "Liquidation Hit"))
        
        primary_down = max(downside, key=lambda x: x[0]) if downside else None
        
        if is_doji:
            if primary_down: return True, primary_down[0], primary_down[1]
            if tp_trig: return True, tp_price, "Take Profit Hit"
            return False, 0.0, ""

        if just_entered:
            entered_at_open = (entry_price is not None and abs(entry_price - open_p) < 1e-9)
            if not entered_at_open:
                if close_p >= open_p: 
                    # Green candle: Open -> Low (before entry) -> High (entry and TP) -> Close
                    if tp_trig: return True, tp_price, "Take Profit Hit"
                    return False, 0.0, ""
                else: 
                    # Red candle: Open -> High (entry and TP) -> Low (SL/Liq) -> Close
                    if tp_trig: return True, tp_price, "Take Profit Hit"
                    if primary_down: return True, primary_down[0], primary_down[1]
                    return False, 0.0, ""

        if tp_trig and primary_down:
            if close_p >= open_p:
                # Green candle: Open -> Low (SL first) -> High (TP) -> Close
                return True, primary_down[0], primary_down[1]
            else:
                # Red candle: Open -> High (TP first) -> Low (SL) -> Close
                return True, tp_price, "Take Profit Hit"
        
        if primary_down: return True, primary_down[0], primary_down[1]
        if tp_trig: return True, tp_price, "Take Profit Hit"
            
        return False, 0.0, ""

    @staticmethod
    def resolve_short_full_exit(open_p, high_p, low_p, close_p, tp_trig, tp_price, sl_trig, sl_price, liq_trig, liq_price, just_entered=False, entry_price=None, prev_sl=None):
        """Intrabar exit priority and slippage handling for Short positions."""
        is_doji = (abs(close_p - open_p) / max(open_p, 1e-9)) < 0.0005

        if sl_trig and prev_sl is not None and open_p >= prev_sl:
            sl_price = open_p
        elif sl_trig and prev_sl is None and open_p >= sl_price:
            sl_price = open_p
        if tp_trig and open_p <= tp_price:
            tp_price = open_p
        if liq_trig and open_p >= liq_price:
            liq_price = open_p
            
        if sl_trig: sl_price = min(sl_price, high_p)
        if tp_trig: tp_price = max(tp_price, low_p)
        if liq_trig: liq_price = min(liq_price, high_p)

        upside = []
        if sl_trig: upside.append((sl_price, "Stop Loss Hit"))
        if liq_trig: upside.append((liq_price, "Liquidation Hit"))
        
        primary_up = min(upside, key=lambda x: x[0]) if upside else None

        if is_doji:
            if primary_up: return True, primary_up[0], primary_up[1]
            if tp_trig: return True, tp_price, "Take Profit Hit"
            return False, 0.0, ""

        if just_entered:
            entered_at_open = (entry_price is not None and abs(entry_price - open_p) < 1e-9)
            if not entered_at_open:
                if close_p <= open_p: 
                    # Red candle: Open -> High (before entry) -> Low (entry and TP) -> Close
                    if tp_trig: return True, tp_price, "Take Profit Hit"
                    return False, 0.0, ""
                else: 
                    # Green candle: Open -> Low (entry and TP) -> High (SL/Liq) -> Close
                    if tp_trig: return True, tp_price, "Take Profit Hit"
                    if primary_up: return True, primary_up[0], primary_up[1]
                    return False, 0.0, ""
                
        if tp_trig and primary_up:
            if close_p <= open_p:
                # Red candle: Open -> High (SL first) -> Low (TP) -> Close
                return True, primary_up[0], primary_up[1]
            else:
                # Green candle: Open -> Low (TP first) -> High (SL) -> Close
                return True, tp_price, "Take Profit Hit"
        
        if primary_up: return True, primary_up[0], primary_up[1]
        if tp_trig: return True, tp_price, "Take Profit Hit"
            
        return False, 0.0, ""
