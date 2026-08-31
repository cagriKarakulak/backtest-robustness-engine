# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np

class Portfolio:
    def __init__(self, config, num_bars=0, historical_equity=None):
        self.config = config
        self.cash = config.risk.initial_capital
        self.total_margin_used = 0.0
        self.trades = []
        self.trade_counter = 0
        self.total_funding_fees = 0.0
        
        self.positions = {s: 0 for s in config.data.symbols_to_test}
        self.current_trades = {s: {} for s in config.data.symbols_to_test}
        self.symbol_cooldowns = {s: -1 for s in config.data.symbols_to_test}
        self.symbol_trade_history = {s: [] for s in config.data.symbols_to_test}
        
        # --- Pre-allocated NumPy arrays for equity tracking ---
        self._num_bars = num_bars
        if num_bars > 0:
            self.equity_over_time = np.zeros(num_bars + 1, dtype=np.float64)
            self.equity_over_time[0] = config.risk.initial_capital
            self.dates_over_time = np.empty(num_bars + 1, dtype='datetime64[ns]')
            self.dates_over_time[0] = np.datetime64('NaT')
        else:
            # Fallback list mode if bar count is unknown
            self.equity_over_time = [config.risk.initial_capital]
            self.dates_over_time = []
        self._equity_idx = 0  # Last written index (0 = initial capital)
        
        self.processed_cash_flow_dates = set()
        self.parsed_cash_flows = {}
        for date_str, amount in config.risk.cash_flows.items():
            try:
                parsed_date = pd.to_datetime(date_str, format='%d.%m.%Y', utc=True).date()
                self.parsed_cash_flows[parsed_date] = amount
            except Exception: pass

        # --- Dynamic Risk Filters: rolling window buffer (pre-allocated) ---
        if historical_equity is not None and len(historical_equity) > 0:
            hist_vals = np.array(historical_equity.values if hasattr(historical_equity, 'values') else historical_equity, dtype=np.float64)
            hist_vals = hist_vals[hist_vals > 0]
            if len(hist_vals) > 0:
                scale_factor = config.risk.initial_capital / hist_vals[-1]
                hist_vals = hist_vals * scale_factor
                
                hist_len = len(hist_vals)
                if num_bars > 0:
                    self._ecf_window = np.zeros(num_bars + hist_len, dtype=np.float64)
                    self._ecf_window[:hist_len] = hist_vals
                    self._ecf_window_idx = hist_len - 1
                else:
                    self._ecf_window = list(hist_vals)
                    self._ecf_window_idx = hist_len - 1
                self.hwm = np.max(hist_vals)
            else:
                self._init_default_ecf(config, num_bars)
        else:
            self._init_default_ecf(config, num_bars)
            
    def _init_default_ecf(self, config, num_bars):
        if num_bars > 0:
            self._ecf_window = np.zeros(num_bars + 1, dtype=np.float64)
            self._ecf_window[0] = config.risk.initial_capital
            self._ecf_window_idx = 0
        else:
            self._ecf_window = [config.risk.initial_capital]
            self._ecf_window_idx = 0
        self.hwm = config.risk.initial_capital # High-water mark equity
        
        # --- Cached config flags for hot-path performance ---
        self._enable_ghost_margin = getattr(config.strategy, 'enable_ghost_margin', True)
            
    def process_cash_flow(self, current_date, trade_log_file):
        current_date_val = current_date.date()
        if current_date_val in self.parsed_cash_flows and current_date_val not in self.processed_cash_flow_dates:
            cash_flow_amount = self.parsed_cash_flows[current_date_val]
            self.cash += cash_flow_amount
            self.processed_cash_flow_dates.add(current_date_val)
            action = "DEPOSIT" if cash_flow_amount > 0 else "WITHDRAW"
            trade_log_file.write(f"{current_date}: {action} {abs(cash_flow_amount):.2f} USDT. Free Cash after: {self.cash:.2f}\n" + '-' * 80 + "\n")
            
    def get_realized_equity(self):
        return self.cash + self.total_margin_used

    def log_equity(self, current_date, open_positions_unrealized_pnl):
        current_period_equity = self.cash + self.total_margin_used + open_positions_unrealized_pnl
        current_period_equity = max(0, current_period_equity)
        
        self._equity_idx += 1
        if self._num_bars > 0:
            # Pre-allocated NumPy array mode
            self.equity_over_time[self._equity_idx] = current_period_equity
            self.dates_over_time[self._equity_idx] = np.datetime64(current_date)
            self._ecf_window_idx += 1
            self._ecf_window[self._ecf_window_idx] = current_period_equity
        else:
            # Fallback list mode
            self.equity_over_time.append(current_period_equity)
            self.dates_over_time.append(current_date)
            self._ecf_window.append(current_period_equity)
            self._ecf_window_idx += 1
        
        if current_period_equity > self.hwm:
            self.hwm = current_period_equity

    def trim_equity_arrays(self):
        """Trims unused pre-allocated capacity at backtest termination."""
        if self._num_bars > 0:
            end = self._equity_idx + 1
            self.equity_over_time = self.equity_over_time[:end]
            self.dates_over_time = self.dates_over_time[:end]
            self._ecf_window = self._ecf_window[:self._ecf_window_idx + 1]

    def apply_partial_close(self, symbol, tr, pos_side, exit_price, close_fraction, exit_reason, current_date, trade_log_file):
        if close_fraction <= 0 or close_fraction >= 1:
            return False
        close_size = tr['size'] * close_fraction
        if close_size <= self.config.system.min_position_size_threshold:
            return False

        if 'initial_margin' not in tr:
            tr['initial_margin'] = tr['total_usdt_used']

        margin_rel = tr['total_usdt_used'] * close_fraction
        net_pnl = (exit_price - tr['avg_entry_price'] if pos_side == 1 else tr['avg_entry_price'] - exit_price) * close_size
        comm_exit = close_size * exit_price * self.config.system.commission_rate
        remaining_comm_entry = tr.get('total_commission_entry', 0.0) - tr.get('consumed_commission_entry', 0.0)
        comm_entry_portion = remaining_comm_entry * close_fraction
        net_pnl -= (comm_exit + comm_entry_portion)
        remaining_funding = tr.get('accumulated_funding_fees', 0.0) - tr.get('consumed_funding_fees', 0.0)
        funding_portion = remaining_funding * close_fraction
        net_pnl -= funding_portion

        self.cash += margin_rel + net_pnl + comm_entry_portion + funding_portion
        self.total_margin_used -= margin_rel

        tr['size'] -= close_size
        tr['total_usdt_used'] -= margin_rel
        tr['consumed_commission_entry'] = tr.get('consumed_commission_entry', 0.0) + comm_entry_portion
        tr['consumed_funding_fees'] = tr.get('consumed_funding_fees', 0.0) + funding_portion
        tr['realized_partial_pnl'] = tr.get('realized_partial_pnl', 0.0) + net_pnl
        
        if 'partial_exits' not in tr:
            tr['partial_exits'] = []
        tr['partial_exits'].append({
            'time': current_date,
            'price': float(exit_price),
            'fraction': float(close_fraction),
            'size': float(close_size),
            'pnl': float(net_pnl),
            'reason': str(exit_reason)
        })

        t_num = tr.get('trade_number', '?')
        returned_cash = margin_rel + net_pnl + comm_entry_portion + funding_portion
        trade_log_file.write(
            f"{t_num}) {current_date}: [{symbol}] PARTIAL EXIT ({close_fraction * 100:.1f}%) "
            f"{tr['type']} @ {exit_price:.4f} ({exit_reason}). Leg Net PnL: {net_pnl:.2f}, "
            f"Returned Cash: {returned_cash:.2f}, Remaining units: {tr['size']:.6f}. Free Cash: {self.cash:.2f}\n"
        )
        return True
