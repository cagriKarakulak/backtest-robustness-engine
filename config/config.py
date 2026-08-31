import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional

@dataclass
class DataConfig:
    symbols_to_test: List[str] = field(default_factory=lambda: ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'])
    market_data_source: str = "futures"          # "spot" or "futures" market data source
    quote_currency: str = "USDT"                 # "USDT" or "USDC" quote asset
    
    symbols: list = field(default_factory=lambda: ['BTCUSDT'])
    stablecoins_to_ignore: List[str] = field(default_factory=list)
    excluded_symbols: List[str] = field(default_factory=list)
    delisted_symbols_to_include: List[str] = field(default_factory=lambda: [
        'LUNAUSDT', 'USTCUSDT', 'ANCUSDT', 'MIRUSDT', 'FTTUSDT', 'SRMUSDT', 
        'VGXUSDT', 'WAVESUSDT', 'OMGUSDT', 'XEMUSDT', 'ANTUSDT', 'BTSUSDT', 
        'YFIIUSDT', 'TOMOUSDT', 'TORNUSDT'
    ])
    
    interval: str = "4h"
    start_date_str: str = "1 Jan, 2020"
    end_date_str: str = "29 Aug, 2026"
    filtered_date_str: Optional[str] = None
    data_directory: str = "data_cache"
    download_workers: int = 8                    # Parallel download threads used by tools/download_data.py
    data_format: str = "parquet"                 # "parquet" or "csv"

@dataclass
class StrategyConfig:
    max_open_positions: int = 5
    enable_ghost_margin: bool = True             # Ghost margin: Risk-free positions do not consume slot limits
    
    # Generic Technical Indicator Parameters
    fast_period: int = 20
    slow_period: int = 50
    enable_minimum_bar_rule: bool = True         # Minimum bar count rule before evaluating entry
    minimum_bars_required: int = slow_period

@dataclass
class RiskConfig:
    initial_capital: float = 10_000.0
    use_fixed_capital: bool = False              # If True, position sizing uses initial_capital instead of compounding equity
    cash_flows: Dict = field(default_factory=dict)
    leverage_long: int = 5
    leverage_short: int = 5

    default_settings: Dict = field(default_factory=lambda: {
        'enable_long': True,
        'enable_short': True,
        'risk_per_trade_pct': 1.0,               # Target risk percentage per trade (%)
        'max_position_risk_pct': 3.0,            # Maximum risk cap per position (%)
    })

    symbol_specific_settings: Dict = field(default_factory=dict)

@dataclass
class ExitConfig:
    enable_take_profit: bool = True
    take_profit_pct: float = 5.0                 # Base Take Profit target (%)
    atr_period: int = 14                         # ATR indicator period
    atr_sl_multiplier: float = 2.0               # ATR Stop Loss multiplier

@dataclass
class FiltersConfig:
    # Dynamic Sharpe Scaling (DSS) Filter
    enable_dynamic_sharpe_scaling: bool = True
    dynamic_sharpe_scaling_period: int = 90
    dynamic_sharpe_lookback_period: int = 365
    dynamic_sharpe_zscore_target: float = 0.0
    dynamic_sharpe_zscore_extreme_low: float = -2.0
    dynamic_sharpe_zscore_extreme_high: float = 2.0
    dynamic_sharpe_max_multiplier: float = 2.0
    dynamic_sharpe_min_multiplier: float = 0.5

    # Proportional & Linear Drawdown Gates
    enable_prop_drawdown_gate: bool = True
    prop_drawdown_hard_stop: float = 0.1
    prop_drawdown_min_multiplier: float = 0.5

    enable_linear_drawdown_filter: bool = False
    linear_drawdown_multiplier: float = 1.0

    # Net Risk Exposure Filter (Portfolio Long/Short Rebalancer)
    enable_net_risk_exposure_filter: bool = True
    net_risk_exposure_increase_pct: float = 50.0

@dataclass
class SystemConfig:
    commission_rate: float = 0.001               # Commission and slippage rate (0.1%)
    maintenance_margin_rate: float = 0.005       # Maintenance margin rate (0.5%)
    min_position_size_threshold: float = 1e-9
    
    # --- Prop Firm Mode (HyroTrader) Settings ---
    enable_prop_firm_mode: bool = False          # Enable/disable prop firm evaluation mode
    prop_firm_name: str = "HyroTrader"
    prop_challenge_type: str = "2-step"          # "2-step" or "1-step"
    prop_swing_upgrade: bool = True              # Swing upgrade (weekend holding permitted)
    prop_initial_capital: float = 100_000.0      # Account size
    prop_phase1_target_pct: float = 10.0         # Phase 1 profit target (%)
    prop_phase2_target_pct: float = 5.0          # Phase 2 profit target (%)
    prop_max_dd_pct: float = 10.0                # Static max drawdown (%)
    prop_daily_dd_pct: float = 5.0               # Daily max drawdown (%)
    prop_min_trading_days: int = 5               # Minimum required trading days
    prop_max_single_trade_risk_pct: float = 3.0  # Hard cap on single trade risk (%)
    prop_target_risk_per_trade_pct: float = 1.5  # Target risk per trade (%)
    prop_daily_profit_cap_pct: float = 3.5       # Daily profit cap (%)
    prop_profit_split_pct: float = 80.0          # Funded account profit split (%)
    prop_fee_cost: float = 659.0                 # Entry fee cost
    prop_low_mcap_symbols: List[str] = field(default_factory=list)
    prop_low_mcap_max_pos_pct: float = 5.0
    prop_mc_simulations: int = 10000

    # IS/OOS (In-Sample / Out-of-Sample) Split Settings
    enable_is_oos_split: bool = False
    is_oos_split_pct: float = 70.0               # 70% IS, 30% OOS

    generate_report_file: bool = True
    generate_plot_file: bool = True
    generate_trade_log: bool = True
    generate_trades_market_conditions: bool = False
    trades_market_conditions_top_n: int = 0
    generate_replay_data: bool = False
    equity_curve_log_scale: bool = True
    
    # Web / Dashboard Data Exports
    export_equity_curve_daily: bool = True
    export_monte_carlo_cone: bool = True
    export_wfo_windows: bool = True

    portfolio_id: str = "" 
    results_dir: str = "results"  
    report_filename: str = "" 
    plot_filename: str = "" 
    trade_log_filename: str = "" 
    trades_market_conditions_filename: str = ""
    replay_data_filename: str = ""
    equity_curve_csv_filename: str = ""
    equity_curve_json_filename: str = ""
    wfo_windows_csv_filename: str = ""
    wfo_windows_json_filename: str = ""
    monte_carlo_cone_csv_filename: str = ""
    monte_carlo_cone_json_filename: str = ""
    monte_carlo_summary_filename: str = ""
    synthetic_block_report_filename: str = ""
    synthetic_block_plot_filename: str = ""
    synthetic_trades_csv_filename: str = ""
    synthetic_summary_csv_filename: str = ""
    synthetic_equity_csv_filename: str = ""

@dataclass
class BacktestConfig:
    data: DataConfig = field(default_factory=DataConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    exit: ExitConfig = field(default_factory=ExitConfig)
    filters: FiltersConfig = field(default_factory=FiltersConfig)
    system: SystemConfig = field(default_factory=SystemConfig)

    def __post_init__(self):
        _stablecoin_bases = ['USDC', 'BUSD', 'TUSD', 'FDUSD', 'USDP', 'EUR', 'USDT', 'USD1']
        self.data.stablecoins_to_ignore = [base + self.data.quote_currency for base in _stablecoin_bases]
        
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        if not os.path.isabs(self.data.data_directory):
            self.data.data_directory = os.path.join(root_dir, self.data.data_directory)
            
        if not os.path.isabs(self.system.results_dir):
            self.system.results_dir = os.path.join(root_dir, self.system.results_dir)
        
        self.system.portfolio_id = "_".join(self.data.symbols_to_test)
        os.makedirs(self.system.results_dir, exist_ok=True)
        
        self.system.report_filename = os.path.join(self.system.results_dir, "PORTFOLIO_report.txt")
        self.system.plot_filename = os.path.join(self.system.results_dir, "PORTFOLIO_plot.png")
        self.system.trade_log_filename = os.path.join(self.system.results_dir, "PORTFOLIO_tradelog.csv")
        self.system.trades_market_conditions_filename = os.path.join(self.system.results_dir, "PORTFOLIO_trades_market_conditions.txt")
        self.system.replay_data_filename = os.path.join(self.system.results_dir, "PORTFOLIO_replay_data.json")
        self.system.equity_curve_csv_filename = os.path.join(self.system.results_dir, "equity_curve.csv")
        self.system.equity_curve_json_filename = os.path.join(self.system.results_dir, "equity_curve.json")
        self.system.wfo_windows_csv_filename = os.path.join(self.system.results_dir, "wfo_windows.csv")
        self.system.wfo_windows_json_filename = os.path.join(self.system.results_dir, "wfo_windows.json")
        self.system.monte_carlo_cone_csv_filename = os.path.join(self.system.results_dir, "monte_carlo_cone.csv")
        self.system.monte_carlo_cone_json_filename = os.path.join(self.system.results_dir, "monte_carlo_cone.json")
        self.system.monte_carlo_summary_filename = os.path.join(self.system.results_dir, "monte_carlo_summary.json")
        
        self.system.synthetic_block_report_filename = os.path.join(self.system.results_dir, "SYNTHETIC_BLOCK_report.txt")
        self.system.synthetic_block_plot_filename = os.path.join(self.system.results_dir, "SYNTHETIC_BLOCK_plot.png")
        self.system.synthetic_trades_csv_filename = os.path.join(self.system.results_dir, "synthetic_trades_log.csv")
        self.system.synthetic_summary_csv_filename = os.path.join(self.system.results_dir, "synthetic_scenarios_summary.csv")
        self.system.synthetic_equity_csv_filename = os.path.join(self.system.results_dir, "synthetic_equity_curves.csv")
        
        # Minimum bar rule binding
        self.strategy.minimum_bars_required = getattr(self.strategy, 'slow_period', 50)

        # Prop Firm Mode Configuration
        if self.system.enable_prop_firm_mode:
            is_1step = str(self.system.prop_challenge_type).lower() in ['1-step', '1step', '1_step', '1']
            if is_1step:
                self.system.prop_challenge_type = "1-step"
                self.system.prop_max_dd_pct = 6.0
                self.system.prop_daily_dd_pct = 4.0
                self.system.prop_phase1_target_pct = 10.0
                self.system.prop_phase2_target_pct = 0.0
            else:
                self.system.prop_challenge_type = "2-step"
                self.system.prop_max_dd_pct = 10.0
                self.system.prop_daily_dd_pct = 5.0
                self.system.prop_phase1_target_pct = 10.0
                self.system.prop_phase2_target_pct = 5.0

            fee_table = {
                5_000: (89.0, 98.0),
                10_000: (159.0, 175.0),
                25_000: (299.0, 329.0),
                50_000: (399.0, 439.0),
                100_000: (599.0, 659.0),
                200_000: (999.0, 1099.0)
            }
            cap_key = int(self.system.prop_initial_capital)
            if cap_key in fee_table:
                base_fee, up_fee = fee_table[cap_key]
                self.system.prop_fee_cost = up_fee if self.system.prop_swing_upgrade else base_fee
            else:
                base_est = self.system.prop_initial_capital * 0.006
                self.system.prop_fee_cost = round(base_est * 1.10, 2) if self.system.prop_swing_upgrade else round(base_est, 2)

            self.risk.initial_capital = float(self.system.prop_initial_capital)
            self.risk.use_fixed_capital = True
            
            cur_max = float(self.risk.default_settings.get('max_position_risk_pct', 3.0))
            self.risk.default_settings['max_position_risk_pct'] = min(cur_max, float(self.system.prop_max_single_trade_risk_pct))

    def get_symbol_settings(self, symbol):
        settings = self.risk.default_settings.copy()
        if symbol in self.risk.symbol_specific_settings:
            settings.update(self.risk.symbol_specific_settings[symbol])
        return settings
