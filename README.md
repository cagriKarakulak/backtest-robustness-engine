# Institutional Multi-Asset Backtest & Quantitative Robustness Engine For Crypto Market

An institutional-grade, event-driven portfolio backtesting, risk management, and quantitative robustness validation engine engineered in Python. Designed for quantitative researchers, algorithmic traders, and prop firm portfolio managers to simulate, stress-test, and validate trading strategies across multi-asset cryptocurrency markets.

---

## ⚡ Key Highlights

- **High-Fidelity Exchange Simulator**: Bar-by-bar chronological execution, intra-bar OHLC path resolution, isolated margin allocation, accurate Binance maintenance margin schedules, realistic liquidation price modeling, non-linear taker/maker fees, and exact funding rate settlement.
- **Institutional Risk & Sizing Framework**:
  - **Dynamic Sharpe Scaling (DSS)**: Automatically contracts or expands position risk based on rolling risk-adjusted momentum.
  - **Drawdown Protection Gates (PDG & LDF)**: Multi-tiered capital protection scaling down risk allocation proportionally as portfolio drawdown increases.
  - **Ghost Margin Mechanism**: Sizing based on stop-loss risk capacity, recycling margin capacity for risk-free positions (e.g. trailed stop-losses).
  - **Prop Firm Compliance Simulator (HyroTrader)**: Full challenge mode simulation enforcing Static Max Drawdown, Daily Trailing Drawdown, Consistency Rules, and Stage 1 / Stage 2 / Funded Account payout projections.
- **Institutional Robustness & Anti-Overfitting Suite**:
  - **Walk-Forward Analysis (WFA)**: In-Sample (IS) optimization and Out-of-Sample (OOS) rolling validation with Walk-Forward Correlation (WFC) and degradation scoring.
  - **Parameter Sensitivity & Cliff Detection**: One-At-A-Time (OAAT) sweeps, Random Forest parameter importance analysis, Benjamini-Hochberg False Discovery Rate (BH-FDR) corrections, and Plateau vs. Cliff stability audits.
  - **Synthetic Cross-Asset Block Bootstrapping**: Multi-asset synchronous block resampling and Monte Carlo permutation hypothesis testing to prove strategy alpha over random walk regimes.
  - **Multiprocessing Optuna Optimizer**: Parallel multi-objective Pareto hyperparameter optimization maximizing Calmar and Sharpe ratios under drawdown constraints.
- **Interactive Visual Analytics**:
  - Publication-ready Matplotlib performance dashboards and statistical performance reports.
  - Hardware-accelerated browser-based Candlestick & Trade Execution Replay Viewer (`replay_viewer.html`).
- **Decoupled Data Architecture**: Multi-threaded downloader pulling historical Kline (OHLCV) and Funding Rate archives directly from Binance Vision.

---

## 📁 Repository Architecture

```text
├── config/
│   └── config.py               # Centralized configuration dataclasses (Data, Strategy, Risk, Exit, Filters, System)
├── core/
│   ├── engine.py               # Event-driven backtesting execution engine
│   ├── data.py                 # Multi-asset local data loader & feature engineering pipeline
│   ├── portfolio.py            # Portfolio state, cash accounting, isolated margin, & trade tracking
│   ├── risk.py                 # Mathematical position sizing & quantitative risk filters (DSS, PDG, LDF, NRE)
│   └── strategy.py             # Strategy interface template & technical indicator definitions
├── analysis/
│   ├── stats.py                # Numba-accelerated Monte Carlo, drawdowns, Sharpe/Sortino/Calmar metrics
│   ├── reporting.py            # Comprehensive textual audit reports & multi-panel visual plots
│   └── replay.py               # JSON serialization for browser-based interactive execution replay
├── tools/
│   ├── download_data.py        # High-speed historical data downloader (Binance Vision + API tail)
│   ├── backtest.py             # Primary backtest runner with optional IS/OOS split validation
│   ├── robustness_test.py      # Parameter scrambling, Walk-Forward rolling optimization, & WFC analysis
│   ├── sensitivity_analysis.py # One-At-A-Time (OAAT) sensitivity & Random Forest stability analysis
│   ├── synthetic_block_test.py # Cross-asset synchronous block bootstrap & permutation tests
│   ├── optimize_risk.py        # Multiprocessing Optuna risk hyperparameter tuner
│   ├── run_replay_server.py    # Local HTTP server for browser replay viewer
│   └── replay_viewer.html      # Interactive HTML5/JS candlestick and trade replay dashboard
├── data_cache/                 # Local storage directory for Parquet / CSV historical market data
├── results/                    # Output directory for reports, plots, logs, and replay data
└── requirements.txt            # Python dependencies
```

---

## 🚀 Quick Start Guide

### 1. Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/your-username/backtest-robustness-engine.git
cd backtest-robustness-engine
pip install -r requirements.txt
```

### 2. Download Historical Market Data

Use the standalone data downloader tool to pull historical Kline (OHLCV) and Funding Rate data from Binance Vision directly into `data_cache/`:

```bash
# Download default symbols configured in config/config.py
python tools/download_data.py

# Download specific symbols, interval, and date range
python tools/download_data.py --symbols BTCUSDT ETHUSDT SOLUSDT --interval 4h --start "1 Jan, 2020" --end "29 Aug, 2026" --source futures

# Download ALL active USDT perpetual futures pairs on Binance
python tools/download_data.py --all --quote USDT --interval 4h --source futures

# Download ALL active USDC perpetual futures pairs
python tools/download_data.py --all --quote USDC --interval 1h --source futures
```

### 3. Run a Backtest

Execute the primary backtest engine:

```bash
python tools/backtest.py
```

- Results will be output to the console.
- A detailed statistical audit report is saved to `results/report.txt`.
- A multi-panel equity & drawdown chart is saved to `results/equity_curve.png`.
- Replay data is saved to `results/PORTFOLIO_replay_data.json`.

### 4. Launch the Interactive Replay Viewer

Visualize every trade execution, entry price, stop-loss trigger, take-profit hit, and liquidation level bar-by-bar on an interactive candlestick chart:

```bash
python tools/run_replay_server.py
```

This launches a local web server and automatically opens `http://localhost:8050/replay_viewer.html` in your browser.

---

## 🔬 Quantitative Robustness & Validation Suite

### A. Walk-Forward & Parameter Scrambling Test
Validates whether performance is robust across randomized parameter perturbations and tests for walk-forward degradation between In-Sample (IS) training and Out-of-Sample (OOS) live-forward regimes:

```bash
python tools/robustness_test.py --scramble-iterations 50 --wfa-windows 6 --wfa-is-pct 70
```

### B. Sensitivity & Cliff / Plateau Analysis
Performs systematic One-At-A-Time (OAAT) parameter sweeps, builds Random Forest meta-models to measure feature importance, and applies Benjamini-Hochberg FDR adjustments to identify parameter cliffs vs. stable plateaus:

```bash
# Systematic One-At-A-Time sweep
python tools/sensitivity_analysis.py --mode oaat

# Multi-parameter stochastic sweep
python tools/sensitivity_analysis.py --mode scramble --n-iter 100
```

### C. Synthetic Block Bootstrap Test
Constructs cross-asset synthetic price series using synchronous stationary block bootstrapping and geometric price reconstruction to test if the strategy's edge is statistically significant ($p < 0.01$) against scrambled market structures:

```bash
# Stationary block bootstrap simulation
python tools/synthetic_block_test.py --scenarios 100 --block-size 30 --method shuffle

# Permutation null-hypothesis test
python tools/synthetic_block_test.py --scenarios 100 --block-size 15 --method circular
```

### D. Multi-Objective Risk Optimization
Uses Optuna with multiprocessing workers to find optimal risk management parameters (e.g. `risk_per_trade_pct`, `take_profit_pct`, `atr_sl_multiplier`) subject to maximum drawdown constraints:

```bash
python tools/optimize_risk.py --trials 500 --workers 8
```

---

## 🛠️ How to Implement Custom Strategies

The codebase is built around a generic modular interface. To implement your own trading strategy, modify [`core/strategy.py`](file:///c:/Users/windows/Desktop/backtest&robustnesstest/core/strategy.py):

```python
class Strategy:
    def __init__(self, config):
        self.config = config

    def calculate_indicators(self, df: pd.DataFrame, symbol: str = None) -> pd.DataFrame:
        """
        Compute any technical indicators or custom features.
        Add indicator columns directly to the DataFrame (e.g. df['EMA_20'], df['RSI_14']).
        """
        # Example: Fast & Slow Moving Averages
        df['fast_sma'] = df['Close'].rolling(window=self.config.strategy.fast_period).mean()
        df['slow_sma'] = df['Close'].rolling(window=self.config.strategy.slow_period).mean()
        
        # Example: ATR for volatility-based stop-loss
        tr = np.maximum(df['High'] - df['Low'], np.maximum(
            abs(df['High'] - df['Close'].shift(1)),
            abs(df['Low'] - df['Close'].shift(1))
        ))
        df['atr'] = tr.rolling(window=self.config.exit.atr_period).mean()
        return df

    def check_entry_signal(self, symbol: str, sym_data: dict, i: int, current_pos: int, 
                           trade_info: dict, sym_cfg: dict, market_data_arrays: dict, 
                           portfolio=None) -> list:
        """
        Evaluate entry conditions. Return a list of signal dictionaries.
        """
        signals = []
        if current_pos == 0 and i > 0:
            # Example: Crossover logic
            if sym_data['fast_sma'][i] > sym_data['slow_sma'][i] and sym_data['fast_sma'][i-1] <= sym_data['slow_sma'][i-1]:
                entry_price = sym_data['Close'][i]
                sl_price = entry_price - (self.config.exit.atr_sl_multiplier * sym_data['atr'][i])
                signals.append({
                    'type': 'Long',
                    'exec_entry': entry_price,
                    'initial_sl': sl_price,
                    'metadata': {}
                })
        return signals

    def check_exit_signal(self, symbol: str, sym_data: dict, i: int, current_pos: int, 
                          trade_info: dict, sym_cfg: dict, market_data_arrays: dict, 
                          portfolio=None) -> list:
        """
        Evaluate exit conditions (Stop-Loss, Take-Profit, Trailing SL, Indicator Invalidation).
        """
        # Built-in helpers handle standard ATR stop-loss and take-profit percentages.
        # Custom logic can be injected here.
        return []
```

---

## 📊 Performance Metrics & Mathematical Definitions

The engine calculates institutional quantitative metrics:

| Metric | Formula / Description |
| :--- | :--- |
| **CAGR** | Compound Annual Growth Rate: $(\frac{V_{\text{final}}}{V_{\text{initial}}})^{1/\text{years}} - 1$ |
| **RAR** | Risk-Adjusted Return (Annualized return normalized by exposure) |
| **R-Cubed ($R^3$)** | Risk-adjusted quality metric: $\frac{\text{RAR}}{\text{Max Drawdown} \times \text{Average Drawdown}}$ |
| **Sharpe Ratio** | $\frac{\mathbb{E}[R_p - R_f]}{\sigma_p} \times \sqrt{365}$ |
| **Sortino Ratio** | $\frac{\mathbb{E}[R_p - R_f]}{\sigma_{\text{downside}}} \times \sqrt{365}$ |
| **Calmar Ratio** | $\frac{\text{CAGR}}{\text{Max Drawdown}}$ |
| **Profit Factor** | $\frac{\sum \text{Gross Profits}}{\sum \text{Gross Losses}}$ |
| **Walk-Forward Correlation (WFC)** | Spearman rank correlation of ranking order between IS and OOS test windows |

---

## 📜 License & Disclaimer

Distributed under the **MIT License**. See `LICENSE` for details.

> [!CAUTION]
> **Financial Disclaimer**: This software is intended strictly for quantitative research, backtesting, and educational purposes. Historical performance and backtested simulations are no guarantee of future trading performance. Cryptocurrency and derivatives trading involve substantial financial risk. Always test extensively before deploying capital in live markets.
