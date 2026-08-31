# -*- coding: utf-8 -*-
"""
Local Market Data & Technical Indicator Manager
===============================================
Loads cached historical market data (Parquet/CSV) from local storage (data_cache/),
computes technical indicators defined by the strategy, performs data quality checks,
and constructs synchronized multi-asset time series arrays for the backtest engine.

Note: Data downloading is decoupled from the backtest engine. To fetch or update
historical market data, use the standalone tool: python tools/download_data.py
"""

import os
import sys
import traceback
import concurrent.futures
import pandas as pd
from datetime import timezone
from tqdm import tqdm

from config.config import BacktestConfig

def _process_symbol_data_global(symbol, config):
    """
    Worker function executed in parallel across CPU cores.
    Loads local cached price and funding data, computes strategy indicators,
    and returns aligned DataFrames.
    """
    from core.strategy import Strategy
    try:
        dm = DataManager(config)
        ext = getattr(config.data, 'data_format', 'parquet')
        if ext not in ['parquet', 'csv']:
            ext = 'parquet'
            
        data_filename = os.path.join(
            config.data.data_directory, 
            f"{symbol}_{config.data.interval}_{config.data.market_data_source}_data.{ext}"
        )
        funding_filename = os.path.join(
            config.data.data_directory, 
            f"{symbol}_funding_rates.{ext}"
        )
        
        df_raw = dm.get_kline_data(
            symbol, config.data.interval, config.data.start_date_str, config.data.end_date_str, data_filename
        )
        if df_raw is None or df_raw.empty:
            return symbol, None, None, None
            
        dm.check_data_quality(df_raw, symbol)
        
        # Minimum Bar Rule: Require sufficient historical bars for indicators
        if getattr(config.strategy, 'enable_minimum_bar_rule', True):
            min_bars_needed = getattr(config.strategy, 'minimum_bars_required', 50)
            if len(df_raw) < min_bars_needed:
                print(f"[{symbol}] Insufficient bars: {len(df_raw)} < {min_bars_needed}. Skipping.")
                return symbol, None, None, None
        
        df_funding = dm.get_funding_rate_data(
            symbol, config.data.start_date_str, config.data.end_date_str, funding_filename
        )
        
        strategy = Strategy(config)
        df_indicators = strategy.calculate_indicators(df_raw.copy(), symbol=symbol)
        if df_indicators is None or df_indicators.dropna(subset=['Close']).empty:
            return symbol, None, None, None
            
        return symbol, df_raw, df_funding, df_indicators
    except Exception as e:
        print(f"Error processing {symbol}: {e}")
        traceback.print_exc()
        return symbol, None, None, None

class DataManager:
    """
    Manages local historical market data access (Parquet/CSV) and feature engineering.
    """
    def __init__(self, config, offline_mode=True):
        self.config = config
        os.makedirs(self.config.data.data_directory, exist_ok=True)

    # -------------------------------------------------------------------------
    # DISK I/O (PARQUET & CSV LOADING)
    # -------------------------------------------------------------------------
    def _load_cached_kline_data(self, filepath):
        """Loads cached kline data from Parquet/CSV; guarantees UTC timezone index."""
        if os.path.exists(filepath):
            try:
                if filepath.endswith('.parquet'):
                    df = pd.read_parquet(filepath, engine='pyarrow')
                else:
                    df = pd.read_csv(filepath, index_col='Timestamp', encoding='utf-8')
                if df.index.tz is None:
                    df.index = pd.to_datetime(df.index, utc=True)
                else:
                    df.index = df.index.tz_convert('UTC')
                return df
            except Exception as e:
                print(f"Warning: Could not read {filepath}: {e}")

        # If Parquet was requested but not found, check CSV alternative
        if filepath.endswith('.parquet'):
            csv_path = filepath[:-8] + '.csv'
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path, index_col='Timestamp', encoding='utf-8')
                    df.index = pd.to_datetime(df.index, utc=True)
                    return df
                except Exception:
                    pass
        elif filepath.endswith('.csv'):
            parquet_path = filepath[:-4] + '.parquet'
            if os.path.exists(parquet_path):
                try:
                    df = pd.read_parquet(parquet_path, engine='pyarrow')
                    df.index = pd.to_datetime(df.index, utc=True)
                    return df
                except Exception:
                    pass
        return None

    def _load_cached_funding_data(self, filepath):
        """Loads cached funding data from Parquet/CSV; guarantees UTC timezone index."""
        if os.path.exists(filepath):
            try:
                if filepath.endswith('.parquet'):
                    df = pd.read_parquet(filepath, engine='pyarrow')
                else:
                    df = pd.read_csv(filepath, index_col='fundingTime', encoding='utf-8')
                if df.index.tz is None:
                    df.index = pd.to_datetime(df.index, utc=True)
                else:
                    df.index = df.index.tz_convert('UTC')
                return df
            except Exception as e:
                print(f"Warning: Could not read {filepath}: {e}")

        if filepath.endswith('.parquet'):
            csv_path = filepath[:-8] + '.csv'
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path, index_col='fundingTime', encoding='utf-8')
                    df.index = pd.to_datetime(df.index, utc=True)
                    return df
                except Exception:
                    pass
        elif filepath.endswith('.csv'):
            parquet_path = filepath[:-4] + '.parquet'
            if os.path.exists(parquet_path):
                try:
                    df = pd.read_parquet(parquet_path, engine='pyarrow')
                    df.index = pd.to_datetime(df.index, utc=True)
                    return df
                except Exception:
                    pass
        return None

    # -------------------------------------------------------------------------
    # LOCAL DATA RETRIEVAL
    # -------------------------------------------------------------------------
    def get_kline_data(self, symbol, interval, start_str, end_str, filename):
        """
        Loads local kline data and filters by date range [start_str, end_str].
        """
        start_dt = pd.to_datetime(start_str, utc=True)
        end_dt = pd.to_datetime(end_str, utc=True) if end_str else pd.Timestamp.now(tz=timezone.utc)

        df_cache = self._load_cached_kline_data(filename)
        if df_cache is not None and not df_cache.empty:
            df_filtered = df_cache[(df_cache.index >= start_dt) & (df_cache.index <= end_dt)].copy()
            if not df_filtered.empty:
                return df_filtered

        print(f"[ERROR] Data file not found for symbol '{symbol}': '{filename}'")
        print(f"  -> Please download historical data first by running: python tools/download_data.py --symbols {symbol}")
        return None

    # Backward compatibility alias
    def get_binance_data(self, symbol, interval, start_str, end_str, filename):
        return self.get_kline_data(symbol, interval, start_str, end_str, filename)

    def get_funding_rate_data(self, symbol, start_str, end_str, filename):
        """
        Loads local funding rate history and filters by date range.
        """
        start_dt = pd.to_datetime(start_str, utc=True)
        end_dt = pd.to_datetime(end_str, utc=True) if end_str else pd.Timestamp.now(tz=timezone.utc)

        df_cache = self._load_cached_funding_data(filename)
        if df_cache is not None and not df_cache.empty:
            df_filtered = df_cache[(df_cache.index >= start_dt) & (df_cache.index <= end_dt)].copy()
            return df_filtered

        return pd.DataFrame(columns=['fundingRate'])

    # Backward compatibility alias
    def get_binance_funding_rate_data(self, symbol, start_str, end_str, filename):
        return self.get_funding_rate_data(symbol, start_str, end_str, filename)

    def check_data_quality(self, df, symbol, threshold_hours=4):
        """Inspects potential timestamp gaps in the price series."""
        if df is None or df.empty:
            return
        time_diff = df.index.to_series().diff()
        gaps = time_diff[time_diff > pd.Timedelta(hours=threshold_hours + 0.1)]
        if not gaps.empty:
            pass

    # -------------------------------------------------------------------------
    # MULTI-ASSET PREPARATION
    # -------------------------------------------------------------------------
    def prepare_data(self):
        """
        Prepares and aligns multi-asset price, funding, and indicator datasets in parallel.
        """
        all_kline_data = {}
        all_funding_data = {}
        all_indicator_data = {}
        all_timestamps_set = set()
        valid_symbols_for_backtest = []

        # Filter out excluded symbols
        excluded_set = set(getattr(self.config.data, 'excluded_symbols', []))
        if excluded_set:
            original_count = len(self.config.data.symbols_to_test)
            self.config.data.symbols_to_test = [s for s in self.config.data.symbols_to_test if s not in excluded_set]
            removed = original_count - len(self.config.data.symbols_to_test)
            if removed > 0:
                print(f"Excluded {removed} symbols from symbols_to_test: {excluded_set}")

        total_symbols = len(self.config.data.symbols_to_test)
        print(f"\n{'='*70}\nPreparing data for Portfolio: {total_symbols} symbols using multiprocessing\n{'='*70}")
        
        workers = os.cpu_count()
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_process_symbol_data_global, sym, self.config): sym for sym in self.config.data.symbols_to_test}
            
            with tqdm(total=total_symbols, desc="Loading & Processing Data", unit="sym", dynamic_ncols=True) as pbar:
                for future in concurrent.futures.as_completed(futures):
                    sym = futures[future]
                    try:
                        symbol, df_raw, df_funding, df_indicators = future.result()
                        if df_indicators is not None:
                            all_kline_data[symbol] = df_raw
                            all_funding_data[symbol] = df_funding
                            all_indicator_data[symbol] = df_indicators
                            all_timestamps_set.update(df_indicators.index)
                            valid_symbols_for_backtest.append(symbol)
                            pbar.set_postfix_str(f"{symbol} OK ({len(valid_symbols_for_backtest)} valid)")
                        else:
                            pbar.set_postfix_str(f"{sym} Excluded / Missing")
                    except Exception as e:
                        pbar.set_postfix_str(f"{sym} Error: {e}")
                    finally:
                        pbar.update(1)

        valid_symbols_for_backtest = [sym for sym in self.config.data.symbols_to_test if sym in valid_symbols_for_backtest]

        if not valid_symbols_for_backtest:
            print("\n[FATAL] No valid data found for symbols in 'data_cache/'.")
            print("Please run the data downloader first: python tools/download_data.py")
            sys.exit(1)
            
        print(f"\nSuccessfully prepared data for: {len(valid_symbols_for_backtest)} symbols ({', '.join(valid_symbols_for_backtest[:10])}{'...' if len(valid_symbols_for_backtest) > 10 else ''})")
        return all_indicator_data, all_funding_data, sorted(list(all_timestamps_set)), valid_symbols_for_backtest
