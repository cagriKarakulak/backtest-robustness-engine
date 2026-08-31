# -*- coding: utf-8 -*-
"""
Historical Market Data & Funding Rate Downloader
================================================
Downloads historical Kline (OHLCV) and Funding Rate data from Binance Vision
(public high-speed archive) with optional Binance REST API fallback for 
recent tail bars. Saves structured Parquet/CSV files directly to data_cache/.

Features:
- Single / multi symbol downloads (e.g. --symbols BTCUSDT ETHUSDT)
- Universal all-pairs download (e.g. --all --quote USDT or --all --quote USDC)
- Configurable timeframes, date ranges, parallel workers, and formats
"""

import os
import sys
import io
import time
import json
import zipfile
import urllib.request
import argparse
import concurrent.futures
from datetime import timedelta, timezone
import pandas as pd
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from config.config import BacktestConfig

try:
    from binance.client import Client
    from binance.enums import HistoricalKlinesType
except ImportError:
    Client = None
    HistoricalKlinesType = None

DEFAULT_STABLECOINS = {
    'USDCUSDT', 'BUSDUSDT', 'FDUSDUSDT', 'TUSDUSDT', 'EURUSDT', 'USDPUSDT', 'AEURUSDT',
    'USDTUSDC', 'BUSDUSDC', 'FDUSDUSDC', 'TUSDUSDC', 'EURUSDC'
}

def get_symbol_multiplier_and_spot_name(symbol):
    """
    Normalizes meme coins and multi-unit symbols.
    Example: 1000PEPEUSDT -> (1000.0, 'PEPEUSDT')
    """
    if symbol.startswith("1000000"):
        return 1000000.0, symbol.replace("1000000", "", 1)
    elif symbol.startswith("1000"):
        return 1000.0, symbol.replace("1000", "", 1)
    elif symbol.startswith("1M"):
        return 1000000.0, symbol.replace("1M", "", 1)
    return 1.0, symbol

def fetch_all_exchange_symbols(quote="USDT", is_futures=True, client=None, stablecoins_to_ignore=None, delisted_to_include=None):
    """
    Fetches all active trading pairs for a given quote asset (e.g. USDT, USDC)
    directly from Binance public endpoints or client.
    """
    if stablecoins_to_ignore is None:
        stablecoins_to_ignore = DEFAULT_STABLECOINS
    else:
        stablecoins_to_ignore = set(stablecoins_to_ignore).union(DEFAULT_STABLECOINS)
        
    quote = quote.upper()
    symbols = []
    
    try:
        if is_futures:
            url = "https://fapi.binance.com/fapi/v1/exchangeInfo"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                for s in data.get('symbols', []):
                    sym = s.get('symbol', '')
                    if sym.endswith(quote) and s.get('contractType') == 'PERPETUAL' and s.get('status') == 'TRADING':
                        if sym not in stablecoins_to_ignore:
                            symbols.append(sym)
        else:
            url = "https://api.binance.com/api/v3/exchangeInfo"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                for s in data.get('symbols', []):
                    sym = s.get('symbol', '')
                    if sym.endswith(quote) and s.get('status') == 'TRADING' and s.get('isSpotTradingAllowed', True):
                        if sym not in stablecoins_to_ignore:
                            symbols.append(sym)
    except Exception as e:
        print(f"[INFO] Direct HTTP exchange info query failed ({e}). Attempting client fallback...")
        if client is not None:
            try:
                if is_futures:
                    info = client.futures_exchange_info()
                    for s in info.get('symbols', []):
                        sym = s.get('symbol', '')
                        if sym.endswith(quote) and s.get('contractType') == 'PERPETUAL' and s.get('status') == 'TRADING':
                            if sym not in stablecoins_to_ignore:
                                symbols.append(sym)
                else:
                    info = client.get_exchange_info()
                    for s in info.get('symbols', []):
                        sym = s.get('symbol', '')
                        if sym.endswith(quote) and s.get('status') == 'TRADING':
                            if sym not in stablecoins_to_ignore:
                                symbols.append(sym)
            except Exception as e2:
                print(f"[WARNING] Client exchange info also failed: {e2}")

    if delisted_to_include:
        for sym in delisted_to_include:
            if sym.endswith(quote) and sym not in symbols and sym not in stablecoins_to_ignore:
                symbols.append(sym)
                
    return sorted(list(set(symbols)))

def _fetch_vision_zip(url):
    """Safely downloads a single zip archive from Binance Vision."""
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read()
    except Exception:
        return None

def _parse_kline_zip(content):
    """Extracts kline DataFrame from zip content."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            csv_name = z.namelist()[0]
            with z.open(csv_name) as f:
                df = pd.read_csv(f, header=None)
                if df.empty:
                    return None
                first_val = str(df.iloc[0, 0]).strip().lower()
                if first_val in ['open_time', 'timestamp', 'open-time', 'opentime'] or not first_val.replace('.', '').isdigit():
                    df = df.iloc[1:].copy()
                df = df.iloc[:, [0, 1, 2, 3, 4, 5]].copy()
                df.columns = ['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']
                df['Timestamp'] = pd.to_numeric(df['Timestamp'], errors='coerce')
                df.dropna(subset=['Timestamp'], inplace=True)
                df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='ms', utc=True)
                df.set_index('Timestamp', inplace=True)
                for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                return df
    except Exception:
        return None

def _parse_funding_zip(content):
    """Extracts funding rate DataFrame from zip content."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            csv_name = z.namelist()[0]
            with z.open(csv_name) as f:
                df = pd.read_csv(f, header=None)
                if df.empty:
                    return None
                first_val = str(df.iloc[0, 0]).strip().lower()
                if first_val in ['calc_time', 'fundingtime', 'timestamp'] or not first_val.replace('.', '').isdigit():
                    df = df.iloc[1:].copy()
                time_col = 0
                rate_col = 2 if df.shape[1] >= 3 else 1
                df = df.iloc[:, [time_col, rate_col]].copy()
                df.columns = ['fundingTime', 'fundingRate']
                df['fundingTime'] = pd.to_numeric(df['fundingTime'], errors='coerce')
                df.dropna(subset=['fundingTime'], inplace=True)
                df['fundingTime'] = pd.to_datetime(df['fundingTime'], unit='ms', utc=True)
                df.set_index('fundingTime', inplace=True)
                df['fundingRate'] = pd.to_numeric(df['fundingRate'], errors='coerce')
                return df
    except Exception:
        return None

class DataDownloader:
    def __init__(self, data_dir="data_cache", workers=8, is_futures=True, client=None):
        self.data_dir = data_dir
        self.workers = workers
        self.is_futures = is_futures
        self.client = client
        os.makedirs(self.data_dir, exist_ok=True)

    def fetch_klines_vision(self, symbol, interval, start_dt, end_dt):
        base_url = 'https://data.binance.vision/data/futures/um' if self.is_futures else 'https://data.binance.vision/data/spot'
        fetch_symbol = symbol
        spot_multiplier = 1.0
        if not self.is_futures:
            spot_multiplier, fetch_symbol = get_symbol_multiplier_and_spot_name(symbol)
            
        now = pd.Timestamp.now(tz=timezone.utc)
        current_month_start = pd.Timestamp(year=now.year, month=now.month, day=1, tz=timezone.utc)
        
        urls_to_fetch = []
        
        # Monthly archives
        cur = pd.Timestamp(year=start_dt.year, month=start_dt.month, day=1, tz=timezone.utc)
        while cur <= end_dt and cur < current_month_start:
            url = f"{base_url}/monthly/klines/{fetch_symbol}/{interval}/{fetch_symbol}-{interval}-{cur.year}-{cur.month:02d}.zip"
            urls_to_fetch.append(url)
            cur = cur + pd.DateOffset(months=1)
            
        # Daily archives
        cur_day = max(cur, pd.Timestamp(year=start_dt.year, month=start_dt.month, day=start_dt.day, tz=timezone.utc))
        yesterday = now - pd.Timedelta(days=1)
        while cur_day <= end_dt and cur_day <= yesterday:
            url = f"{base_url}/daily/klines/{fetch_symbol}/{interval}/{fetch_symbol}-{interval}-{cur_day.year}-{cur_day.month:02d}-{cur_day.day:02d}.zip"
            urls_to_fetch.append(url)
            cur_day = cur_day + pd.DateOffset(days=1)
            
        if not urls_to_fetch:
            return None
            
        dfs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as executor:
            future_to_url = {executor.submit(_fetch_vision_zip, u): u for u in urls_to_fetch}
            for future in concurrent.futures.as_completed(future_to_url):
                content = future.result()
                if content:
                    df_chunk = _parse_kline_zip(content)
                    if df_chunk is not None and not df_chunk.empty:
                        dfs.append(df_chunk)
                        
        if not dfs:
            return None
            
        df_all = pd.concat(dfs)
        df_all.sort_index(inplace=True)
        df_all = df_all[~df_all.index.duplicated(keep='first')]
        
        if spot_multiplier != 1.0:
            for col in ['Open', 'High', 'Low', 'Close']:
                df_all[col] = df_all[col] * spot_multiplier
            df_all['Volume'] = df_all['Volume'] / spot_multiplier
            
        return df_all

    def fetch_funding_vision(self, symbol, start_dt, end_dt):
        if not self.is_futures:
            return pd.DataFrame(columns=['fundingRate'])
            
        base_url = 'https://data.binance.vision/data/futures/um'
        urls_to_fetch = []
        cur = pd.Timestamp(year=start_dt.year, month=start_dt.month, day=1, tz=timezone.utc)
        now = pd.Timestamp.now(tz=timezone.utc)
        
        while cur <= end_dt and cur <= now:
            url = f"{base_url}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{cur.year}-{cur.month:02d}.zip"
            urls_to_fetch.append(url)
            cur = cur + pd.DateOffset(months=1)
            
        if not urls_to_fetch:
            return None
            
        dfs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as executor:
            future_to_url = {executor.submit(_fetch_vision_zip, u): u for u in urls_to_fetch}
            for future in concurrent.futures.as_completed(future_to_url):
                content = future.result()
                if content:
                    df_chunk = _parse_funding_zip(content)
                    if df_chunk is not None and not df_chunk.empty:
                        dfs.append(df_chunk)
                        
        if not dfs:
            return None
            
        df_all = pd.concat(dfs)
        df_all.sort_index(inplace=True)
        df_all = df_all[~df_all.index.duplicated(keep='first')]
        return df_all

    def fetch_klines_api(self, symbol, interval, start_dt, end_dt):
        if self.client is None or HistoricalKlinesType is None:
            return None
        try:
            start_str = start_dt.strftime("%Y-%m-%d %H:%M:%S")
            end_str = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
            
            if self.is_futures:
                klines = self.client.get_historical_klines(symbol, interval, start_str, end_str, klines_type=HistoricalKlinesType.FUTURES)
                if not klines:
                    return None
                df = pd.DataFrame(klines, columns=['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume', 'Close_time', 'Quote_asset_volume', 'Number_of_trades', 'Taker_buy_base_asset_volume', 'Taker_buy_quote_asset_volume', 'Ignore'])
                df = df[['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
                df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='ms', utc=True)
                df.set_index('Timestamp', inplace=True)
                for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                    df[col] = pd.to_numeric(df[col])
                return df
            else:
                spot_multiplier, spot_symbol = get_symbol_multiplier_and_spot_name(symbol)
                klines = self.client.get_historical_klines(spot_symbol, interval, start_str, end_str, klines_type=HistoricalKlinesType.SPOT)
                if not klines:
                    return None
                df = pd.DataFrame(klines, columns=['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume', 'Close_time', 'Quote_asset_volume', 'Number_of_trades', 'Taker_buy_base_asset_volume', 'Taker_buy_quote_asset_volume', 'Ignore'])
                df = df[['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
                df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='ms', utc=True)
                df.set_index('Timestamp', inplace=True)
                for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                    df[col] = pd.to_numeric(df[col])
                if spot_multiplier != 1.0:
                    for col in ['Open', 'High', 'Low', 'Close']:
                        df[col] = df[col] * spot_multiplier
                    df['Volume'] = df['Volume'] / spot_multiplier
                return df
        except Exception as e:
            print(f"[{symbol}] API error: {e}")
            return None

    def fetch_funding_api(self, symbol, start_dt, end_dt):
        if self.client is None or not self.is_futures:
            return None
        try:
            start_ts = int(start_dt.timestamp() * 1000)
            end_ts = int(end_dt.timestamp() * 1000) if end_dt else None
            all_funding = []
            cur_ts = start_ts
            while True:
                if end_ts and cur_ts > end_ts:
                    break
                rates = None
                for _ in range(3):
                    try:
                        rates = self.client.futures_funding_rate(symbol=symbol, startTime=cur_ts, endTime=end_ts, limit=1000)
                        break
                    except Exception:
                        time.sleep(1)
                if not rates:
                    break
                all_funding.extend(rates)
                if len(rates) < 1000:
                    break
                last_ts = rates[-1]['fundingTime']
                if end_ts and last_ts >= end_ts:
                    break
                if last_ts < cur_ts:
                    break
                cur_ts = last_ts + 1
                time.sleep(0.2)
                
            if not all_funding:
                return None
            df = pd.DataFrame(all_funding)
            df['fundingTime'] = pd.to_datetime(df['fundingTime'], unit='ms', utc=True)
            df.set_index('fundingTime', inplace=True)
            df['fundingRate'] = pd.to_numeric(df['fundingRate'])
            df = df[['fundingRate']]
            df.sort_index(inplace=True)
            df = df[~df.index.duplicated(keep='first')]
            return df
        except Exception as e:
            print(f"[{symbol}] Funding API error: {e}")
            return None

    def save_df(self, df, filepath, fmt="parquet"):
        if df is None or df.empty:
            return
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        if fmt == "parquet":
            df.to_parquet(filepath, engine='pyarrow', compression='snappy')
        else:
            df.to_csv(filepath, encoding='utf-8')

    def download_symbol(self, symbol, interval, start_str, end_str, fmt="parquet", fetch_funding=True):
        start_dt = pd.to_datetime(start_str, utc=True)
        end_dt = pd.to_datetime(end_str, utc=True) if end_str else pd.Timestamp.now(tz=timezone.utc)
        
        # 1. Download Price Klines
        df_vision = self.fetch_klines_vision(symbol, interval, start_dt, end_dt)
        df_tail = None
        if df_vision is not None and not df_vision.empty:
            max_ts = df_vision.index.max()
            if max_ts < (end_dt - pd.Timedelta(hours=4)) and self.client is not None:
                tail_start = max_ts + pd.Timedelta(minutes=1)
                df_tail = self.fetch_klines_api(symbol, interval, tail_start, end_dt)
        elif self.client is not None:
            df_tail = self.fetch_klines_api(symbol, interval, start_dt, end_dt)

        chunks = [df for df in [df_vision, df_tail] if df is not None and not df.empty]
        if chunks:
            df_kline = pd.concat(chunks)
            df_kline.sort_index(inplace=True)
            df_kline = df_kline[~df_kline.index.duplicated(keep='first')]
            source_tag = "futures" if self.is_futures else "spot"
            kline_path = os.path.join(self.data_dir, f"{symbol}_{interval}_{source_tag}_data.{fmt}")
            self.save_df(df_kline, kline_path, fmt=fmt)
            kline_bars = len(df_kline)
        else:
            kline_bars = 0

        # 2. Download Funding Rates
        funding_bars = 0
        if fetch_funding and self.is_futures:
            df_f_vision = self.fetch_funding_vision(symbol, start_dt, end_dt)
            df_f_tail = None
            if df_f_vision is not None and not df_f_vision.empty:
                max_f_ts = df_f_vision.index.max()
                if max_f_ts < (end_dt - pd.Timedelta(hours=12)) and self.client is not None:
                    df_f_tail = self.fetch_funding_api(symbol, max_f_ts + pd.Timedelta(minutes=1), end_dt)
            elif self.client is not None:
                df_f_tail = self.fetch_funding_api(symbol, start_dt, end_dt)

            f_chunks = [df for df in [df_f_vision, df_f_tail] if df is not None and not df.empty]
            if f_chunks:
                df_funding = pd.concat(f_chunks)
                df_funding.sort_index(inplace=True)
                df_funding = df_funding[~df_funding.index.duplicated(keep='first')]
            else:
                df_funding = pd.DataFrame(columns=['fundingRate'])
                
            funding_path = os.path.join(self.data_dir, f"{symbol}_funding_rates.{fmt}")
            self.save_df(df_funding, funding_path, fmt=fmt)
            funding_bars = len(df_funding)

        return symbol, kline_bars, funding_bars

def main():
    parser = argparse.ArgumentParser(description="Binance Historical Market Data & Funding Rate Downloader")
    parser.add_argument('--symbols', nargs='+', default=None, help='List of symbols (e.g. BTCUSDT ETHUSDT SOLUSDT) or "all"')
    parser.add_argument('--all', action='store_true', help='Download all active pairs for the given quote asset (e.g. all USDT or USDC pairs)')
    parser.add_argument('--quote', type=str, default=None, help='Quote asset to filter when downloading all pairs (e.g. USDT, USDC)')
    parser.add_argument('--interval', type=str, default=None, help='Kline interval (e.g. 4h, 1h, 1d)')
    parser.add_argument('--start', type=str, default=None, help='Start date (e.g. "1 Jan, 2020")')
    parser.add_argument('--end', type=str, default=None, help='End date (e.g. "29 Aug, 2026")')
    parser.add_argument('--source', type=str, choices=['futures', 'spot'], default=None, help='Market data source')
    parser.add_argument('--format', type=str, choices=['parquet', 'csv'], default=None, help='Storage format')
    parser.add_argument('--workers', type=int, default=None, help='Parallel download workers')
    parser.add_argument('--data_dir', type=str, default=None, help='Data cache directory path')

    args = parser.parse_args()
    config = BacktestConfig()

    interval = args.interval if args.interval is not None else config.data.interval
    start_str = args.start if args.start is not None else config.data.start_date_str
    end_str = args.end if args.end is not None else config.data.end_date_str
    market_source = args.source if args.source is not None else getattr(config.data, 'market_data_source', 'futures')
    quote = args.quote.upper() if args.quote is not None else getattr(config.data, 'quote_currency', 'USDT').upper()
    fmt = args.format if args.format is not None else getattr(config.data, 'data_format', 'parquet')
    workers = args.workers if args.workers is not None else getattr(config.data, 'download_workers', 8)
    data_dir = args.data_dir if args.data_dir is not None else config.data.data_directory

    is_futures = (market_source == 'futures')

    client = None
    if Client is not None:
        try:
            client = Client(requests_params={"verify": False})
        except Exception:
            client = None

    # Determine symbols list
    download_all = args.all or (args.symbols and len(args.symbols) == 1 and args.symbols[0].lower() == 'all')

    if download_all:
        print(f"\n[INFO] Fetching all active {quote} pairs from Binance ({market_source.upper()})...")
        symbols = fetch_all_exchange_symbols(
            quote=quote, 
            is_futures=is_futures, 
            client=client,
            stablecoins_to_ignore=getattr(config.data, 'stablecoins_to_ignore', None),
            delisted_to_include=getattr(config.data, 'delisted_symbols_to_include', None)
        )
        print(f"[INFO] Discovered {len(symbols)} {quote} pairs.")
    elif args.symbols is not None:
        symbols = args.symbols
    else:
        symbols = config.data.symbols_to_test

    if not symbols:
        print("[ERROR] No symbols found to download. Please specify --symbols or use --all.")
        sys.exit(1)

    print("=" * 75)
    print("  BINANCE HISTORICAL MARKET DATA DOWNLOADER")
    print("=" * 75)
    print(f"  Symbols Count : {len(symbols)} pairs")
    print(f"  Quote Asset   : {quote}")
    print(f"  Interval      : {interval}")
    print(f"  Date Range    : {start_str}  ->  {end_str}")
    print(f"  Market Source : {market_source.upper()}")
    print(f"  Storage Format: {fmt.upper()} (in '{data_dir}/')")
    print(f"  Workers       : {workers}")
    print("=" * 75 + "\n")

    downloader = DataDownloader(data_dir=data_dir, workers=workers, is_futures=is_futures, client=client)

    successful = 0
    failed = 0

    with tqdm(total=len(symbols), desc="Downloading Market Data", unit="symbol") as pbar:
        for sym in symbols:
            try:
                sym_name, klines_count, funding_count = downloader.download_symbol(
                    sym, interval, start_str, end_str, fmt=fmt, fetch_funding=is_futures
                )
                if klines_count > 0:
                    successful += 1
                    pbar.set_postfix_str(f"{sym_name} OK ({klines_count} bars)")
                else:
                    failed += 1
                    pbar.set_postfix_str(f"{sym_name} NO DATA")
            except Exception as e:
                failed += 1
                pbar.set_postfix_str(f"{sym} ERROR: {e}")
            finally:
                pbar.update(1)

    print(f"\nDownload completed: {successful} successful, {failed} failed.")
    print(f"Data files are available in: {os.path.abspath(data_dir)}\n")

if __name__ == '__main__':
    main()
