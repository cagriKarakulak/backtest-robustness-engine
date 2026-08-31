# -*- coding: utf-8 -*-
import os
import json
import numpy as np
import pandas as pd

def _clean_val(val, default=None):
    """Sanitizes NaN, Inf, and NumPy data types for JSON serialization."""
    if val is None or pd.isna(val):
        return default
    if isinstance(val, (np.floating, float)):
        if np.isnan(val) or np.isinf(val):
            return default
        return round(float(val), 6)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return int(pd.to_datetime(val).timestamp())
    return val

def export_replay_data(all_indicator_data, trades_df, all_timestamps, valid_symbols, config, output_filepath=None):
    """
    Exports backtest data into an optimized, compact JSON format for the Replay Chart UI.
    """
    if output_filepath is None:
        output_filepath = getattr(config.system, 'replay_data_filename', 'results/PORTFOLIO_replay_data.json')
        
    os.makedirs(os.path.dirname(os.path.abspath(output_filepath)), exist_ok=True)
    print(f"Exporting Replay Chart data to {output_filepath}...")
    
    master_index = pd.Index(all_timestamps)
    
    metadata = {
        'symbols': valid_symbols,
        'interval': getattr(config.data, 'interval', '4h'),
        'initial_capital': getattr(config.risk, 'initial_capital', 1000.0),
        'start_date': str(all_timestamps[0]) if len(all_timestamps) > 0 else "",
        'end_date': str(all_timestamps[-1]) if len(all_timestamps) > 0 else "",
        'fast_period': getattr(config.strategy, 'fast_period', 20),
        'slow_period': getattr(config.strategy, 'slow_period', 50),
    }
    
    symbols_data = {}
    
    for symbol in valid_symbols:
        df_sym = all_indicator_data.get(symbol)
        if df_sym is None or df_sym.empty:
            continue
            
        df_aligned = df_sym.reindex(master_index)
        is_missing = df_aligned['Close'].isna()
        df_aligned.ffill(inplace=True)
        
        if is_missing.any():
            df_aligned.loc[is_missing, 'Open'] = df_aligned.loc[is_missing, 'Close']
            df_aligned.loc[is_missing, 'High'] = df_aligned.loc[is_missing, 'Close']
            df_aligned.loc[is_missing, 'Low'] = df_aligned.loc[is_missing, 'Close']
            df_aligned.loc[is_missing, 'Volume'] = 0.0

        bars = []
        closes = df_aligned['Close'].values
        
        valid_indices = np.where(~np.isnan(closes) & (closes > 0))[0]
        if len(valid_indices) == 0:
            continue
            
        start_idx = valid_indices[0]
        end_idx = valid_indices[-1]
        
        for i in range(start_idx, end_idx + 1):
            ts_sec = int(pd.to_datetime(master_index[i]).timestamp())
            
            o = _clean_val(df_aligned['Open'].iloc[i], 0.0)
            h = _clean_val(df_aligned['High'].iloc[i], 0.0)
            l = _clean_val(df_aligned['Low'].iloc[i], 0.0)
            c = _clean_val(df_aligned['Close'].iloc[i], 0.0)
            v = _clean_val(df_aligned['Volume'].iloc[i], 0.0)
            
            sma_f = _clean_val(df_aligned['sma_fast'].iloc[i] if 'sma_fast' in df_aligned else None, None)
            sma_s = _clean_val(df_aligned['sma_slow'].iloc[i] if 'sma_slow' in df_aligned else None, None)
            atr_v = _clean_val(df_aligned['atr'].iloc[i] if 'atr' in df_aligned else None, None)
            
            bars.append([ts_sec, o, h, l, c, v, sma_f, sma_s, atr_v])
            
        sym_trades = []
        if trades_df is not None and not trades_df.empty and 'symbol' in trades_df.columns:
            df_t = trades_df[trades_df['symbol'] == symbol]
            for idx_row, row in df_t.iterrows():
                entry_ts = int(pd.to_datetime(row['entry_dt']).timestamp()) if pd.notnull(row.get('entry_dt')) else 0
                exit_ts = int(pd.to_datetime(row['exit_dt']).timestamp()) if pd.notnull(row.get('exit_dt')) else None
                pe_list = []
                raw_pes = row.get('partial_exits', None)
                if isinstance(raw_pes, list):
                    for pe in raw_pes:
                        pe_ts = int(pd.to_datetime(pe['time']).timestamp()) if pe.get('time') else 0
                        pe_list.append({
                            'time': pe_ts,
                            'price': _clean_val(pe.get('price'), 0.0),
                            'fraction': _clean_val(pe.get('fraction'), 0.0),
                            'size': _clean_val(pe.get('size'), 0.0),
                            'pnl': _clean_val(pe.get('pnl'), 0.0),
                            'reason': str(pe.get('reason', ''))
                        })

                sym_trades.append({
                    'id': _clean_val(row.get('trade_number', idx_row)),
                    'type': str(row.get('type', '')),
                    'entry_time': entry_ts,
                    'exit_time': exit_ts,
                    'avg_entry_price': _clean_val(row.get('avg_entry_price'), 0.0),
                    'exit_price': _clean_val(row.get('exit_price'), 0.0),
                    'pnl': _clean_val(row.get('pnl'), 0.0),
                    'pnl_pct': _clean_val(row.get('pnl_percentage', 0.0), 0.0),
                    'margin': _clean_val(row.get('initial_margin', row.get('total_usdt_used', 0.0)), 0.0),
                    'size': _clean_val(row.get('size'), 0.0),
                    'exit_reason': str(row.get('exit_reason', '')),
                    'partial_exits': pe_list
                })
                
        symbols_data[symbol] = {
            'bars': bars,
            'trades': sym_trades
        }
        
    export_payload = {
        'metadata': metadata,
        'symbols_data': symbols_data
    }
    
    try:
        with open(output_filepath, 'w', encoding='utf-8') as f:
            json.dump(export_payload, f, ensure_ascii=False)
        file_size_mb = os.path.getsize(output_filepath) / (1024 * 1024)
        print(f"Replay Chart data successfully exported! File size: {file_size_mb:.2f} MB")
        return True
    except Exception as e:
        import traceback
        print(f"ERROR exporting Replay Chart data: {e}")
        traceback.print_exc()
        return False
