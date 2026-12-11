"""Ezee Kits feature engineering, ported verbatim.

Source: https://github.com/Ezee-Kits/FOREX-TRADING-BOT (MIT, (c) 2026 Ezee Kits)
The saved LightGBM bundles in ``models/ezee`` were trained on exactly these
columns, so the order and the formulas must not drift.  Heavy imports stay
inside the function: the bot, the simulator and the test suite must import
this module on machines without ``ta``/``scipy`` installed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_features(df):
    import ta  # noqa: F401 - used by the ported formulas below
    from scipy.stats import entropy
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df["Close"] = pd.to_numeric(df["Close"])
    df["High"] = pd.to_numeric(df["High"])
    df["Low"] = pd.to_numeric(df["Low"])
    df["Open"] = pd.to_numeric(df["Open"])
    df["Volume"] = pd.to_numeric(df["Volume"])

    df['Hour'] = df['Date'].dt.hour
    df['london_session'] = ((df['Hour'] >= 7) & (df['Hour'] <= 16)).astype(int)
    df['ny_session'] = ((df['Hour'] >= 13) & (df['Hour'] <= 22)).astype(int)
    df['asia_session'] = ((df['Hour'] >= 0) & (df['Hour'] <= 8)).astype(int)
    df['Weekday'] = df['Date'].dt.weekday

    vol_change = df['Volume'].pct_change()
    df["ATR"] = ta.volatility.average_true_range(df["High"], df["Low"], df["Close"], window=15)
    df['candle_dir'] = (df['Close'] > df['Open']).astype(int)

    for WINDOW in [10, 14, 20, 50, 100, 200]:
        df[f'EMA_{WINDOW}'] = ta.trend.ema_indicator(df['Close'], window=WINDOW)
        df[f'SMA_{WINDOW}'] = ta.trend.sma_indicator(df['Close'], window=WINDOW)
        df[f'WMA_{WINDOW}'] = ta.trend.wma_indicator(df['Close'], window=WINDOW)
        df[f'RSI_{WINDOW}'] = ta.momentum.rsi(df['Close'], window=WINDOW)
        df[f'ATR_{WINDOW}'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'], window=WINDOW)
        df[f'ADX_{WINDOW}'] = ta.trend.adx(df['High'], df['Low'], df['Close'], window=WINDOW)
        df[f'KAMA_{WINDOW}'] = ta.momentum.KAMAIndicator(close=df['Close'], window=WINDOW).kama()
        df[f'Volume_change_{WINDOW}'] = vol_change.rolling(WINDOW).mean()
        df[f"ATR_{WINDOW}"] = ta.volatility.average_true_range(df["High"], df["Low"], df["Close"], window=WINDOW)

        bb = ta.volatility.BollingerBands(df["Close"], window=WINDOW)
        df[f"BB_H_{WINDOW}"] = bb.bollinger_hband()
        df[f"BB_L_{WINDOW}"] = bb.bollinger_lband() 
        df[f"bollinger_width_{WINDOW}"] = df[f"BB_H_{WINDOW}"] - df[f"BB_L_{WINDOW}"]

        ema = ta.trend.EMAIndicator(close=df['Close'], window=WINDOW).ema_indicator()
        ema_of_ema = ta.trend.EMAIndicator(close=ema, window=WINDOW).ema_indicator()
        df[f'DEMA_{WINDOW}'] = 2 * ema - ema_of_ema
        ema2 = ema_of_ema
        ema3 = ta.trend.EMAIndicator(close=ema2, window=WINDOW).ema_indicator()
        df[f'TEMA_{WINDOW}'] = 3 * ema - 3 * ema2 + ema3

        df[f'ATR_MEAN_{WINDOW}'] = df['ATR'].rolling(WINDOW).mean()
        df[f'dist_to_prev_high_{WINDOW}'] = (df['Close'] - df['High'].rolling(WINDOW).max()) / df['ATR']
        df[f'dist_to_prev_low_{WINDOW}'] = (df['Close'] - df['Low'].rolling(WINDOW).min()) / df['ATR']
    
        vol_mean = df['Volume'].rolling(WINDOW).mean()
        vol_std  = df['Volume'].rolling(WINDOW).std()
        df[f'volume_spike_{WINDOW}'] = (df['Volume'] > (vol_mean + vol_std)).astype(int)
        df[f'vol_candle_signal_{WINDOW}'] = ((df['candle_dir'] == 1) &(df[f'volume_spike_{WINDOW}'] == 1)).astype(int)

        df[f'Dist_to_Recent_High_{WINDOW}'] = (df['High'].rolling(WINDOW).max() - df['Close']) / df['ATR']
        df[f'Dist_to_Recent_Low_{WINDOW}'] = (df['Close'] - df['Low'].rolling(WINDOW).min()) / df['ATR']
        df[f'Dist_to_Rolling_Max_{WINDOW}'] = (df['Close'].rolling(WINDOW).max() - df['Close']) / df['ATR']
        df[f'Dist_to_Rolling_Min_{WINDOW}'] = (df['Close'] - df['Close'].rolling(WINDOW).min()) / df['ATR']
        df[f'Rolling_Mean_Volume_{WINDOW}'] = df["Volume"].rolling(window=WINDOW).mean()
        df[f'Volume_Spike_{WINDOW}'] = df["Volume"] / df[f'Rolling_Mean_Volume_{WINDOW}']
        df[f'Volume_Z_{WINDOW}'] = ((df['Volume'] - df[f'Rolling_Mean_Volume_{WINDOW}']) /df['Volume'].rolling(WINDOW).std()).clip(-5, 5)
        
        df[f'Bull_Pressure_{WINDOW}'] = ((df['Close'] > df['Open']).rolling(WINDOW).mean())
        df[f'Bear_Pressure_{WINDOW}'] = ((df['Close'] < df['Open']).rolling(WINDOW).mean())
  
        df[f'Price_Change_{WINDOW}'] = df['Close'].diff()
        df[f'Divergence_{WINDOW}'] = np.where((df[f'RSI_{WINDOW}'].diff() > 0) & (df[f'Price_Change_{WINDOW}'] < 0), 1, 0)
        df[f'Overbought_{WINDOW}'] = np.where(df[f'RSI_{WINDOW}'] > 70, 1, 0)
        df[f'Oversold_{WINDOW}'] = np.where(df[f'RSI_{WINDOW}'] < 30, 1, 0)

        df[f'ATR_percentile_{WINDOW}'] = (df['ATR'].rolling(WINDOW).rank(pct=True))
        df[f'High_Volatility_{WINDOW}'] = (df[f'ATR_percentile_{WINDOW}'] > 0.7).astype(int)

        bb_mean = df[f'bollinger_width_{WINDOW}'].rolling(WINDOW).mean()
        bb_std = df[f'bollinger_width_{WINDOW}'].rolling(WINDOW).std()
        df[f'Compression_State_{WINDOW}'] = (df[f'bollinger_width_{WINDOW}'] < (bb_mean - 0.5 * bb_std)).astype(int)

        df[f'Expansion_State_{WINDOW}'] = (
            (df[f'bollinger_width_{WINDOW}'] > bb_mean + 0.5 * bb_std) &(df[f'ATR_{WINDOW}'] > df[f'ATR_{WINDOW}'].rolling(WINDOW).mean())).astype(int)


    df["ATR_ratio_8_14"] = df["ATR"] / df["ATR_14"]
    df["ATR_ratio_14_49"] = df["ATR_14"] / df["ATR_50"]
    df["close_position"] = (df["Close"] - df["Low"]) / (df["High"] - df["Low"] + 1e-6)
    df["VWAP"] = ta.volume.volume_weighted_average_price(df["High"], df["Low"], df["Close"], df["Volume"])
    df['TREND'] = np.where(df['EMA_50'] > df['EMA_200'], 1, -1)
    df['trend_strength'] = (df['EMA_50'] - df['EMA_200']) / df['Close']
    df["MACD"] = ta.trend.macd(df["Close"])
    df["MACD_signal"] = ta.trend.macd_signal(df["Close"])
    df["MACD_diff"] = ta.trend.macd_diff(df["Close"])

    df["+DI"] = ta.trend.adx_pos(df["High"], df["Low"], df["Close"])
    df["-DI"] = ta.trend.adx_neg(df["High"], df["Low"], df["Close"])
    df["Ichimoku_A"] = ta.trend.ichimoku_a(df["High"], df["Low"])
    df["Ichimoku_B"] = ta.trend.ichimoku_b(df["High"], df["Low"])
    df["TRIX"] = ta.trend.trix(df["Close"])
    df["KST"] = ta.trend.kst(df["Close"])
    df["Stoch_RSI"] = ta.momentum.stochrsi(df["Close"])
    df["ROC"] = ta.momentum.roc(df["Close"])
    df["AO"] = ta.momentum.awesome_oscillator(df["High"], df["Low"])
    df["Donchian_high"] = ta.volatility.donchian_channel_hband(df["High"], df["Low"], df["Close"])
    df["Donchian_low"] = ta.volatility.donchian_channel_lband(df["High"], df["Low"], df["Close"])
    df["Keltner_high"] = ta.volatility.keltner_channel_hband(df["High"], df["Low"], df["Close"])
    df["Keltner_low"] = ta.volatility.keltner_channel_lband(df["High"], df["Low"], df["Close"])
    df["OBV"] = ta.volume.on_balance_volume(df["Close"], df["Volume"])
    df["MFI"] = ta.volume.money_flow_index(df["High"], df["Low"], df["Close"], df["Volume"])
    df["AD"] = ta.volume.acc_dist_index(df["High"], df["Low"], df["Close"], df["Volume"])

    df["HA_Close"] = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4
    df['Typical_Price'] = (df['High'] + df['Low'] + df['Close']) / 3
    df['pivot_high'] = ((df['High'] > df['High'].shift(1)) &(df['High'] > df['High'].shift(2))).shift(2).fillna(0).astype(int)
    df['pivot_low'] = (((df['Low'] < df['Low'].shift(1)) &df['Low'] < df['Low'].shift(2))).shift(2).fillna(0).astype(int)
    df['slope_ema10'] = (df['EMA_10'] - df['EMA_10'].shift(1)) / df['Close']
    df['ema10_20_state'] = (df['EMA_10'] > df['EMA_20']).astype(int)
    df['ma_alignment'] = ((df['EMA_10'] > df['EMA_20']) &(df['EMA_20'] > df['EMA_50'])).astype(int)
    df['price_diff'] = (df['Close'] - df['Close'].shift(1)) / df['Close']
    df['rsi_diff'] = df['RSI_20'] - df['RSI_50'].shift(1)
    df['Dist_from_EMA200'] = (df['Close'] - df['EMA_200']) / df['ATR']
    df['divergence_flag'] = (
        (df['price_diff'].rolling(3).mean() > 0) &
        (df['rsi_diff'].rolling(3).mean() < 0)) | ((df['price_diff'].rolling(3).mean() < 0) &(df['rsi_diff'].rolling(3).mean() > 0))
    df['divergence_flag'] = df['divergence_flag'].astype(int)
    df['candle_body'] = abs(df['Close'] - df['Open']) / df['Close']

    df['Body_to_Range'] = (abs(df['Close'] - df['Open']) /((df['High'] - df['Low']) + 1e-6))
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['Rolling_Mean_Return'] = df['Log_Return'].rolling(5).mean()
    df['Rolling_Std_Return'] = df['Log_Return'].rolling(5).std()
    df['EMA_20_50_dist'] = (df['EMA_20'] - df['EMA_50']) / df['ATR']
    df['Dist_from_EMA5'] = (df['Close'] - df['EMA_10']) / df['ATR']
    df['Trend_Strength'] = abs(df['Close'] - df['EMA_10']) / df['ATR']
    df["Vol_Range"] = df["Volume"] * (df["High"] - df["Low"])

    # ==========================================================
    # SUPPORT & RESISTANCE LEVELS
    # ==========================================================

    for period in [20, 50, 100, 200]:

        # Support & Resistance
        df[f"support_{period}"] = df["Low"].rolling(period).min()
        df[f"resistance_{period}"] = df["High"].rolling(period).max()

        # ======================================================
        # ATR-NORMALIZED DISTANCES
        # ======================================================

        df[f"dist_support_{period}"] = ((df["Close"] - df[f"support_{period}"])/ df["ATR"])
        df[f"dist_resistance_{period}"] = ((df[f"resistance_{period}"] - df["Close"])/ df["ATR"])

        # ======================================================
        # BREAKOUT FLAGS
        # ======================================================

        df[f"breakout_up_{period}"] = (df["Close"] > df[f"resistance_{period}"]).astype(int)

        df[f"breakout_down_{period}"] = (df["Close"] < df[f"support_{period}"]).astype(int)

        # ======================================================
        # ATR-NORMALIZED BREAKOUT STRENGTH
        # ======================================================

        df[f"breakout_strength_up_{period}"] = ((df["Close"] - df[f"resistance_{period}"])/ df["ATR"])
        df[f"breakout_strength_down_{period}"] = ((df[f"support_{period}"] - df["Close"])/ df["ATR"])


    # ==========================================================
    # MARKET STRUCTURE WINDOWS
    # ==========================================================

    for WINDOW in [20, 50, 100]:

        # ======================================================
        # SUPPORT / RESISTANCE
        # ======================================================

        df[f'rolling_high_{WINDOW}'] = (df['High'].rolling(WINDOW).max().shift(1))

        df[f'rolling_low_{WINDOW}'] = (df['Low'].rolling(WINDOW).min().shift(1))
        df[f'dist_to_resistance_{WINDOW}'] = ((df[f'rolling_high_{WINDOW}'] - df['Close'])/ df['ATR'])

        df[f'dist_to_support_{WINDOW}'] = ((df['Close'] - df[f'rolling_low_{WINDOW}'])/ df['ATR'])
        df[f'near_resistance_{WINDOW}'] = (df[f'dist_to_resistance_{WINDOW}'] < 0.5).astype(int)

        df[f'near_support_{WINDOW}'] = (df[f'dist_to_support_{WINDOW}'] < 0.5).astype(int)

        # ======================================================
        # TURTLE SOUP
        # ======================================================

        df[f'prev_high_{WINDOW}'] = (df['High'].shift(1).rolling(WINDOW).max())

        df[f'prev_low_{WINDOW}'] = (df['Low'].shift(1).rolling(WINDOW).min())

        df[f'broke_prev_high_{WINDOW}'] = (df['High'] > df[f'prev_high_{WINDOW}']).astype(int)

        df[f'broke_prev_low_{WINDOW}'] = (df['Low'] < df[f'prev_low_{WINDOW}']).astype(int)

        df[f'turtle_soup_sell_{WINDOW}'] = ((df['High'] > df[f'prev_high_{WINDOW}']) &(df['Close'] < df[f'prev_high_{WINDOW}'])).astype(int)

        df[f'turtle_soup_buy_{WINDOW}'] = ((df['Low'] < df[f'prev_low_{WINDOW}']) &(df['Close'] > df[f'prev_low_{WINDOW}'])).astype(int)

        # ======================================================
        # BREAK OF STRUCTURE (BOS)
        # ======================================================

        df[f'structure_high_{WINDOW}'] = (df['High'].rolling(WINDOW).max().shift(1))
        df[f'structure_low_{WINDOW}'] = (df['Low'].rolling(WINDOW).min().shift(1))

        df[f'bos_up_{WINDOW}'] = (df['Close'] > df[f'structure_high_{WINDOW}']).astype(int)

        df[f'bos_down_{WINDOW}'] = (df['Close'] < df[f'structure_low_{WINDOW}']).astype(int)

        df[f'structure_direction_{WINDOW}'] = np.where(df[f'bos_up_{WINDOW}'] == 1,1,np.where(df[f'bos_down_{WINDOW}'] == 1,-1,0))

        # ======================================================
        # FIBONACCI
        # ======================================================

        df[f'swing_high_{WINDOW}'] = (df['High'].rolling(WINDOW).max().shift(1))
        df[f'swing_low_{WINDOW}'] = (df['Low'].rolling(WINDOW).min().shift(1))

        fib_range = (df[f'swing_high_{WINDOW}']-df[f'swing_low_{WINDOW}'])
        df[f'fib_38_{WINDOW}'] = (df[f'swing_high_{WINDOW}']-(0.382 * fib_range))

        df[f'fib_50_{WINDOW}'] = (df[f'swing_high_{WINDOW}']-(0.500 * fib_range))
        df[f'fib_618_{WINDOW}'] = (df[f'swing_high_{WINDOW}']-(0.618 * fib_range))

        df[f'dist_fib_618_{WINDOW}'] = (np.abs( df['Close']-df[f'fib_618_{WINDOW}'])/df['ATR'])
        df[f'fib_618_zone_{WINDOW}'] = (df[f'dist_fib_618_{WINDOW}'] < 0.5).astype(int)
        df[f'vol_of_vol_{WINDOW}'] = df['ATR'].rolling(WINDOW).std()

    df['Range'] = df['High'] - df['Low'] + 1e-6
    df['Body'] = abs(df['Close'] - df['Open'])
    df['Candle_Strength'] = (df['Close'] - df['Open']) / df['Range']
    df['Close_Position'] = (df['Close'] - df['Low']) / df['Range']
    df['Upper_Wick'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / df['Range']
    df['Lower_Wick'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / df['Range']
    df['wick_ratio'] = df['Range'] / (df['Body'] + 1e-6)
    df['PinBar_Bull'] = ((df['Lower_Wick'] > 0.6) &(df['Upper_Wick'] < 0.2)).astype(int)
    df['PinBar_Bear'] = ((df['Upper_Wick'] > 0.6) &(df['Lower_Wick'] < 0.2)).astype(int)
    df['Impulse_Bull'] = ((df['Body'] / df['Range'] > 0.6) &(df['Close'] > df['Open'])).astype(int)
    df['Impulse_Bear'] = ((df['Body'] / df['Range'] > 0.6) &(df['Close'] < df['Open'])).astype(int)
    df['Inside_Bar'] = ((df['High'] < df['High'].shift(1)) &(df['Low'] > df['Low'].shift(1))).astype(int)
    df['Bull_Engulf'] = ((df['Close'] > df['Open']) &(df['Open'] < df['Close'].shift(1)) &(df['Close'] > df['Open'].shift(1))).astype(int)
    df['Bear_Engulf'] = ((df['Close'] < df['Open']) &(df['Open'] > df['Close'].shift(1)) &(df['Close'] < df['Open'].shift(1))).astype(int)
    df['Doji'] = (df['Body'] / df['Range'] < 0.1).astype(int)

    PRICE_BUCKETS = 50
    range_width = df['ATR_14'] * 3
    price_min = df['Close'] - range_width
    price_max = df['Close'] + range_width
    vol_bucket = ((df['Close'] - price_min) / (price_max - price_min + 1e-6)) * (PRICE_BUCKETS - 1)
    vol_bucket = vol_bucket.replace([np.inf, -np.inf], np.nan)
    vol_bucket = vol_bucket.fillna(0)
    vol_bucket = vol_bucket.clip(0, PRICE_BUCKETS - 1)
    df['vol_bucket'] = vol_bucket.astype(int)

    df['dist_to_high_vol_node'] = df['High'].rolling(40).max() - df['Close']
    df['tick_imbalance'] = (df['Close'] - df['Open']) * df['Volume']
    df['rolling_buy_pressure'] = df['tick_imbalance'].clip(lower=0).rolling(10).sum()
    df['rolling_sell_pressure'] = -df['tick_imbalance'].clip(upper=0).rolling(10).sum()
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['rolling_vol'] = df['log_return'].rolling(10).std()
    long_term_vol = df['log_return'].rolling(50).std()
    df['volatility_state'] = (df['rolling_vol'] > long_term_vol).astype(int)
    df['volatility_ratio'] = df['rolling_vol'] / (long_term_vol + 1e-6)
    df['trend'] = (df['EMA_50'] > df['EMA_200']).astype(int)
    df['EMA_200_8_ROLL'] = df['EMA_200'].rolling(8).mean()

    df['candle_range'] = df['High'] - df['Low'] + 1e-6
    df['wick_to_body_ratio'] = ((df['High'] - df[['Open','Close']].max(axis=1)) + 
                                (df[['Open','Close']].min(axis=1) - df['Low'])) / (abs(df['Close'] - df['Open']) + 1e-6)
    df['candle_range_ratio'] = df['candle_range'] / (df['ATR'] + 1e-6)
    df['open_close_ratio'] = abs(df['Open'] - df['Close']) / (df['candle_range'] + 1e-6)
    df['gap_from_prev_close'] = (df['Open'] - df['Close'].shift(1)) / (df['ATR'].shift(1) + 1e-6)

    lookback = 14
    df['fractal_bull'] = ((df['High'] > df['High'].shift(1)) & (df['High'] > df['High'].shift(2))).astype(int)
    df['fractal_bear'] = ((df['Low'] < df['Low'].shift(1)) & (df['Low'] < df['Low'].shift(2))).astype(int)
    df['fractal_score'] = df['fractal_bull'] - df['fractal_bear']
    df['fractal_score_smooth'] = df['fractal_score'].rolling(lookback).mean().fillna(0)
    df['trend_slope'] = (df['Close'] - df['Close'].shift(lookback)) / lookback
    df['vol_adj_trend'] = df['trend_slope'] / (df['ATR'] + 1e-6)  # normalized by ATR
    
    window_entropy = 20
    log_ret = np.log(df['Close'] / df['Close'].shift(1)).fillna(0)
    def rolling_entropy(x):
        hist, _ = np.histogram(x, bins=10, density=True)
        return entropy(hist + 1e-8)  # small value to avoid log(0)
    df['entropy'] = log_ret.rolling(window_entropy).apply(rolling_entropy, raw=True).fillna(0)
    df['vol_regime'] = (df['ATR'] > df['ATR'].rolling(50).mean()).astype(int)
    
    ema_period = 50
    slope_period = 5
    df['EMA_50_SLOPE_ATR'] = (df['Close'].ewm(span=ema_period, adjust=False).mean())
    df['EMA_SLOPE_ATR'] = ((df['EMA_50_SLOPE_ATR'] - df['EMA_50'].shift(slope_period))/(df['ATR'] + 1e-9))
    
    df['BODY_RATIO'] = (abs(df['Close'] - df['Open'])/((df['High'] - df['Low']) + 1e-9))
    df['UPPER_WICK_RATIO'] = ((df['High'] - np.maximum(df['Open'], df['Close']))/((df['High'] - df['Low']) + 1e-9))
    df['LOWER_WICK_RATIO'] = ((np.minimum(df['Open'], df['Close']) - df['Low'])/((df['High'] - df['Low']) + 1e-9))

    df['ATR_EXPANSION'] = (df['ATR']/(df['ATR'].rolling(50).mean() + 1e-9))
    df['ATR_ACCELERATION'] = (df['ATR']/(df['ATR'].shift(5) + 1e-9))
    df['CLOSE_LOCATION'] = ((df['Close'] - df['Low'])/((df['High'] - df['Low']) + 1e-9))
    df['RANGE_EXPANSION'] = ((df['High'] - df['Low'])/((df['High'] - df['Low']).rolling(20).mean() + 1e-9))
    df['DIST_EMA50_ATR'] = ((df['Close'] - df['EMA_50'])/(df['ATR'] + 1e-9))
    df['EMA_200_ATR'] = (df['Close'].ewm(span=200, adjust=False).mean())
    df['DIST_EMA200_ATR'] = ((df['Close'] - df['EMA_200_ATR'])/(df['ATR'] + 1e-9))
    df['TREND_STRENGTH'] = ((df['EMA_50'] - df['EMA_200'])/(df['ATR'] + 1e-9))
    df['BREAKOUT_HIGH_20'] = ((df['Close'] - df['High'].rolling(20).max())/(df['ATR'] + 1e-9))
    df['BREAKOUT_LOW_20'] = ((df['Close'] - df['Low'].rolling(20).min())/(df['ATR'] + 1e-9))
    volume_window = 20
    volume_mean = df['Volume'].rolling(volume_window).mean()
    volume_std = df['Volume'].rolling(volume_window).std()

    df['volume_zscore'] = ((df['Volume'] - volume_mean) / (volume_std + 1e-9))
    short_window = 10
    long_window = 50
    short_range = (df['High'].rolling(short_window).max() -df['Low'].rolling(short_window).min())
    long_range = (df['High'].rolling(long_window).max() -df['Low'].rolling(long_window).min())
    df['rolling_range_ratio'] = short_range / (long_range + 1e-9)
    df['trend_regime'] = ((df['EMA_50'] > df['EMA_200']).astype(int) - (df['EMA_50'] < df['EMA_200']).astype(int))
    df['dist_from_vwap'] = (df['Close'] - df['VWAP']) / df['ATR']
    df['range_expansion'] = df['Range'] / df['Range'].rolling(20).mean()

    def hurst(ts):
        lags = range(2, 20)
        tau = [np.sqrt(np.std(np.subtract(ts[lag:], ts[:-lag]))) for lag in lags]
        poly = np.polyfit(np.log(lags), np.log(tau), 1)
        return poly[0] * 2.0
    df['hurst100'] = df['Close'].rolling(100).apply(hurst, raw=True)

    df['autocorr_20'] = (df['Close'].rolling(20).corr(df['Close'].shift(1)))
    df['order_flow_imbalance'] = (df['Close'] - df['Open']) / (df['High'] - df['Low'] + 1e-9)
    df['return_1'] = df['Close'].pct_change()
    df['volume_weighted_momentum'] = df['return_1'] * df['Volume']
    df['momentum'] = df['Close'].pct_change(5)
    df['price_acceleration'] = df['momentum'] - df['momentum'].shift(1)
    mid_price = (df['High'].rolling(20).max() + df['Low'].rolling(20).min()) / 2
    df['liquidity_vacuum'] = (df['Close'] - mid_price) / (df['ATR'] + 1e-9)

    dir_window = 20
    direction = abs(df['Close'] - df['Close'].shift(dir_window))
    volatility = df['Close'].diff().abs().rolling(dir_window).sum()
    df['trend_efficiency'] = direction / volatility

    df[f'rolling_high'] = (df['High'].rolling(25).max().shift(1))
    df[f'rolling_low'] = (df['Low'].rolling(25).min().shift(1))

    df['liquidity_sweep_high'] = ((df['High'] > df['rolling_high']) &
        (df['Close'] < df['rolling_high'])).astype(int)
    
    df['micro_pressure'] = ((df['Close'] - df['Low']) -(df['High'] - df['Close']))
    df['micro_pressure_norm'] = df['micro_pressure'] / df['Range']
    df['volatility_compression'] = df['ATR_14'] / df['ATR_50']

    df['liquidity_sweep_low'] = (
        (df['Low'] < df['rolling_low']) &
        (df['Close'] > df['rolling_low'])).astype(int)
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['realized_vol_20'] = (df['log_return'].rolling(20).apply(lambda x: np.sqrt(np.sum(x**2))))

    window = 14
    df['SMA'] = df['Close'].rolling(window).mean()
    df['SMA_slope'] = df['SMA'].diff()
    df['Trend_vs_Range'] = np.where(abs(df['SMA_slope']) > df['Close'].pct_change().rolling(window).std(), 1, 0)
    # 1 = trend, 0 = range

    df['Returns'] = df['Close'].pct_change()
    df['Volatility'] = df['Returns'].rolling(window).std()

    df['Hammer'] = np.where(
        (df['High'] - df['Low'] > 3*(df['Open'] - df['Close'])) &
        ((df['Close'] - df['Low']) / (0.001 + df['High'] - df['Low']) > 0.6), 1, 0)

    df['Shooting_Star'] = np.where(
        (df['High'] - df['Low'] > 3*(df['Open'] - df['Close'])) &
        ((df['High'] - df['Close']) / (0.001 + df['High'] - df['Low']) > 0.6), 1, 0)
    
    df['Doji'] = np.where(
        (abs(df['Close'] - df['Open']) / (0.001 + df['High'] - df['Low']) < 0.1), 1, 0)

    df['Engulfing_Bullish'] = np.where(
        (df['Close'] > df['Open']) & (df['Open'].shift(1) > df['Close'].shift(1)) &
        (df['Close'] > df['Close'].shift(1)) & (df['Open'] < df['Open'].shift(1)), 1, 0)
    df['Engulfing_Bearish'] = np.where(
        (df['Close'] < df['Open']) & (df['Open'].shift(1) < df['Close'].shift(1)) &
        (df['Close'] < df['Close'].shift(1)) & (df['Open'] > df['Open'].shift(1)), 1, 0)
    df['Morning_Star'] = np.where(
        (df['Close'].shift(2) < df['Open'].shift(2)) & (df['Close'].shift(1) < df['Open'].shift(1)) &
        (df['Close'] > df['Open']) & (df['Open'] > df['Close'].shift(1)) & (df['Open'].shift(1) > df['Close'].shift(2)), 1, 0)
    df['Evening_Star'] = np.where(
        (df['Close'].shift(2) > df['Open'].shift(2)) & (df['Close'].shift(1) > df['Open'].shift(1)) &
        (df['Close'] < df['Open']) & (df['Open'] < df['Close'].shift(1)) & (df['Open'].shift(1) < df['Close'].shift(2)), 1, 0)
    df['Three_White_Soldiers'] = np.where(
        (df['Close'] > df['Open']) & (df['Close'].shift(1) > df['Open'].shift(1)) & (df['Close'].shift(2) > df['Open'].shift(2)) &
        (df['Close'] > df['Close'].shift(1)) & (df['Close'].shift(1) > df['Close'].shift(2)), 1, 0)
    df['Three_Black_Crows'] = np.where(
        (df['Close'] < df['Open']) & (df['Close'].shift(1) < df['Open'].shift(1)) & (df['Close'].shift(2) < df['Open'].shift(2)) &
        (df['Close'] < df['Close'].shift(1)) & (df['Close'].shift(1) < df['Close'].shift(2)), 1, 0)
    df['Bullish_Three_Methods'] = np.where(
        (df['Close'] > df['Open']) & (df['Close'].shift(1) < df['Open'].shift(1)) & (df['Close'].shift(2) < df['Open'].shift(2)) &
        (df['Close'] > df['Open'].shift(1)) & (df['Open'].shift(1) > df['Close'].shift(2)), 1, 0)
    df['Bearish_Three_Methods'] = np.where(
        (df['Close'] < df['Open']) & (df['Close'].shift(1) > df['Open'].shift(1)) & (df['Close'].shift(2) > df['Open'].shift(2)) &
        (df['Close'] < df['Open'].shift(1)) & (df['Open'].shift(1) < df['Close'].shift(2)), 1, 0)
    df['Bearish_Evening_Star'] = np.where(
        (df['Close'].shift(2) > df['Open'].shift(2)) & (df['Close'].shift(1) > df['Open'].shift(1)) &
        (df['Close'] < df['Open']) & (df['Open'] < df['Close'].shift(1)) & (df['Open'].shift(1) < df['Close'].shift(2)), 1, 0)
    df['Bullish_Three_White_Soldiers'] = np.where(
        (df['Close'] > df['Open']) & (df['Close'].shift(1) > df['Open'].shift(1)) & (df['Close'].shift(2) > df['Open'].shift(2)) &
        (df['Close'] > df['Close'].shift(1)) & (df['Close'].shift(1) > df['Close'].shift(2)), 1, 0)
    df['Bearish_Three_Black_Crows'] = np.where(
        (df['Close'] < df['Open']) & (df['Close'].shift(1) < df['Open'].shift(1)) & (df['Close'].shift(2) < df['Open'].shift(2)) &
        (df['Close'] < df['Close'].shift(1)) & (df['Close'].shift(1) < df['Close'].shift(2)), 1, 0)

    df['AUD_EMA200_DIST'] = ((df['Close'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['AUD_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['AUD_EMA50_SLOPE'] = (df['EMA_50'] - df['EMA_50'].shift(5))
    df['AUD_EMA200_SLOPE'] = (df['EMA_200'] - df['EMA_200'].shift(5))
    df['AUD_TREND_ALIGNMENT'] = (
        (df['EMA_20'] > df['EMA_50']) &(df['EMA_50'] > df['EMA_100']) &
        (df['EMA_100'] > df['EMA_200'])).astype(int)

    df['AUD_ATR_EXPANSION_RATIO'] = (df['ATR_14'] /(df['ATR_50'] + 1e-9))
    df['AUD_ATR_ACCELERATION'] = (df['ATR_14'] -df['ATR_14'].shift(5))
    df['AUD_BB_COMPRESSION_RATIO'] = (df['bollinger_width_20'] /(df['ATR'] + 1e-9))
    df['AUD_BB_EXPANSION_SPEED'] = (df['bollinger_width_20'].diff())
    df['AUD_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /(df['ATR'] + 1e-9))
    df['AUD_VOLATILITY_REGIME'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['AUD_CLOSE_LOCATION'] = ((df['Close'] - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['AUD_BODY_RATIO'] = (abs(df['Close'] - df['Open']) /((df['High'] - df['Low']) + 1e-9))
    df['AUD_UPPER_WICK_RATIO'] = ((df['High'] - np.maximum(df['Open'], df['Close'])) /((df['High'] - df['Low']) + 1e-9))
    df['AUD_LOWER_WICK_RATIO'] = ((np.minimum(df['Open'], df['Close']) - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['AUD_RSI_VELOCITY'] = (df['RSI_14'] -df['RSI_14'].shift(3))
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_SIGNAL'] = (df['MACD'].ewm(span=9, adjust=False).mean())
    df['MACD_HIST'] = (df['MACD']- df['MACD_SIGNAL'])
    df['MACD_HIST_SLOPE'] = ((df['MACD_HIST'] - df['MACD_HIST'].shift(3))/ (df['ATR'] + 1e-9))
    df['AUD_MACD_HIST_SLOPE'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(3))
    df['AUD_MOMENTUM_PERSISTENCE'] = (
        (df['Close'] > df['Close'].shift(1)) &(df['Close'].shift(1) > df['Close'].shift(2)) &
        (df['Close'].shift(2) > df['Close'].shift(3))).astype(int)

    highest_20 = df['High'].rolling(20).max()
    lowest_20 = df['Low'].rolling(20).min()
    df['AUD_BREAKOUT_STRENGTH'] = ((df['Close'] - highest_20.shift(1)) /(df['ATR'] + 1e-9))
    df['AUD_BREAKDOWN_STRENGTH'] = ((lowest_20.shift(1) - df['Close']) /(df['ATR'] + 1e-9))
    df['AUD_SESSION_RANGE_RATIO'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))

    df['EMA50_SLOPE'] = (df['EMA_50'] - df['EMA_50'].shift(5))
    df['EMA200_SLOPE'] = (df['EMA_200'] - df['EMA_200'].shift(5))
    df['EMA_ALIGNMENT'] = ((df['EMA_20'] > df['EMA_50']) &(df['EMA_50'] > df['EMA_100']) &(df['EMA_100'] > df['EMA_200'])).astype(int)
    df['EMA200_DISTANCE'] = ((df['Close'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['VOLATILITY_REGIME'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['RANGE_EXPANSION'] = ((df['High'] - df['Low']) /(df['ATR'] + 1e-9))
    df['BB_COMPRESSION'] = (df['bollinger_width_20'] /(df['bollinger_width_20'].rolling(20).mean() + 1e-9))
    df['BB_EXPANSION'] = (df['bollinger_width_20'].diff())
    df['RSI_VELOCITY'] = (df['RSI_14'] -df['RSI_14'].shift(3))
    df['RSI_ACCELERATION'] = (df['RSI_VELOCITY'] -df['RSI_VELOCITY'].shift(3))
    df['MACD_SLOPE'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(3))
    df['MOMENTUM_PERSISTENCE'] = ((df['Close'] > df['Close'].shift(1)) &(df['Close'].shift(1) > df['Close'].shift(2)) &(df['Close'].shift(2) > df['Close'].shift(3))).astype(int)

    high20 = df['High'].rolling(20).max()
    low20 = df['Low'].rolling(20).min()
    df['BREAKOUT_STRENGTH'] = ((df['Close'] - high20.shift(1)) /(df['ATR'] + 1e-9))
    df['BREAKDOWN_STRENGTH'] = ((low20.shift(1) - df['Close']) /(df['ATR'] + 1e-9))
    df['HIGH20_DISTANCE'] = ((high20 - df['Close']) /(df['ATR'] + 1e-9))
    df['LOW20_DISTANCE'] = ((df['Close'] - low20) /(df['ATR'] + 1e-9))

    df['AUDJPY_TREND_PERSISTENCE'] = (df['Close'].rolling(10).apply(lambda x: np.sum(np.diff(x) > 0)))
    df['AUDJPY_ATR_BREAKOUT'] = (df['BREAKOUT_STRENGTH'] *df['ATR_EXPANSION'])
    df['AUDJPY_VOLATILITY_SHIFT'] = (df['ATR_14'] /(df['ATR_14'].shift(20) + 1e-9))
    df['AUDJPY_IMPULSE_RATIO'] = (abs(df['Close'] - df['Open']) /((df['High'] - df['Low']) + 1e-9))
    df['AUDJPY_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))

    df['AUDUSD_TREND_STRENGTH'] = df['TREND_STRENGTH']
    df['AUDUSD_ATR_EXPANSION'] = df['ATR_EXPANSION']
    df['AUDUSD_COMPRESSION_RATIO'] = (df['bollinger_width_20'] /(df['ATR'] + 1e-9))
    df['AUDUSD_BREAKOUT_POWER'] = (df['BREAKOUT_STRENGTH'] *df['TREND_STRENGTH'])
    df['AUDUSD_SESSION_RANGE'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(10).mean() + 1e-9))

    df['CADJPY_TREND_PERSISTENCE'] = (df['Close'].rolling(10).apply(lambda x: np.sum(np.diff(x) > 0)))
    df['CADJPY_RANGE_BREAKOUT'] = (df['BREAKOUT_STRENGTH'] *df['RANGE_EXPANSION'])
    df['CADJPY_MOMENTUM_STRENGTH'] = (abs(df['RSI_VELOCITY']) *df['TREND_STRENGTH'])
    df['CADJPY_ATR_ACCELERATION'] = df['ATR_ACCELERATION']
    df['CADJPY_IMPULSE_RATIO'] = (abs(df['Close'] - df['Open']) /((df['High'] - df['Low']) + 1e-9))

    df['EURUSD_MEAN_REVERSION'] = ((df['Close'] - df['EMA_50']) /(df['ATR'] + 1e-9))
    df['EURUSD_VWAP_DISTANCE'] = ((df['Close'] - df['VWAP']) /(df['ATR'] + 1e-9))
    df['EURUSD_RSI_REVERSAL'] = (50 - df['RSI_14'])
    df['EURUSD_RANGE_COMPRESSION'] = ((df['High'] - df['Low']).rolling(10).mean() /((df['High'] - df['Low']).rolling(50).mean() + 1e-9))
    df['EURUSD_LONDON_EXPANSION'] = (df['ATR_14'] /(df['ATR_50'] + 1e-9))

    df['GBPJPY_VOLATILITY_EXPLOSION'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['GBPJPY_BREAKOUT_POWER'] = (df['BREAKOUT_STRENGTH'] *df['VOLATILITY_REGIME'])
    df['GBPJPY_IMPULSE_STRENGTH'] = (abs(df['Close'] - df['Open']) /(df['ATR'] + 1e-9))
    df['GBPJPY_MOMENTUM_ACCELERATION'] = (df['RSI_ACCELERATION'] *df['TREND_STRENGTH'])
    df['GBPJPY_ATR_SURGE'] = (df['ATR_14'] /(df['ATR_14'].shift(10) + 1e-9))

    df['BTC_VOLATILITY_REGIME'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['BTC_ATR_EXPLOSION'] = (df['ATR_14'] /(df['ATR_14'].rolling(20).mean() + 1e-9))
    df['BTC_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['BTC_TREND_ACCELERATION'] = (df['EMA_50'].diff(5))
    df['BTC_EMA_DISTANCE'] = ((df['Close'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    high20 = df['High'].rolling(20).max()
    df['BTC_BREAKOUT_PRESSURE'] = ((df['Close'] - high20.shift(1)) /(df['ATR'] + 1e-9))
    df['BTC_COMPRESSION_EXPANSION'] = (df['bollinger_width_20'] /(df['ATR'] + 1e-9))
    df['BTC_BB_EXPANSION_SPEED'] = (df['bollinger_width_20'].diff())
    df['BTC_MOMENTUM_PERSISTENCE'] = ((df['Close'] > df['Close'].shift(1)) &(df['Close'].shift(1) > df['Close'].shift(2)) &(df['Close'].shift(2) > df['Close'].shift(3))).astype(int)
    df['BTC_RSI_VELOCITY'] = (df['RSI_14'] -df['RSI_14'].shift(3))
    df['BTC_RSI_ACCELERATION'] = (df['BTC_RSI_VELOCITY'] -df['BTC_RSI_VELOCITY'].shift(3))
    df['BTC_MACD_ACCELERATION'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(3))
    df['BTC_IMPULSE_STRENGTH'] = (abs(df['Close'] - df['Open']) /(df['ATR'] + 1e-9))
    df['BTC_CLOSE_LOCATION'] = ((df['Close'] - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['BTC_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))
    df['BTC_VOL_SHIFT'] = (df['ATR_14'] /(df['ATR_14'].shift(20) + 1e-9))
    df['BTC_TREND_PERSISTENCE'] = (df['Close'].rolling(10).apply(lambda x: np.sum(np.diff(x) > 0)))
    df['BTC_DISTANCE_HIGH20'] = ((high20 - df['Close']) /(df['ATR'] + 1e-9))
    df['BTC_DISTANCE_LOW20'] = ((df['Close'] - low20) /(df['ATR'] + 1e-9))
    df['BTC_BODY_RATIO'] = (abs(df['Close'] - df['Open']) /((df['High'] - df['Low']) + 1e-9))
    df['BTC_UPPER_WICK'] = ((df['High'] - np.maximum(df['Open'], df['Close'])) /((df['High'] - df['Low']) + 1e-9))
    df['BTC_LOWER_WICK'] = ((np.minimum(df['Open'], df['Close']) - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['BTC_TREND_ALIGNMENT'] = ((df['EMA_20'] > df['EMA_50']) &
        (df['EMA_50'] > df['EMA_100']) &(df['EMA_100'] > df['EMA_200'])).astype(int)
    df['BTC_BREAKOUT_VOLATILITY'] = (df['BTC_BREAKOUT_PRESSURE'] *df['BTC_VOLATILITY_REGIME'])

    df['GBPUSD_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['GBPUSD_TREND_ACCELERATION'] = (df['EMA_50'] - df['EMA_50'].shift(5))
    df['GBPUSD_ATR_EXPLOSION'] = (df['ATR_14'] /(df['ATR_14'].rolling(20).mean() + 1e-9))
    high20 = df['High'].rolling(20).max()
    df['GBPUSD_BREAKOUT_POWER'] = ((df['Close'] - high20.shift(1)) /(df['ATR'] + 1e-9))
    df['GBPUSD_MOMENTUM_PERSISTENCE'] = ((df['Close'] > df['Close'].shift(1)) &
    (df['Close'].shift(1) > df['Close'].shift(2)) &(df['Close'].shift(2) > df['Close'].shift(3))).astype(int)
    df['GBPUSD_RSI_VELOCITY'] = (df['RSI_14'] - df['RSI_14'].shift(3))
    df['GBPUSD_RSI_ACCELERATION'] = (df['GBPUSD_RSI_VELOCITY'] -df['GBPUSD_RSI_VELOCITY'].shift(3))
    df['GBPUSD_MACD_ACCELERATION'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(3))
    df['GBPUSD_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))
    df['GBPUSD_BREAKOUT_VOLATILITY'] = (df['GBPUSD_BREAKOUT_POWER'] *(df['ATR_14']/(df['ATR_100']+1e-9)))
    df['NZDCAD_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['NZDCAD_ATR_EXPANSION'] = (df['ATR_14'] /(df['ATR_50'] + 1e-9))
    df['NZDCAD_VOLATILITY_REGIME'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['NZDCAD_BREAKOUT_STRENGTH'] = ((df['Close'] - df['High'].rolling(20).max().shift(1)) /(df['ATR'] + 1e-9))
    df['NZDCAD_BREAKDOWN_STRENGTH'] = ((df['Low'].rolling(20).min().shift(1) - df['Close']) /(df['ATR'] + 1e-9))
    df['NZDCAD_COMPRESSION_RATIO'] = (df['bollinger_width_20'] /(df['ATR'] + 1e-9))
    df['NZDCAD_RSI_VELOCITY'] = (df['RSI_14'] - df['RSI_14'].shift(3))
    df['NZDCAD_MACD_SLOPE'] = (df['MACD_HIST'] - df['MACD_HIST'].shift(3))
    df['NZDCAD_IMPULSE_RATIO'] = (abs(df['Close'] - df['Open']) /((df['High'] - df['Low']) + 1e-9))
    df['NZDCAD_CLOSE_LOCATION'] = ((df['Close'] - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['NZDUSD_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['NZDUSD_ATR_EXPANSION'] = (df['ATR_14'] /(df['ATR_50'] + 1e-9))
    df['NZDUSD_TREND_ALIGNMENT'] = ((df['EMA_20'] > df['EMA_50']) &(df['EMA_50'] > df['EMA_100']) &(df['EMA_100'] > df['EMA_200'])).astype(int)
    df['NZDUSD_BREAKOUT_POWER'] = ((df['Close'] - df['High'].rolling(20).max().shift(1)) /(df['ATR'] + 1e-9))
    df['NZDUSD_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))
    df['NZDUSD_RSI_VELOCITY'] = (df['RSI_14'] - df['RSI_14'].shift(3))
    df['NZDUSD_RSI_ACCELERATION'] = (df['NZDUSD_RSI_VELOCITY'] -df['NZDUSD_RSI_VELOCITY'].shift(3))
    df['NZDUSD_MACD_ACCELERATION'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(3))
    df['NZDUSD_COMPRESSION_RATIO'] = (df['bollinger_width_20'] /(df['ATR'] + 1e-9))
    df['NZDUSD_SESSION_RANGE'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(10).mean() + 1e-9))

    df['XAU_VOLATILITY_REGIME'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['XAU_ATR_EXPLOSION'] = (df['ATR_14'] /(df['ATR_14'].rolling(20).mean() + 1e-9))
    df['XAU_ATR_ACCELERATION'] = (df['ATR_14'] -df['ATR_14'].shift(5))
    df['XAU_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['XAU_TREND_ACCELERATION'] = (df['EMA_50'] -df['EMA_50'].shift(5))
    df['XAU_EMA_DISTANCE'] = ((df['Close'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['XAU_TREND_ALIGNMENT'] = ((df['EMA_20'] > df['EMA_50']) &(df['EMA_50'] > df['EMA_100']) &(df['EMA_100'] > df['EMA_200'])).astype(int)
    high20 = df['High'].rolling(20).max()
    df['XAU_BREAKOUT_PRESSURE'] = ((df['Close'] - high20.shift(1)) /(df['ATR'] + 1e-9))
    low20 = df['Low'].rolling(20).min()
    df['XAU_BREAKDOWN_PRESSURE'] = ((low20.shift(1) - df['Close']) /(df['ATR'] + 1e-9))
    df['XAU_BREAKOUT_VOLATILITY'] = (df['XAU_BREAKOUT_PRESSURE'] *df['XAU_VOLATILITY_REGIME'])
    df['XAU_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))
    df['XAU_COMPRESSION_RATIO'] = (df['bollinger_width_20'] /(df['ATR'] + 1e-9))
    df['XAU_BB_EXPANSION_SPEED'] = (df['bollinger_width_20'].diff())
    df['XAU_RSI_VELOCITY'] = (df['RSI_14'] -df['RSI_14'].shift(3))
    df['XAU_RSI_ACCELERATION'] = (df['XAU_RSI_VELOCITY'] -df['XAU_RSI_VELOCITY'].shift(3))
    df['XAU_MACD_ACCELERATION'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(3))
    df['XAU_MOMENTUM_PERSISTENCE'] = ((df['Close'] > df['Close'].shift(1)) &(df['Close'].shift(1) > df['Close'].shift(2)) &(df['Close'].shift(2) > df['Close'].shift(3))).astype(int)
    df['XAU_IMPULSE_STRENGTH'] = (abs(df['Close'] - df['Open']) /(df['ATR'] + 1e-9))
    df['XAU_CLOSE_LOCATION'] = ((df['Close'] - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['XAU_UPPER_WICK'] = ((df['High'] - np.maximum(df['Open'], df['Close'])) /((df['High'] - df['Low']) + 1e-9))
    df['XAU_LOWER_WICK'] = ((np.minimum(df['Open'], df['Close']) - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['XAU_LIQUIDITY_SWEEP_HIGH'] = ((df['High'] > high20.shift(1)) &(df['Close'] < high20.shift(1))).astype(int)
    df['XAU_LIQUIDITY_SWEEP_LOW'] = ((df['Low'] < low20.shift(1)) &(df['Close'] > low20.shift(1))).astype(int)
    df['XAU_DISTANCE_HIGH20'] = ((high20 - df['Close']) /(df['ATR'] + 1e-9))
    df['XAU_DISTANCE_LOW20'] = ((df['Close'] - low20) /(df['ATR'] + 1e-9))

    df['XAG_VOLATILITY_REGIME'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['XAG_ATR_EXPLOSION'] = (df['ATR_14'] /(df['ATR_14'].rolling(20).mean() + 1e-9))
    df['XAG_ATR_ACCELERATION'] = (df['ATR_14'] - df['ATR_14'].shift(5))
    df['XAG_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['XAG_TREND_ACCELERATION'] = (df['EMA_50'] -df['EMA_50'].shift(5))
    df['XAG_EMA_DISTANCE'] = ((df['Close'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['XAG_TREND_ALIGNMENT'] = ((df['EMA_20'] > df['EMA_50']) &(df['EMA_50'] > df['EMA_100']) &
    (df['EMA_100'] > df['EMA_200'])).astype(int)
    high20 = df['High'].rolling(20).max()
    df['XAG_BREAKOUT_PRESSURE'] = ((df['Close'] - high20.shift(1)) /(df['ATR'] + 1e-9))
    low20 = df['Low'].rolling(20).min()
    df['XAG_BREAKDOWN_PRESSURE'] = ((low20.shift(1) - df['Close']) /(df['ATR'] + 1e-9))
    df['XAG_BREAKOUT_VOLATILITY'] = (df['XAG_BREAKOUT_PRESSURE'] *df['XAG_VOLATILITY_REGIME'])
    df['XAG_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))
    df['XAG_COMPRESSION_RATIO'] = (df['bollinger_width_20'] /(df['ATR'] + 1e-9))
    df['XAG_BB_EXPANSION_SPEED'] = (df['bollinger_width_20'].diff())
    df['XAG_RSI_VELOCITY'] = (df['RSI_14'] -df['RSI_14'].shift(3))
    df['XAG_RSI_ACCELERATION'] = (df['XAG_RSI_VELOCITY'] -df['XAG_RSI_VELOCITY'].shift(3))
    df['XAG_MACD_ACCELERATION'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(3))
    df['XAG_MOMENTUM_PERSISTENCE'] = ((df['Close'] > df['Close'].shift(1)) &(df['Close'].shift(1) > df['Close'].shift(2)) &
    (df['Close'].shift(2) > df['Close'].shift(3))).astype(int)
    df['XAG_IMPULSE_STRENGTH'] = (abs(df['Close'] - df['Open']) /(df['ATR'] + 1e-9))
    df['XAG_CLOSE_LOCATION'] = ((df['Close'] - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['XAG_UPPER_WICK'] = ((df['High'] - np.maximum(df['Open'], df['Close'])) /((df['High'] - df['Low']) + 1e-9))
    df['XAG_LOWER_WICK'] = ((np.minimum(df['Open'], df['Close']) - df['Low']) /((df['High'] - df['Low']) + 1e-9))
    df['XAG_LIQUIDITY_SWEEP_HIGH'] = ((df['High'] > high20.shift(1)) &(df['Close'] < high20.shift(1))).astype(int)
    df['XAG_LIQUIDITY_SWEEP_LOW'] = ((df['Low'] < low20.shift(1)) &(df['Close'] > low20.shift(1))).astype(int)
    df['XAG_DISTANCE_HIGH20'] = ((high20 - df['Close']) /(df['ATR'] + 1e-9))
    df['XAG_DISTANCE_LOW20'] = ((df['Close'] - low20) /(df['ATR'] + 1e-9))

    df['USDJPY_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['USDJPY_EMA50_SLOPE'] = (df['EMA_50'] -df['EMA_50'].shift(5))
    df['USDJPY_EMA200_SLOPE'] = (df['EMA_200'] -df['EMA_200'].shift(10))
    df['USDJPY_TREND_ALIGNMENT'] = ((df['EMA_20'] > df['EMA_50']) &(df['EMA_50'] > df['EMA_200'])).astype(int)
    df['USDJPY_ATR_EXPANSION'] = (df['ATR_14'] /(df['ATR_14'].rolling(50).mean() + 1e-9))
    high20 = df['High'].rolling(20).max()
    df['USDJPY_BREAKOUT_STRENGTH'] = ((df['Close'] - high20.shift(1)) /(df['ATR'] + 1e-9))
    low20 = df['Low'].rolling(20).min()
    df['USDJPY_BREAKDOWN_STRENGTH'] = ((low20.shift(1) - df['Close']) /(df['ATR'] + 1e-9))
    df['USDJPY_MOMENTUM_PERSISTENCE'] = ((df['Close'] > df['Close'].shift(1)) &(df['Close'].shift(1) > df['Close'].shift(2)) &
    (df['Close'].shift(2) > df['Close'].shift(3))).astype(int)
    df['USDJPY_RSI_VELOCITY'] = (df['RSI_14'] -df['RSI_14'].shift(3))
    df['USDJPY_RSI_ACCELERATION'] = (df['USDJPY_RSI_VELOCITY'] -df['USDJPY_RSI_VELOCITY'].shift(3))
    df['USDJPY_MACD_SLOPE'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(3))
    df['USDJPY_VOLATILITY_REGIME'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['USDJPY_EMA200_DISTANCE'] = ((df['Close'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['USDJPY_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))
    df['USDJPY_IMPULSE_RATIO'] = (abs(df['Close'] - df['Open']) /(df['ATR'] + 1e-9))

    df['USDSEK_VOLATILITY_REGIME'] = (df['ATR_14'] /(df['ATR_100'] + 1e-9))
    df['USDSEK_ATR_EXPLOSION'] = (df['ATR_14'] /(df['ATR_14'].rolling(20).mean() + 1e-9))
    df['USDSEK_ATR_ACCELERATION'] = (df['ATR_14'] -df['ATR_14'].shift(5))
    df['USDSEK_TREND_STRENGTH'] = (abs(df['EMA_50'] - df['EMA_200']) /(df['ATR'] + 1e-9))
    df['USDSEK_REVERSAL_PRESSURE'] = ((df['Close'] - df['EMA_50']) /(df['ATR'] + 1e-9))
    df['USDSEK_BB_COMPRESSION'] = (df['bollinger_width_20'] /(df['ATR'] + 1e-9))
    df['USDSEK_BB_EXPANSION'] = (df['bollinger_width_20'].diff())
    df['USDSEK_RANGE_EXPANSION'] = ((df['High'] - df['Low']) /((df['High'] - df['Low']).rolling(20).mean() + 1e-9))
    df['USDSEK_RSI_REVERSAL'] = (df['RSI_14'] -df['RSI_14'].shift(5))
    df['USDSEK_MACD_ACCELERATION'] = (df['MACD_HIST'] -df['MACD_HIST'].shift(5))
    high20 = df['High'].rolling(20).max()
    df['USDSEK_SWEEP_HIGH'] = ((df['High'] > high20.shift(1)) &(df['Close'] < high20.shift(1))).astype(int)
    low20 = df['Low'].rolling(20).min()
    df['USDSEK_SWEEP_LOW'] = ((df['Low'] < low20.shift(1)) &(df['Close'] > low20.shift(1))).astype(int)
    df['USDSEK_DISTANCE_HIGH20'] = ((high20 - df['Close']) /(df['ATR'] + 1e-9))
    df['USDSEK_DISTANCE_LOW20'] = ((df['Close'] - low20) /(df['ATR'] + 1e-9))
    df['USDSEK_IMPULSE_STRENGTH'] = (abs(df['Close'] - df['Open']) /(df['ATR'] + 1e-9))


    threshold = 0.7
    nan_fraction = df.isna().mean()
    cols_to_keep = nan_fraction[nan_fraction < threshold].index
    df = df[cols_to_keep]
    # print("Columns kept:", len(cols_to_keep))
    # print("Columns dropped:", len(df.columns) - len(cols_to_keep))

    df.set_index("Date", inplace=True)
    return df





def candles_to_frame(candles, symbol: str = "") -> pd.DataFrame:
    """Convert the bot's ``Candle`` objects into Ezee's OHLCV frame."""

    rows = []
    for candle in candles:
        rows.append(
            {
                "Date": pd.to_datetime(int(candle.time), unit="s", utc=True),
                "Open": float(candle.open),
                "High": float(candle.high),
                "Low": float(candle.low),
                "Close": float(candle.close),
                "Volume": float(candle.tick_volume or 0),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    if symbol:
        frame.attrs["symbol"] = symbol
    return frame


def feature_frame(candles, symbol: str = "", min_rows: int = 250):
    """Return a clean feature frame with the newest bar last.

    ``None`` means the history is too short or the ported formulas produced
    no complete row.  Callers treat that as a model abstention, never as a
    reason to trade blind.
    """

    raw = candles_to_frame(candles, symbol=symbol)
    if raw.empty or len(raw) < min_rows:
        return None
    try:
        frame = apply_features(raw)
    except Exception:  # noqa: BLE001 - a bad feature row must not kill the loop
        return None
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        return None
    return frame
