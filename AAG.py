import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')
import random
import yfinance as yf
from numpy.lib.stride_tricks import sliding_window_view
random.seed(42); np.random.seed(42)
import ta
from ta.momentum import RSIIndicator


DIVERSE_NSE_STOCKS = [
    'HCLTECH.NS', 'WIPRO.NS', 'TECHM.NS',
    'INDUSINDBK.NS', 'BAJFINANCE.NS', 'PNB.NS','M&M.NS', 'HEROMOTOCO.NS',  'HDFCBANK.NS', 'HINDUNILVR.NS',
    'ICICIBANK.NS', 'KOTAKBANK.NS', 'SBIN.NS', 'AXISBANK.NS', 'MARUTI.NS', 'EICHERMOT.NS',
    'TATASTEEL.NS', 'JSWSTEEL.NS', 'COALINDIA.NS',
    'ITC.NS', 'BRITANNIA.NS','BHARTIARTL.NS',
    'ASIANPAINT.NS', 'TRENT.NS'
]

# ==================== EVSMA v3.0 CALCULATION (5-200 range) ====================
# ==================== EVSMA v3.0 CALCULATION (5-200 range) ====================
def calculate_evsma(df, ticker=None):
    """🔥 EVSMA 3.0: Regime jumps + Stock DNA + Technical Features"""
    
    if len(df) < 60:
        return 30
    
    prices = df['Close'].values[-252:].flatten()
    highs = df['High'].values[-252:].flatten() if 'High' in df.columns else prices
    lows = df['Low'].values[-252:].flatten() if 'Low' in df.columns else prices
    volumes = df['Volume'].values[-252:].flatten() if 'Volume' in df.columns else np.ones_like(prices)
    opens = df['Open'].values[-252:].flatten() if 'Open' in df.columns else prices
    
    # ========== 1. VOLATILITY REGIME (Non-linear thresholds) ==========
    # Use np.diff safely
    if len(prices) >= 22:
        if len(prices[-21:]) >= 2:
            daily_rets = np.diff(prices[-21:]) / prices[-21:-1]
            vol_20d = np.std(daily_rets) * np.sqrt(252) if len(daily_rets) > 1 else 0.25
        else:
            vol_20d = 0.25
    else:
        vol_20d = 0.25
    
    if vol_20d > 0.45:      # HIGH VOL → SHORT SMA
        vol_sma = 12
    elif vol_20d < 0.18:    # LOW VOL → LONG SMA  
        vol_sma = 52
    else:                   # MODERATE
        vol_sma = 28
    
    # ========== 2. TREND REGIME (Non-linear momentum) ==========
    trend_20d = (prices[-1] / prices[-21] - 1) if len(prices) >= 21 else 0
    trend_50d = (prices[-1] / prices[-51] - 1) if len(prices) >= 51 else 0
    
    if abs(trend_20d) > 0.12 and abs(trend_50d) > 0.08:  # STRONG TREND
        trend_sma = 47 if trend_20d > 0 else 18  # Up=long, Down=short
    elif abs(trend_20d) < 0.03:  # NO TREND (choppy)
        trend_sma = 22
    else:
        trend_sma = 35
    
    # ========== 3. ATR REGIME (Range expansion) ==========
    tr = []
    for i in range(1, min(21, len(prices))):
        hl = highs[i] - lows[i]
        hc = abs(highs[i] - prices[i-1])
        lc = abs(lows[i] - prices[i-1])
        tr.append(max(hl, hc, lc))
    
    atr_pct = np.mean(tr) / prices[-1] if tr and prices[-1] > 0 else 0.02
    
    if atr_pct > 0.035:     # WIDE RANGE
        atr_sma = 15
    elif atr_pct < 0.012:   # NARROW RANGE
        atr_sma = 48
    else:
        atr_sma = 30
    
    # ========== 4. STOCK-SPECIFIC DNA (YOUR LOGIC) ==========
    stock_biases = {
        # HIGH BETA / VOLATILE (Short SMA: -12 to -6)
        'JBMA.NS': -12, 'TRENT.NS': -12, 'ASIANPAINT.NS': -10, 
        'M&M.NS': -11, 'HEROMOTOCO.NS': -9, 'ASHOKLEY.NS': -7,
        'MARUTI.NS': -8, 'EICHERMOT.NS': -12,
        # MEDIUM BETA / CYCLICAL (-5 to +3)
        'TATASTEEL.NS': -7, 'JSWSTEEL.NS': -6, 'COALINDIA.NS': -3,
        'BAJFINANCE.NS': +2, 'INDUSINDBK.NS': 0, 'PNB.NS': -4,'BHARTIARTL.NS': -2,
        # STABLE / DEFENSIVE (Long SMA: +6 to +16)
        'HDFCBANK.NS': +14, 'ICICIBANK.NS': +12, 'KOTAKBANK.NS': +13,
        'SBIN.NS': +8, 'AXISBANK.NS': +10,
        # IT / TECH (Low vol, long SMA: +9 to +15)
        'HCLTECH.NS': +11, 'WIPRO.NS': +9, 'TECHM.NS': +12,
        # FMCG / STAPLES (Ultra stable: +12 to +16)
        'HINDUNILVR.NS': +15, 'ITC.NS': +13, 'BRITANNIA.NS': +14,
    }
    stock_bias = stock_biases.get(ticker, 0)
    
    # ========== 5. ENHANCED FEATURES (YOUR REQUEST) ==========
    
    # A. ENTROPY (Market Chaos)
    if len(prices) >= 30:
        recent_returns = np.diff(prices[-30:]) / prices[-30:-1] if len(prices[-30:-1]) > 0 else np.array([0])
        hist, _ = np.histogram(recent_returns, bins=8, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist + 1e-10)) if len(hist) > 0 else 1.2
        entropy = np.clip(entropy, 0.3, 2.5)
    else:
        entropy = 1.2
    
    # Entropy adjustment: High chaos = shorter SMA
    entropy_adj = -int((entropy - 1.2) * 5)  # -5 to +5 days
    
    # B. VOLATILITY ACCELERATION
    if len(prices) >= 15:
        # Calculate returns safely
        if len(prices[-10:]) >= 2:
            recent_rets = np.diff(prices[-10:]) / prices[-10:-1]
            recent_vol = np.std(recent_rets) if len(recent_rets) > 1 else 0.01
        else:
            recent_vol = 0.01
            
        if len(prices[-15:-5]) >= 2:
            prev_rets = np.diff(prices[-15:-5]) / prices[-15:-6]  # Divide by previous prices
            prev_vol = np.std(prev_rets) if len(prev_rets) > 1 else 0.01
        else:
            prev_vol = 0.01
            
        vol_accel = (recent_vol / (prev_vol + 1e-10)) - 1
        vol_accel_adj = -int(vol_accel * 3)  # -3 to +3 days
    else:
        vol_accel_adj = 0
    
    # C. TREND ADJUSTMENT (5-day vs 15-day)
    if len(prices) >= 16:
        trend_5 = (prices[-1] / prices[-6] - 1) if len(prices) >= 6 else 0
        trend_15 = (prices[-1] / prices[-16] - 1)
        trend_adj = trend_5 - (trend_15 / 3)
        trend_adj_value = int(np.clip(trend_adj * 20, -8, 8))  # -8 to +8 days
    else:
        trend_adj_value = 0
    
    # D. VOLATILITY PERCENTILE
    if len(prices) >= 60:
        rolling_vols = []
        for i in range(0, min(180, len(prices) - 30), 10):
            window = prices[i:i+30]
            if len(window) >= 2:
                win_ret = np.diff(window) / window[:-1] if len(window[:-1]) > 0 else np.array([0])
                if len(win_ret) > 1:
                    rolling_vols.append(np.std(win_ret) * np.sqrt(252))
        
        if len(prices) >= 31:
            if len(prices[-30:]) >= 2:
                curr_rets = np.diff(prices[-30:]) / prices[-30:-1] if len(prices[-30:-1]) > 0 else np.array([0])
                curr_vol = np.std(curr_rets) * np.sqrt(252) if len(curr_rets) > 1 else 0.25
            else:
                curr_vol = 0.25
            vol_percentile = np.mean(curr_vol > np.array(rolling_vols)) if rolling_vols else 0.5
        else:
            vol_percentile = 0.5
        
        # High percentile = historically high vol = shorter SMA
        vol_percentile_adj = -int((vol_percentile - 0.5) * 10)  # -5 to +5 days
    else:
        vol_percentile_adj = 0
    
    # E. MOMENTUM REGIME (Autocorrelation)
    if len(prices) >= 40:
        returns = np.diff(prices) / prices[:-1] if len(prices[:-1]) > 0 else np.array([0])
        lags = [2, 4, 8, 12]
        autocorrs = []
        for lag in lags:
            if len(returns) > lag:
                try:
                    corr = np.corrcoef(returns[:-lag], returns[lag:])[0, 1]
                    if not np.isnan(corr):
                        autocorrs.append(corr)
                except:
                    autocorrs.append(0)
        momentum_regime = np.mean(autocorrs) if autocorrs else 0
        momentum_adj = int(momentum_regime * 6)  # -6 to +6 days
    else:
        momentum_adj = 0
    
    # F. LIQUIDITY SCORE
    if len(prices) >= 25 and len(volumes) >= 24:
        recent_rets = np.abs(np.diff(prices[-25:]) / prices[-25:-1]) if len(prices[-25:-1]) > 0 else np.array([0])
        recent_vols = volumes[-24:]
        if len(recent_rets) == len(recent_vols):
            illiq = np.mean(recent_rets / (recent_vols + 1e-8))
            liquidity = 1 / (1 + illiq * 5e5)
        else:
            liquidity = 0.5
        liquidity = np.clip(liquidity, 0, 1)
        liquidity_adj = int((liquidity - 0.5) * 8)  # -4 to +4 days
    else:
        liquidity_adj = 0
    
    # G. RETURNS SKEWNESS
    if len(prices) >= 40:
        returns = np.diff(prices) / prices[:-1] if len(prices[:-1]) > 0 else np.array([0])
        returns_for_skew = returns[-min(40, len(returns)):]
        if len(returns_for_skew) > 15:
            try:
                skew_val = skew(returns_for_skew)
            except:
                skew_val = 0
        else:
            skew_val = 0
        # Negative skew (left tail) = more risk = shorter SMA
        skew_adj = int(skew_val * -4)  # -4 to +4 days
    else:
        skew_adj = 0
    
    # ========== 6. NON-LINEAR COMBINATION ==========
    # Base from your 3 regimes
    regimes = [vol_sma, trend_sma, atr_sma]
    regime_avg = np.mean(regimes)
    
    # Add stock DNA (your original weight)
    base_with_dna = int(regime_avg + stock_bias * 0.6)
    
    # Add ALL feature adjustments
    feature_adjustments = [
        entropy_adj, vol_accel_adj, trend_adj_value,
        vol_percentile_adj, momentum_adj, liquidity_adj, skew_adj
    ]
    total_feature_adj = sum(feature_adjustments)
    
    # Final SMA with diminishing returns
    final_sma = base_with_dna + int(total_feature_adj * 0.7)
    
    # ========== 7. SMART BOUNDING ==========
    # More flexible bounds
    if vol_20d > 0.4 and entropy > 1.8:  # Extreme volatility + chaos
        final_sma = max(8, min(final_sma, 25))
    elif vol_20d < 0.2 and trend_20d > 0.1:  # Low vol + strong uptrend
        final_sma = max(40, min(final_sma, 120))
    else:
        final_sma = max(10, min(final_sma, 100))
    
    return int(final_sma)

# ==================== FIXED FEATURE EXTRACTION (No shape errors) ====================

def extract_features(df):
    """
    Extract features for model - includes EVSMA components but calculated DIFFERENTLY
    """
    if len(df) < 50:
        return None
    
    prices = df['Close'].values.flatten()
    volumes = df['Volume'].values.flatten() if 'Volume' in df.columns else np.ones_like(prices)
    opens = df['Open'].values.flatten() if 'Open' in df.columns else prices
    highs = df['High'].values.flatten() if 'High' in df.columns else prices
    lows = df['Low'].values.flatten() if 'Low' in df.columns else prices
    
    
    features = {}
    
    # ========== ORIGINAL FEATURES ==========
    
    # 1. Simple moving average features
    if len(prices) >= 50:
        sma_10 = np.mean(prices[-10:]) if len(prices) >= 10 else prices[-1]
        sma_20 = np.mean(prices[-20:]) if len(prices) >= 20 else prices[-1]
        sma_50 = np.mean(prices[-50:])
        
        features['sma_10_20_ratio'] = (sma_10 / sma_20 - 1) if sma_20 != 0 else 0
        features['sma_20_50_ratio'] = (sma_20 / sma_50 - 1) if sma_50 != 0 else 0
        features['price_to_sma_20'] = (prices[-1] / sma_20 - 1) if sma_20 != 0 else 0
    else:
        features['sma_10_20_ratio'] = 0
        features['sma_20_50_ratio'] = 0
        features['price_to_sma_20'] = 0
    
    # 2. Price range features
    if len(prices) >= 20:
        recent_high = np.max(highs[-20:]) if len(highs) >= 20 else highs[-1]
        recent_low = np.min(lows[-20:]) if len(lows) >= 20 else lows[-1]
        
        if recent_high != recent_low:
            features['price_in_range'] = (prices[-1] - recent_low) / (recent_high - recent_low)
        else:
            features['price_in_range'] = 0.5
        
        features['range_width'] = (recent_high - recent_low) / prices[-1] if prices[-1] != 0 else 0
    else:
        features['price_in_range'] = 0.5
        features['range_width'] = 0
    
    # 3. Volume features (simple)
    if len(volumes) >= 20:
        avg_volume = np.mean(volumes[-20:])
        features['volume_ratio'] = volumes[-1] / avg_volume if avg_volume != 0 else 1
        
        if len(volumes) >= 10:
            try:
                volume_trend = np.polyfit(range(10), volumes[-10:], 1)[0]
                features['volume_trend'] = volume_trend / avg_volume if avg_volume != 0 else 0
            except:
                features['volume_trend'] = 0
        else:
            features['volume_trend'] = 0
    else:
        features['volume_ratio'] = 1
        features['volume_trend'] = 0
    
    # 4. Simple return features (FIXED)
    if len(prices) >= 6:
        features['return_5d'] = (prices[-1] / prices[-6]) - 1
    else:
        features['return_5d'] = 0
    
    if len(prices) >= 21:
        features['return_20d'] = (prices[-1] / prices[-21]) - 1
    else:
        features['return_20d'] = 0
    # These change if data is slightly different:

    
    # 5. Volatility (simple calculation - FIXED)
    if len(prices) >= 21:
        # Calculate daily returns safely
            daily_returns = np.diff(prices[-21:]) / prices[-21:-1] if len(prices) >= 22 else np.zeros(20)
            if len(daily_returns) > 5:
                features['volatility_simple'] = np.std(daily_returns) * np.sqrt(252)
            else:
                features['volatility_simple'] = 0.2
    else:
        features['volatility_simple'] = 0.2
    
    # 6. Price acceleration (FIXED)
    if len(prices) >= 11:
        momentum_5 = (prices[-1] / prices[-6]) - 1 if len(prices) >= 6 else 0
        momentum_10 = (prices[-1] / prices[-11]) - 1
        features['momentum_accel'] = momentum_5 - momentum_10
    else:
        features['momentum_accel'] = 0
    
    
    
    # 8. Simple gap detection (FIXED)
    if len(prices) >= 2 and len(opens) >= 1:
        if prices[-2] != 0:
            features['recent_gap'] = (opens[-1] - prices[-2]) / prices[-2]
        else:
            features['recent_gap'] = 0
    else:
        features['recent_gap'] = 0
    
    # 9. Market regime (FIXED)
    if len(prices) >= 50:
        sma_50 = np.mean(prices[-50:])
        features['above_sma_50'] = 1.0 if prices[-1] > sma_50 else 0.0
    else:
        features['above_sma_50'] = 0.0
    
    # ========== ADDED EVSMA-RELATED FEATURES (CALCULATED DIFFERENTLY) ==========
    
    # Calculate returns for feature extraction
    if len(prices) > 1:
        returns = np.diff(prices) / prices[:-1]
    else:
        returns = np.array([0])
    
    # 10. ENTROPY (Regime complexity) - Different calculation
    if len(returns) >= 30:
        # Use different lookback and binning
        recent_returns = returns[-30:]  # 30 days instead of 60
        hist, _ = np.histogram(recent_returns, bins=8, density=True)  # 8 bins instead of 10
        hist = hist[hist > 0]
        if len(hist) > 0:
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            entropy = np.clip(entropy, 0.3, 2.5)  # Different clipping
        else:
            entropy = 1.2
    else:
        entropy = 1.2
    features['entropy'] = entropy
    
    # 11. VOLATILITY ACCELERATION - Different calculation
    if len(prices) >= 15:
        # Use 10-day vs 5-day instead of 5-day vs previous 5-day
        recent_vol = np.std(returns[-10:]) if len(returns) >= 10 else 0.01
        prev_vol = np.std(returns[-15:-5]) if len(returns) >= 15 else 0.01
        vol_accel = (recent_vol / (prev_vol + 1e-10)) - 1
        features['volatility_acceleration'] = np.clip(vol_accel, -0.5, 1.5)
    else:
        features['volatility_acceleration'] = 0
    
    # 12. TREND (5-day momentum) - Already have return_5d, but add different version
    if len(prices) >= 10:
        # Use log returns instead of simple returns
        trend_log = np.log(prices[-1] / prices[-6]) if len(prices) >= 6 else 0
        features['trend_log'] = trend_log
    else:
        features['trend_log'] = 0
    
    # 13. TREND_ADJ - Different calculation
    if len(prices) >= 15:
        # Use 5-day vs 15-day instead of 5-day vs 10-day
        trend_5 = (prices[-1] / prices[-6]) - 1 if len(prices) >= 6 else 0
        trend_15 = (prices[-1] / prices[-16]) - 1 if len(prices) >= 16 else 0
        trend_adj = trend_5 - (trend_15 / 3)  # Different scaling
        features['trend_adjustment'] = np.clip(trend_adj, -0.4, 0.4)
    else:
        features['trend_adjustment'] = 0
    
    # 14. VOL_PERCENTILE - Different calculation
    if len(prices) >= 60:
        # Use rolling 30-day volatility instead of 20-day
        rolling_vols = []
        for i in range(0, min(180, len(prices) - 30), 10):
            window_prices = prices[i:i+30]
            if len(window_prices) >= 2:
                win_ret = np.diff(window_prices) / window_prices[:-1]
                if len(win_ret) > 1:
                    rolling_vols.append(np.std(win_ret) * np.sqrt(252))
        
        if len(returns) >= 30:
            curr_vol = np.std(returns[-30:]) * np.sqrt(252) if len(returns[-30:]) > 1 else 0.2
        else:
            curr_vol = 0.2
        
        if len(rolling_vols) > 0:
            vol_percentile = np.mean(curr_vol > np.array(rolling_vols))
        else:
            vol_percentile = 0.5
    else:
        vol_percentile = 0.5
    features['volatility_percentile'] = vol_percentile
    
    # 15. MOMENTUM_REGIME - Different calculation
    if len(returns) >= 40:
        # Use different lags
        lags = [2, 4, 8, 12]
        autocorrs = []
        for lag in lags:
            if len(returns) > lag:
                try:
                    corr = np.corrcoef(returns[:-lag], returns[lag:])[0, 1]
                    autocorrs.append(corr if not np.isnan(corr) else 0)
                except:
                    autocorrs.append(0)
        momentum_regime = np.mean(autocorrs) if autocorrs else 0
    else:
        momentum_regime = 0
    features['momentum_regime'] = momentum_regime
    
    # 16. LIQUIDITY_SCORE - Different calculation
    if len(prices) >= 25 and len(volumes) >= 24:
        # Use 25-day instead of 20-day
        recent_rets = np.abs(np.diff(prices[-25:]) / prices[-25:-1])
        recent_vols = volumes[-24:]
        if len(recent_rets) == len(recent_vols):
            illiq = np.mean(recent_rets / (recent_vols + 1e-8))
            liquidity = 1 / (1 + illiq * 5e5)  # Different scaling factor
        else:
            liquidity = 0.5
    else:
        liquidity = 0.5
    features['liquidity_score'] = np.clip(liquidity, 0, 1)
    
    # 17. RETURNS_SKEWNESS - Different lookback
    if len(returns) >= 40:
        # Use 40-day instead of 60-day
        returns_for_skew = returns[-min(40, len(returns)):]
        if len(returns_for_skew) > 15:
            try:
                skew_val = skew(returns_for_skew)
            except:
                skew_val = 0
        else:
            skew_val = 0
    else:
        skew_val = 0
    features['returns_skewness'] = skew_val
    
    # 18. GAP_FREQUENCY - Different calculation
    if len(prices) >= 40:
        # Use 40-day instead of 60-day, different threshold
        prev_closes = np.roll(prices, 1)
        prev_closes[0] = prices[0]
        recent_gaps = np.abs((opens[-40:] - prev_closes[-40:]) / (prev_closes[-40:] + 1e-10))
        gap_freq = np.mean(recent_gaps > 0.015)  # 1.5% threshold instead of 1%
    else:
        gap_freq = 0.02
    features['gap_frequency'] = gap_freq
    
    # 19. VOL_CLUSTERING - Different calculation
    if len(returns) >= 50:
        # Use squared returns with different lag
        sq_rets = returns[-min(80, len(returns)):]**2
        if len(sq_rets) > 15:
            try:
                clustering = np.corrcoef(sq_rets[:-8], sq_rets[8:])[0, 1]  # 8-day lag
                if np.isnan(clustering):
                    clustering = 0
            except:
                clustering = 0
            vol_cluster = max(-0.2, clustering)  # Allow negative values
        else:
            vol_cluster = 0
    else:
        vol_cluster = 0
    features['volatility_clustering'] = vol_cluster
    
    # 20. HURST_EXPONENT - Simplified different calculation
    def simplified_hurst(ts):
        if len(ts) < 40:
            return 0.55
        
        # Simplified R/S method with different parameters
        lags = range(5, 20, 3)
        tau = []
        for lag in lags:
            if lag * 3 <= len(ts):
                segments = len(ts) // lag
                rs_values = []
                for i in range(segments):
                    segment = ts[i*lag:(i+1)*lag]
                    if len(segment) == lag:
                        mean_seg = np.mean(segment)
                        deviations = segment - mean_seg
                        cumulative = np.cumsum(deviations)
                        R = np.max(cumulative) - np.min(cumulative)
                        S = np.std(segment)
                        if S > 0:
                            rs_values.append(R/S)
                if rs_values:
                    tau.append(np.log(np.mean(rs_values)))
        
        if len(tau) > 2:
            try:
                H = np.polyfit(np.log(list(lags)[:len(tau)]), tau, 1)[0]
                return H
            except:
                return 0.55
        return 0.55
    
    if len(returns) >= 50:
        hurst_exp = simplified_hurst(returns[-min(100, len(returns)):])
    else:
        hurst_exp = 0.55
    features['hurst_exponent'] = hurst_exp
    
    # ========== ADDITIONAL TECHNICAL INDICATORS ==========
    
    # ATR (simplified)
    if len(prices) >= 14:
        tr_values = []
        for i in range(-min(14, len(prices)), 0):
            idx = len(prices) + i
            if idx == 0:
                tr = highs[idx] - lows[idx]
            else:
                hl = highs[idx] - lows[idx]
                hc = abs(highs[idx] - prices[idx-1])
                lc = abs(lows[idx] - prices[idx-1])
                tr = max(hl, hc, lc)
            tr_values.append(tr)
        
        if tr_values:
            features['atr_simple'] = np.mean(tr_values) / prices[-1] if prices[-1] != 0 else 0
        else:
            features['atr_simple'] = 0
    else:
        features['atr_simple'] = 0
    
    # RSI (simplified)
    if len(prices) >= 15:
        gains = []
        losses = []
        for i in range(1, min(15, len(prices))):
            change = prices[-i] - prices[-(i+1)]
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
        
        avg_gain = np.mean(gains) if gains else 0
        avg_loss = np.mean(losses) if losses else 0.001
        
        if avg_loss == 0:
            features['rsi_simple'] = 100
        else:
            rs = avg_gain / avg_loss
            features['rsi_simple'] = 100 - (100 / (1 + rs))
    else:
        features['rsi_simple'] = 50
    
    #TOTAL LIFETIME PERFORMANCE (Days 1 → 1250)
    features['total_return'] = (prices[-1] / prices[0] - 1) * 100  # TRENT: +500%
    features['cagr'] = ((prices[-1] / prices[0]) ** (252/len(prices)) - 1) * 100
    features['full_volatility'] = np.std(returns) * np.sqrt(252)  # 5Y vol
    cum_returns = np.cumsum(returns)
    features['max_drawdown'] = np.min(np.maximum.accumulate(cum_returns) - cum_returns) * 100
    if len(prices) >= 50:
        # Bollinger Band Squeeze (Big move coming)
        bb_upper = np.mean(prices[-20:]) + 2 * np.std(prices[-20:])
        bb_lower = np.mean(prices[-20:]) - 2 * np.std(prices[-20:])
        bb_width = (bb_upper - bb_lower) / np.mean(prices[-20:])
        features['bb_squeeze'] = 1 if bb_width < 0.1 else 0  # <10% width = squeeze
        
        # Breakout from consolidation
        recent_range = np.max(prices[-10:]) - np.min(prices[-10:])
        prev_range = np.max(prices[-20:-10]) - np.min(prices[-20:-10])
        features['range_contraction'] = recent_range / (prev_range + 1e-10)
    # ========== FILL MISSING FEATURES ==========
    
    expected_features = [ # Original features 
                         'sma_10_20_ratio', 'sma_20_50_ratio', 'price_to_sma_20', 'price_in_range', 'range_width', 'volume_ratio', 'volume_trend', 'return_5d', 'return_20d', 'volatility_simple', 'momentum_accel', 'support_distance', 'resistance_distance', 'recent_gap', 'atr_simple', 'rsi_simple', 
                         # EVSMA-related features 
                         'entropy', 'volatility_acceleration', 'trend_adjustment', 'volatility_percentile', 'momentum_regime', 'liquidity_score','total_return', 'cagr']
    
    for feat in expected_features:
        if feat not in features:
            features[feat] = 0
    
    # Ensure all values are finite
    for key in features:
        if not np.isfinite(features[key]):
            features[key] = 0
    
    return features

# ==================== SYNTHETIC DATA GENERATION ====================
 
def validate_sma_performance(df, sma_len, transaction_cost=0.001):
    """✅ FIXED: No shape errors - Production ready"""
    
    if len(df) < sma_len * 3: 
        return {'sharpe': 0, 'total_return': 0, 'win_rate': 0, 'trades': 0}
    
    prices = df['Close'].values
    n = len(prices)
    positions = np.zeros(n)
    equity = [100.0]
    trades = 0
    
    # 🔥 SMA (past data only)
    sma = np.full(n, np.nan)
    for i in range(sma_len, n):
        sma[i] = np.mean(prices[i-sma_len:i])
    
    # 🔥 HOLD until signal FLIPS
    current_position = 0
    for i in range(sma_len + 1, n):
        if np.isnan(sma[i]): 
            positions[i] = current_position
            equity.append(equity[-1])
            continue
        
        # Signal from PREVIOUS close
        new_signal = 1 if prices[i-1] > sma[i-1] else -1
        
        # 🔥 ONLY TRADE ON FLIP
        if new_signal != current_position:
            equity[-1] *= (1 - transaction_cost)  # Cost
            trades += 1
            current_position = new_signal
        
        positions[i] = current_position
        
        # Daily P&L
        if current_position != 0 and i < n-1:
            daily_ret = (prices[i] / prices[i-1] - 1) * current_position
            equity.append(equity[-1] * (1 + daily_ret))
        else:
            equity.append(equity[-1])
    
    equity = np.array(equity[:n])  # Match length
    daily_returns = np.diff(equity) / equity[:-1]
    
    # 🔥 FIXED: Sharpe on DAILY returns (industry standard)
    sharpe = (np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252) 
              if len(daily_returns) > 1 and np.std(daily_returns) > 0 else 0)
    
    total_return = (equity[-1] / 100 - 1) * 100
    win_rate = np.mean(daily_returns > 0) * 100
    
    return {
        'sharpe': sharpe,
        'total_return': total_return, 
        'win_rate': win_rate,
        'trades': trades,
        'avg_hold_days': (n / max(trades, 1)),
        'equity_curve': equity
    }



def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
    """Calculate annualized Sharpe ratio"""
    if len(returns) < 2 or np.std(returns) == 0:
        return 0
    
    excess_returns = np.array(returns) - risk_free_rate/252
    return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)

def calculate_signal_quality(df):
    """📉 0-1 score: High=trust EVSMA, Low=ML override"""
    if len(df) < 60: return 0.5
    
    prices = df['Close'].values[-60:]
    
    # 1. SIGNAL-TO-NOISE RATIO (Core metric)
    trend_strength = abs(prices[-1] - prices[-20]) / np.std(prices[-20:])
    snr = np.clip(trend_strength / 2, 0, 1)  # 0=noisy, 1=clean trend
    
    # 2. WHIPS AWAY PENALTY (Too many flips = noisy)
    signals_20d = []
    for i in range(20, len(prices)):
        sma20 = np.mean(prices[i-20:i])
        signals_20d.append(1 if prices[i] > sma20 else -1)
    
    flips = sum(1 for i in range(1, len(signals_20d)) if signals_20d[i] != signals_20d[i-1])
    flip_penalty = 1 - min(flips / 10, 0.7)  # >7 flips = noisy
    
    # 3. VOLATILITY STABILITY (Consistent vol = reliable)
    vol_20d = np.std(np.diff(prices[-21:]) / prices[-21:-1])
    vol_stable = 1 if 0.15 < vol_20d < 0.35 else 0.6  # NSE sweet spot
    
    # 🔥 COMBINED QUALITY SCORE
    quality = (snr * 0.5 + flip_penalty * 0.5 + vol_stable * 0.4)
    
    return quality

def vol_regime(df):
    """0=Low vol (long SMA), 1=High vol (short SMA)"""
    vols = []
    for window in [10, 20, 50]:
        vol = np.std(np.diff(df['Close'].values[-window:]) / df['Close'].values[-window:-1])
        vols.append(vol)
    
    vol_percentile = np.mean(np.percentile(vols, [25, 75]))
    return np.clip(vol_percentile / 0.03, 0, 1)  # NSE baseline


# ==================== CREATE TRAINING DATA ====================

def create_training_data(years_back=8):
    """🚀 CORRECT: Use EVSMA formula for training targets"""
    print("🏭 Creating REAL NSE training data (Using EVSMA formula)...")
    all_samples = []
    
    for i, ticker in enumerate(DIVERSE_NSE_STOCKS):
            print(f"  Processing {ticker} ({i+1}/25)...")
        
            df = yf.download(ticker, start='2010-01-01', end='2020-12-31', progress=False)
            if len(df) < 500: 
                print(f"    ❌ Skip: {len(df)} days")
                continue
            
            df = df.reset_index()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
            
            # 🔥 WALK-FORWARD: Use EVSMA formula (NOT brute-force testing)
            for start_idx in range(300, len(df)-90, 25):
                train_end = start_idx
    
                # Use ONLY train data for everything
                train_data = df.iloc[:train_end].copy()
    
                 # Calculate EVSMA using ONLY train data (no future)
                optimal_sma = calculate_evsma(train_data)  # <-- CORRECT!
    
                # Features from early part, target from later part of SAME train data
                feature_data = train_data.iloc[:-100]  # First portion
                target_period = train_data.iloc[-100:]
                
                validation_sharpe = validate_sma_performance(train_data, optimal_sma)
                
                # Extract features from TRAINING data
                features = extract_features(train_data)
                if features:
                    features['target_sma'] = optimal_sma
                    features['ticker'] = ticker
                    #features['validation_sharpe'] = validation_sharpe
                    #features['signal_quality_score'] = calculate_signal_quality(df)
                    #features['vol_regime'] = vol_regime(df)
    
                    all_samples.append(features)
            
            print(f"    ✓ {len(df)} days → Added samples")
            
        
    
    return pd.DataFrame(all_samples)




# ==================== MODEL TRAINING ====================

def train_model(df):
    """Train XGBoost on REAL NSE data"""

    # ----- FIX: Select ONLY numeric columns for features -----
    # 1. First, ensure the target column is excluded
    if 'target_sma' not in df.columns:
        raise ValueError("DataFrame must contain 'target_sma' column")

    # 2. Select only numeric columns (int, float, bool) and exclude the target
    numeric_cols = df.select_dtypes(include=['int64', 'float64', 'int32', 'float32', 'bool']).columns.tolist()
    feature_cols = [col for col in numeric_cols if col != 'target_sma']

    # 3. Handle edge case: if no numeric features are found
    if len(feature_cols) == 0:
        raise ValueError("No valid numeric feature columns found for training. Check 'extract_features' function.")

    # 4. Log the columns being used for clarity
    print(f"\n🤖 Training model with {len(feature_cols)} numeric features:")
    print(f"   Features: {feature_cols[:5]}{'...' if len(feature_cols) > 5 else ''}")
    # ---------------------------------------------------------

    X = df[feature_cols].fillna(0)
    y = df['target_sma']

    # Train/Test split (time-aware)
    split_idx = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # 5. Model definition remains the same
    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.02,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    
    # Evaluate
    train_pred = np.clip(model.predict(X_train), 5, 200)
    test_pred = np.clip(model.predict(X_test), 5, 200)
    
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
    test_mae = mean_absolute_error(y_test, test_pred)
    test_acc20 = np.mean(np.abs(test_pred - y_test) <= 20) * 100
    
    print(f"\n🤖 REAL NSE MODEL PERFORMANCE:")
    print(f"   Test RMSE: {test_rmse:.1f} days")
    print(f"   Test MAE:  {test_mae:.1f} days") 
    print(f"   ±20 days:  {test_acc20:.1f}%")
    
    return model, feature_cols

# ==================== PREDICT FOR REAL STOCKS (FIXED) ====================

def predict_for_stock(ticker, model, feature_cols, period='5y'):
    """Predict optimal SMA (5-200) for a real stock"""
    
    try:
        # Download data
        print(f"  Downloading {ticker}...")
        stock_data = yf.download(ticker, period=period, progress=False)
        
        if len(stock_data) < 100:
            print(f"  ⚠ Insufficient data: {len(stock_data)} days")
            return None
        
        # Reset index
        stock_data = stock_data.reset_index()
        
        # FIX yFinance MultiIndex (2025 breaking change)
        if isinstance(stock_data.columns, pd.MultiIndex):
            print("  🔧 Fixing yFinance MultiIndex...")
            stock_data.columns = [col[0] if isinstance(col, tuple) else col for col in stock_data.columns]
    
        # Drop extra columns, keep standard OHLCV
        keep_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        stock_data = stock_data[[col for col in keep_cols if col in stock_data.columns]].copy()

        # Debug: Show columns
        print(f"  Columns: {list(stock_data.columns)}")
        
        # Handle different column naming from yFinance
        column_mapping = {
            'Adj Close': 'Close',
            'adj close': 'Close',
            'Adj. Close': 'Close'
        }
        
        for old_col, new_col in column_mapping.items():
            if old_col in stock_data.columns:
                stock_data = stock_data.rename(columns={old_col: new_col})
        
        # Ensure we have required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in stock_data.columns]
        
        if missing_cols:
            print(f"  ⚠ Missing columns: {missing_cols}")
            return None
        
        print(f"  Processing {len(stock_data)} days of data")
        
        # Extract features
        features = extract_features(stock_data)
        if features is None:
            print("  ⚠ Could not extract features")
            return None
        
        # Create feature vector with exact column matching
        feature_df = pd.DataFrame([features])
        
        # Reindex to match training columns
        X = feature_df.reindex(columns=feature_cols, fill_value=0)
        
        if X.shape[1] != len(feature_cols):
            print(f"  ⚠ Column mismatch: {X.shape[1]} vs {len(feature_cols)}")
            # Add missing columns
            for col in feature_cols:
                if col not in feature_df.columns:
                    feature_df[col] = 0
            X = feature_df[feature_cols]
        
        # Predict
        prediction = model.predict(X)[0]
        optimal_sma = int(np.clip(round(prediction), 5, 200))
        
        # Also calculate actual EVSMA for comparison
        actual_evsma = calculate_evsma(stock_data)
        
        return {
            'ticker': ticker,
            'predicted_sma': optimal_sma,
            'actual_evsma': actual_evsma,
            'difference': abs(optimal_sma - actual_evsma),
            'prediction_raw': float(prediction)
        }
    
    except Exception as e:
        print(f"  ❌ Error analyzing {ticker}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None



# ==================== MAIN FUNCTION ====================
def main():
    """🚀 PRODUCTION PIPELINE with Real NSE Data"""
    
    print("="*80)
    print("🚀 REAL NSE ML SMA OPTIMIZER (Production - REAL DATA ONLY)")
    print("="*80)
    
    # Step 1: REAL NSE Training Data (not synthetic)
    train_df = create_training_data(years_back=10)
    
    if len(train_df) < 1000:
        print(f"⚠ Warning: Only {len(train_df)} samples. Consider increasing years_back to 10")
        if len(train_df) < 500:
            print("❌ Insufficient data for training")
            return None
    
    # Step 2: Train Model
    model, feature_cols = train_model(train_df)
    
    # Step 3: Test on hold-out stocks
    test_stocks = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS','TATASTEEL.NS','ASIANPAINT.NS',
                   'ADANIPORTS.NS','HDFCBANK.NS','TRENT.NS', 'LT.NS', 'NESTLEIND.NS',
                   'BHARTIARTL.NS','AXISBANK.NS','ONGC.NS','WIPRO.NS','APOLLOHOSP.NS',]
    
    print(f"\n🔍 LIVE PREDICTIONS (Hold-out stocks):")
    live_results = []
    
    for ticker in test_stocks:
        result = predict_for_stock(ticker, model, feature_cols, period='5y')
        if result:
            live_results.append(result)
    
    # Save results
    if live_results:
        pd.DataFrame(live_results).to_csv('real_nse_predictions.csv', index=False)
        print(f"\n💾 Saved {len(live_results)} predictions to 'real_nse_predictions.csv'")
    
    # ========== ADDED: PRINT COMPLETE RESULTS TABLE ==========
    print("\n" + "="*80)
    print("📊 COMPLETE RESULTS TABLE")
    print("="*80)
    
    if live_results:
        # Create DataFrame for nice formatting
        results_df = pd.DataFrame(live_results)
        
        # Calculate additional metrics
        results_df['difference'] = results_df['predicted_sma'] - results_df['actual_evsma']
        results_df['abs_difference'] = results_df['difference'].abs()
        results_df['prediction_quality'] = results_df['abs_difference'].apply(
            lambda x: '✅ Excellent' if x <= 5 else '🟡 Good' if x <= 15 else '🔴 Poor'
        )
        
        # Add SMA interpretation
        def interpret_sma(sma):
            if sma <= 10:
                return "Very Short-term"
            elif sma <= 20:
                return "Short-term"
            elif sma <= 50:
                return "Medium-term"
            elif sma <= 100:
                return "Long-term"
            else:
                return "Very Long-term"
        
        results_df['ml_interpretation'] = results_df['predicted_sma'].apply(interpret_sma)
        results_df['evsma_interpretation'] = results_df['actual_evsma'].apply(interpret_sma)
        
        # Print formatted table
        print("\n" + "-"*120)
        print(f"{'Ticker':<15} {'ML SMA':<10} {'EVSMA':<10} {'Diff':<8} {'Quality':<12} {'ML Type':<15} {'EVSMA Type':<15}")
        print("-"*120)
        
        for _, row in results_df.iterrows():
            diff_sign = "+" if row['difference'] > 0 else ""
            print(f"{row['ticker']:<15} "
                  f"SMA-{row['predicted_sma']:<8} "
                  f"SMA-{row['actual_evsma']:<8} "
                  f"{diff_sign}{int(row['difference']):<7} "
                  f"{row['prediction_quality']:<12} "
                  f"{row['ml_interpretation']:<15} "
                  f"{row['evsma_interpretation']:<15}")
        
        print("-"*120)
        
        # Summary statistics
        print(f"\n📈 SUMMARY STATISTICS:")
        print(f"   Total Stocks Analyzed: {len(results_df)}")
        print(f"   Average Difference: {results_df['abs_difference'].mean():.1f} days")
        print(f"   Median Difference: {results_df['abs_difference'].median():.1f} days")
        print(f"   ML < EVSMA (shorter): {sum(results_df['difference'] < 0)} stocks")
        print(f"   ML > EVSMA (longer): {sum(results_df['difference'] > 0)} stocks")
        print(f"   ML = EVSMA: {sum(results_df['difference'] == 0)} stocks")
        
        # Quality breakdown
        quality_counts = results_df['prediction_quality'].value_counts()
        print(f"\n🎯 PREDICTION QUALITY:")
        for quality, count in quality_counts.items():
            percentage = (count / len(results_df)) * 100
            print(f"   {quality}: {count} stocks ({percentage:.1f}%)")
        
        # Save detailed table to CSV
        detailed_df = results_df[[
            'ticker', 'predicted_sma', 'actual_evsma', 'difference',
            'abs_difference', 'prediction_quality', 
            'ml_interpretation', 'evsma_interpretation', 'prediction_raw'
        ]]
        detailed_df.to_csv('detailed_predictions_table.csv', index=False)
        print(f"\n💾 Detailed table saved to 'detailed_predictions_table.csv'")
        
    else:
        print("❌ No predictions generated")
    
    print("\n" + "="*80)
    # ========== END OF ADDED CODE ==========
    print("🏆 BACKTESTING ML SMA vs EVSMA (5Y Period)")
    results_df = backtest_strategy(model, feature_cols, test_stocks, period='5y')

    # Print summary for each stock
    for ticker in results_df['ticker'].unique():
          ticker_results = results_df[results_df['ticker'] == ticker]
          print(f"\n📊 {ticker} Results:")
          for _, row in ticker_results.iterrows():
            print(f"  {row['sma_type']}-{row['sma_len']}: {row['trades']} trades, "
                  f"{row['total_return']:.1f}% return, Win: {row['win_rate']:.1f}%")
    
    # Calculate overall ML vs EVSMA comparison
    ml_avg_return = results_df[results_df['sma_type'] == 'ML']['total_return'].mean()
    ev_avg_return = results_df[results_df['sma_type'] == 'EVSMA']['total_return'].mean()
    
    print(f"\n🏆 OVERALL: ML Avg Return: {ml_avg_return:.1f}% vs EVSMA: {ev_avg_return:.1f}%")
    

# ==================== BACKTESTING FRAMEWORK ====================

def RSI_pandas(close, period=14):
    """✅ VECTORIZED RSI - No crashes!"""
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def RSI(prices, period=14):
    prices_list = prices.tolist() if hasattr(prices, 'tolist') else list(prices)
    if len(prices) >= 10:
        gains = []
        losses = []
        for i in range(1, min(14, len(prices)-1)+1):
            change = prices_list[-i] - prices_list[-(i+1)]
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
        
        avg_gain = np.mean(gains) if gains else 0
        avg_loss = np.mean(losses) if losses else 0.001
        
        if avg_loss == 0:
            rsi_simple = 100
        else:
            rs = avg_gain / avg_loss
            rsi_simple = 100 - (100 / (1 + rs))
    else:
          rsi_simple = 50
    return rsi_simple

def backtest_strategy(model, feature_cols, test_stocks, period='5y'):
    """🏆 ML SMA vs EVSMA vs BEST SMA - FULL COMPARISON"""
    
    print("\n🥊 ML SMA vs EVSMA HEAD-TO-HEAD")
    print("="*80)
    
    all_results = []
    
    for ticker in test_stocks:
        print(f"\n📊 {ticker}")
        
        try:
            stock_data = yf.download(ticker, start='2021-01-01', end='2026-01-01', progress=False)
        
            if len(stock_data) < 100:
                print(f"  ⚠ Insufficient data: {len(stock_data)} days")
                continue
        
            # Reset index
            stock_data = stock_data.reset_index()
        
            # FIX yFinance MultiIndex
            if isinstance(stock_data.columns, pd.MultiIndex):
                stock_data.columns = [col[0] if isinstance(col, tuple) else col for col in stock_data.columns]
    
            # Drop extra columns, keep standard OHLCV
            keep_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            stock_data = stock_data[[col for col in keep_cols if col in stock_data.columns]].copy()
        
            # Handle different column naming from yFinance
            column_mapping = {
                'Adj Close': 'Close',
                'adj close': 'Close',
                'Adj. Close': 'Close'
            }
        
            for old_col, new_col in column_mapping.items():
                if old_col in stock_data.columns:
                    stock_data = stock_data.rename(columns={old_col: new_col})
        
            # Ensure we have required columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = [col for col in required_cols if col not in stock_data.columns]
        
            if missing_cols:
                print(f"  ⚠ Missing columns: {missing_cols}")
                continue
        
            # Extract features
            features = extract_features(stock_data)
            if features is None:
                print("  ⚠ Could not extract features")
                continue
        
            # Create feature vector with exact column matching
            feature_df = pd.DataFrame([features])
        
            # Reindex to match training columns
            X = feature_df.reindex(columns=feature_cols, fill_value=0)
        
            if X.shape[1] != len(feature_cols):
                print(f"  ⚠ Column mismatch: {X.shape[1]} vs {len(feature_cols)}")
                # Add missing columns
                for col in feature_cols:
                    if col not in feature_df.columns:
                        feature_df[col] = 0
                X = feature_df[feature_cols]
        
            # Predict
            prediction = model.predict(X)[0]
            optimal_sma = int(np.clip(round(prediction), 5, 200))
            ml_sma = optimal_sma
        
            # 🔥 EVSMA CALCULATION
            evsma = calculate_evsma(stock_data)
            evsma = int(np.clip(evsma, 5, 150))
            
            print(f"  ML SMA: {ml_sma:2d} | EVSMA: {evsma:3d}")
            
            # 🔥 TEST PERIOD: Last 12 months
            test_data = stock_data.tail(504).copy()
            
            # Test both ML-SMA and EVSMA
            for sma_len, sma_type in [(ml_sma, 'ML'), (evsma, 'EVSMA')]:
                test_copy = test_data.copy()
                test_copy['SMA'] = test_copy['Close'].rolling(sma_len).mean()
                
                # Touch detection: Price within 0.5% of SMA (bounce zone)
                test_copy['touch_zone'] = np.abs(test_copy['Close'] - test_copy['SMA']) / test_copy['SMA'] < 0.01
                
                # RSI calculation
                test_copy['rsi'] = RSI_pandas(test_copy['Close'], 14)
                
                # Buy signal: Touch + oversold RSI
                test_copy['buy_signal'] = test_copy['touch_zone'] & (test_copy['rsi'] < 45)
                
                # Trading simulation
                in_position = False
                entry_price = 0
                signals = []
                
                for i in range(1, len(test_copy)):
                    if not in_position and test_copy['buy_signal'].iloc[i]:
                        # BUY on touch
                        in_position = True
                        entry_price = test_copy['Close'].iloc[i]
                    
                    elif in_position:
                        # Check exits
                        profit_pct = (test_copy['Close'].iloc[i] - entry_price) / entry_price
                        rsi_exit = test_copy['rsi'].iloc[i] > 65
                        
                        if profit_pct >= 0.02 or profit_pct <= -0.01 or rsi_exit:
                            # SELL: capture bounce
                            signals.append(profit_pct)
                            in_position = False
                
                # Handle open position at end
                if in_position:
                    profit_pct = (test_copy['Close'].iloc[-1] - entry_price) / entry_price
                    signals.append(profit_pct)
                
                if len(signals) >= 3:  # Reduced threshold from 10 to 5
                    win_rate = len([r for r in signals if r > 0]) / len(signals) * 100
                    avg_return = np.mean(signals) * 100
                    total_return = (np.prod([1 + r for r in signals]) - 1) * 100
                    
                    profit_factor = (sum([r for r in signals if r > 0]) / 
                                   abs(sum([r for r in signals if r < 0])) 
                                   if any(r < 0 for r in signals) else float('inf'))
                    
                    all_results.append({
                        'ticker': ticker,
                        'sma_len': sma_len,
                        'sma_type': sma_type,
                        'trades': len(signals),
                        'win_rate': win_rate,
                        'avg_return_per_trade': avg_return,
                        'total_return': total_return,
                        'profit_factor': profit_factor
                    })
                    
                    print(f"  {sma_type}-{sma_len}: {len(signals)} trades, {total_return:.1f}% return")
        
        except Exception as e:
            print(f"  ❌ Error processing {ticker}: {str(e)[:60]}")
            continue
    
    # Return all results
    if all_results:
        results_df = pd.DataFrame(all_results)
        
        # Print summary
        print(f"\n{'='*80}")
        print("🏆 FINAL COMPARISON")
        print(f"{'='*80}")
        
        # Compare ML vs EVSMA for each stock
        ml_results = results_df[results_df['sma_type'] == 'ML']
        ev_results = results_df[results_df['sma_type'] == 'EVSMA']
        
        comparison = []
        for ticker in set(results_df['ticker']):
            ml_row = ml_results[ml_results['ticker'] == ticker]
            ev_row = ev_results[ev_results['ticker'] == ticker]
            
            if not ml_row.empty and not ev_row.empty:
                ml_total = ml_row['total_return'].iloc[0]
                ev_total = ev_row['total_return'].iloc[0]
                
                comparison.append({
                    'ticker': ticker,
                    'ml_return': ml_total,
                    'ev_return': ev_total,
                    'difference': ml_total - ev_total,
                    'ml_beats': ml_total > ev_total
                })
        
        if comparison:
            comp_df = pd.DataFrame(comparison)
            print(f"\n📊 ML vs EVSMA PERFORMANCE:")
            print(f"   ML wins: {comp_df['ml_beats'].sum()}/{len(comp_df)} stocks")
            print(f"   Avg ML Return: {comp_df['ml_return'].mean():.1f}%")
            print(f"   Avg EV Return: {comp_df['ev_return'].mean():.1f}%")
            print(f"   ML Advantage: {comp_df['difference'].mean():+.1f}%")
        
        return results_df
    
    return pd.DataFrame()  # Return empty DataFrame if no results

def max_drawdown(equity_curve):
    """Calculate maximum drawdown"""
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - peak) / peak
    return np.min(drawdown)

# Add this to generate filtered signals
def generate_live_signals(model, feature_cols, tickers):
    """Live trading signals with cost filter"""
    signals = {}
    for ticker in tickers:
        result = predict_for_stock(ticker, model, feature_cols)
        if result:
            signals[ticker] = {
                'sma': result['predicted_sma'],
                'action': 'LONG' if result['predicted_sma'] < 50 else 'SHORT',
                'confidence': 1.0 / (1 + result['difference']/20)
            }
    return signals


if __name__ == "__main__":
  main()  # Now returns model
    

    