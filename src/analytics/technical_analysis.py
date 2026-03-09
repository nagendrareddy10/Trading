import pandas as pd
import ta
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TechnicalAnalyzer:
    """
    Computes technical indicators from OHLCV market data using the `ta` library.
    Generates structured summaries to feed the LLM agent.
    """
    def __init__(self):
        pass

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates standard trend, momentum, and volatility indicators.
        :param df: pandas DataFrame with Open, High, Low, Close, Volume columns
        """
        if df is None or df.empty or 'Close' not in df.columns:
            logging.error("Invalid dataframe provided to TechnicalAnalyzer.")
            return df
            
        logging.info("Computing technical indicators (RSI, MACD, Bollinger Bands, SMA)")
        
        # Make a copy to avoid SettingWithCopyWarning
        df = df.copy()

        # Flatten yfinance multi-index columns if present (ta requires 1D Series)
        close_series = df['Close'].squeeze()

        # 1. Momentum: Relative Strength Index (RSI)
        df['RSI'] = ta.momentum.RSIIndicator(close=close_series, window=14).rsi()

        # 2. Trend: MACD
        macd = ta.trend.MACD(close=close_series)
        df['MACD'] = macd.macd()
        df['MACD_Signal'] = macd.macd_signal()
        df['MACD_Diff'] = macd.macd_diff()

        # 3. Volatility: Bollinger Bands
        bollinger = ta.volatility.BollingerBands(close=close_series, window=20, window_dev=2)
        df['BB_High'] = bollinger.bollinger_hband()
        df['BB_Low'] = bollinger.bollinger_lband()
        df['BB_Width'] = bollinger.bollinger_wband()

        # 4. Trend: Simple Moving Averages (SMA)
        df['SMA_20'] = ta.trend.SMAIndicator(close=close_series, window=20).sma_indicator()
        df['SMA_50'] = ta.trend.SMAIndicator(close=close_series, window=50).sma_indicator()
        
        return df

    def generate_summary(self, df: pd.DataFrame) -> str:
        """
        Generates a text summary of the *latest* technical indicators for the LLM.
        """
        if df is None or df.empty:
            return "No valid market data available for technical analysis."
            
        latest = df.iloc[-1]
        
        try:
            rsi = float(latest.get('RSI', 50))
            macd_diff = float(latest.get('MACD_Diff', 0))
            
            # yfinance Close might be a Series if multi-index
            close_val = latest.get('Close', 0)
            close_price = float(close_val.item() if isinstance(close_val, pd.Series) else close_val)
            
            sma_20 = float(latest.get('SMA_20', close_price))
            sma_50 = float(latest.get('SMA_50', close_price))
            bb_low = float(latest.get('BB_Low', close_price))
            bb_high = float(latest.get('BB_High', close_price))
            
            # Formulate text
            summary = (
                f"Current Price: {close_price:.2f}\n"
                f"RSI (14-day): {rsi:.2f} "
                f"({ 'Oversold' if rsi < 30 else 'Overbought' if rsi > 70 else 'Neutral' })\n"
                f"MACD Histogram: {macd_diff:.3f} "
                f"({ 'Bullish Momentum' if macd_diff > 0 else 'Bearish Momentum' })\n"
                f"Moving Averages: SMA20={sma_20:.2f}, SMA50={sma_50:.2f}. "
                f"Price is {'above' if close_price > sma_20 else 'below'} the 20-day SMA.\n"
                f"Bollinger Bands: Lower={bb_low:.2f}, Upper={bb_high:.2f}. "
                f"Price is near the {'upper' if close_price > (bb_high - bb_low)*0.8 + bb_low else 'lower' if close_price < (bb_high-bb_low)*0.2 + bb_low else 'middle'} band.\n"
            )
            return summary
        except Exception as e:
            logging.error(f"Error generating technical summary: {e}")
            return f"Failed to parse technical indicators: {e}"

if __name__ == "__main__":
    from ingestion.market_data import MarketDataFetcher
    fetcher = MarketDataFetcher()
    data = fetcher.fetch_historical_data("gold", period="3mo")
    
    if data is not None:
        analyzer = TechnicalAnalyzer()
        df_indicators = analyzer.compute_indicators(data)
        summary = analyzer.generate_summary(df_indicators)
        print("\n--- Technical Summary ---")
        print(summary)
