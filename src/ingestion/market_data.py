import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MarketDataFetcher:
    """
    Fetches historical and real-time (15 min delayed for free tier) market data 
    for specified commodities using yfinance.
    """
    def __init__(self):
        # Common commodity ticker mappings in yfinance
        self.commodity_tickers = {
            'gold': 'GC=F',
            'crude_oil': 'CL=F',
            'brent_crude': 'BZ=F',
            'natural_gas': 'NG=F',
            'wheat': 'ZW=F',
            'corn': 'ZC=F',
            'soybeans': 'ZS=F',
            'copper': 'HG=F',
            'silver': 'SI=F'
        }

    def fetch_historical_data(self, commodity_name, period="1y", interval="1d"):
        """
        Fetch historical OHLCV data.
        :param commodity_name: Name of commodity (e.g. 'gold')
        :param period: Data period (e.g., '1mo', '1y', 'max')
        :param interval: Data interval (e.g., '1d', '1wk', '1mo')
        :return: pandas DataFrame containing market data
        """
        ticker = self._get_ticker(commodity_name)
        if not ticker: return None
        
        logging.info(f"Fetching {period} historical data for {commodity_name} (Ticker: {ticker})")
        data = yf.download(ticker, period=period, interval=interval)
        return data

    def fetch_intraday_data(self, commodity_name, days=5):
        """
        Fetch intraday (e.g., 15m or 1h) data for short-term prediction.
        :param days: Number of days to fetch (yfinance limit for intraday is usually 60 days)
        """
        ticker = self._get_ticker(commodity_name)
        if not ticker: return None
        
        logging.info(f"Fetching intraday data for {commodity_name} (Ticker: {ticker})")
        # Fetching 1h interval for the past 5 days
        data = yf.download(ticker, period=f"{days}d", interval="1h")
        return data

    def _get_ticker(self, name):
        name = name.lower().replace(" ", "_")
        if name in self.commodity_tickers:
            return self.commodity_tickers[name]
        else:
            logging.error(f"Commodity '{name}' not found in supported mappings.")
            return None

if __name__ == "__main__":
    fetcher = MarketDataFetcher()
    gold_data = fetcher.fetch_historical_data("gold", period="1mo")
    if gold_data is not None:
        print(gold_data.tail())
