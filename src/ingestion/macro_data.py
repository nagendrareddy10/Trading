import pandas as pd
import requests
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MacroDataFetcher:
    """
    Fetches broad macroeconomic indicators using the Federal Reserve Economic Data (FRED) API.
    A free FRED API key is required and highly recommended for macro data.
    """
    FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"

    def __init__(self, api_key=None):
        self.api_key = api_key
        # Commonly used FRED Series IDs affecting commodities
        self.series_mappings = {
            'us_dollar_index': 'DTWEXBGS', # Nominal Broad U.S. Dollar Index
            'interest_rate': 'FEDFUNDS',   # Federal Funds Effective Rate
            'inflation_cpi': 'CPIAUCSL',   # Consumer Price Index for All Urban Consumers
        }

    def fetch_series(self, indicator_name, start_date=None):
        """
        Fetch historical data for a specific macroeconomic indicator.
        """
        if not self.api_key:
            logging.warning("No FRED API key provided. Cannot fetch macro data.")
            return None

        series_id = self.series_mappings.get(indicator_name.lower())
        if not series_id:
            logging.error(f"Indicator '{indicator_name}' not supported. Supported: {list(self.series_mappings.keys())}")
            return None

        if not start_date:
            # Default to 1 year ago
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')

        params = {
            'series_id': series_id,
            'api_key': self.api_key,
            'file_type': 'json',
            'observation_start': start_date
        }

        try:
            response = requests.get(self.FRED_API_URL, params=params)
            response.raise_for_status()
            data = response.json()
            
            observations = data.get('observations', [])
            if not observations:
                return pd.DataFrame()

            # Convert to Pandas DataFrame
            df = pd.DataFrame(observations)
            df['date'] = pd.to_datetime(df['date'])
            df['value'] = pd.to_numeric(df['value'], errors='coerce')
            df.set_index('date', inplace=True)
            return df[['value']]

        except Exception as e:
            logging.error(f"Error fetching data from FRED: {e}")
            return None

if __name__ == "__main__":
    fetcher = MacroDataFetcher(api_key="your_fred_api_key_here")  # Requires actual key to work
    # data = fetcher.fetch_series("interest_rate")
    # if data is not None:
    #    print(data.tail())
