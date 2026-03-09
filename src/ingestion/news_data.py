from duckduckgo_search import DDGS
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class NewsFetcher:
    """
    Fetches real-time financial news and geopolitical events using the DuckDuckGo Search API.
    This does not require an API key and is completely open-source.
    """
    def __init__(self):
        self.ddgs = DDGS()

    def fetch_market_news(self, query, max_results=10, time_range='d'):
        """
        Fetch recent news items for a specific query.
        :param query: Search query (e.g., 'crude oil market news')
        :param max_results: Maximum number of articles to return
        :param time_range: Time restriction ('d' for day, 'w' for week, 'm' for month)
        :return: List of dictionaries containing title, body, and URL
        """
        logging.info(f"Fetching up to {max_results} news articles for query: '{query}'")
        
        results = []
        try:
            # timelimit='d' gets the latest news from past day
            search_results = self.ddgs.news(query, max_results=max_results, timelimit=time_range)
            for res in search_results:
                results.append({
                    "title": res.get("title", ""),
                    "snippet": res.get("body", ""),
                    "date": res.get("date", ""),
                    "url": res.get("url", ""),
                    "source": res.get("source", "")
                })
        except Exception as e:
            logging.error(f"Error fetching news for {query}: {e}")
            
        return results

    def fetch_geopolitical_events(self, max_results=10):
        """
        Fetches general global macroeconomic and geopolitical news that might affect markets.
        """
        return self.fetch_market_news("global economy geopolitical trade war sanctions", max_results=max_results)

if __name__ == "__main__":
    fetcher = NewsFetcher()
    print("Fetching Gold News:")
    news = fetcher.fetch_market_news("gold shortage prices")
    for n in news[:3]:
        print(f"[{n['date']}] {n['title']}\n  {n['url']}\n")
