import logging
from datetime import datetime
from ingestion.news_data import NewsFetcher
from memory.context_engine import ContextEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class GeopoliticalTracker:
    """
    Combines the NewsFetcher and ContextEngine to actively track geopolitical/macro 
    events and log them into the historical memory database.
    """
    def __init__(self):
        self.news_fetcher = NewsFetcher()
        self.context_engine = ContextEngine()

    def update_memory_with_latest_news(self, commodity_name, query_additional=""):
        """
        Fetches the latest news for a commodity, formats it, and stores it in ChromaDB memory.
        """
        search_query = f"{commodity_name} {query_additional} market news"
        logging.info(f"Updating memory with latest news for: {search_query}")
        
        articles = self.news_fetcher.fetch_market_news(search_query, max_results=5, time_range='d')
        
        records_added = 0
        for article in articles:
            # Generate a simple unique ID
            event_id = f"news_{datetime.now().strftime('%Y%m%d')}_{hash(article['title'])}"
            
            # Formulate the context description from Title + Snippet
            text_context = f"Title: {article['title']}\nSummary: {article['snippet']}"
            
            metadata = {
                "commodity": commodity_name.lower(),
                "source": article.get("source", "unknown"),
                "date_published": article.get("date", ""),
                "url": article.get("url", "")
            }
            
            # Store in Vector DB
            try:
                self.context_engine.add_event(
                    event_id=event_id,
                    text_description=text_context,
                    metadata=metadata
                )
                records_added += 1
            except Exception as e:
                logging.error(f"Failed to add event to DB: {e}")
                
        logging.info(f"Successfully added {records_added} new context records to memory.")
        return records_added


if __name__ == "__main__":
    tracker = GeopoliticalTracker()
    tracker.update_memory_with_latest_news("crude oil", "geopolitics middle east")
