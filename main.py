import argparse
import logging
import json

from ingestion.market_data import MarketDataFetcher
from ingestion.news_data import NewsFetcher
from memory.context_engine import ContextEngine
from memory.geopolitics import GeopoliticalTracker
from analytics.technical_analysis import TechnicalAnalyzer
from agent.trading_agent import TradingAgent

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    parser = argparse.ArgumentParser(description="AI Commodity Trading Agent (Open Source)")
    parser.add_argument("--commodity", type=str, required=True, help="Commodity to predict (e.g. 'gold', 'crude_oil', 'wheat')")
    parser.add_argument("--timeframe", type=str, default="next 2 days", help="Prediction timeframe (e.g. 'intraday', 'next week')")
    parser.add_argument("--model-provider", type=str, default="gemini", choices=["gemini", "ollama"], help="Which LLM provider to use")
    parser.add_argument("--model-name", type=str, default="gemini-3.1-pro-preview", help="Model name (e.g., 'gemini-3.1-pro-preview', 'llama3')")
    parser.add_argument("--api-key", type=str, default=None, help="API key for the model provider (can also be set via GOOGLE_API_KEY env var)")
    parser.add_argument("--update-memory", action="store_true", help="Fetch latest news and embed into Vector DB before predicting")
    
    args = parser.parse_args()

    # Initialize Services
    market_fetcher = MarketDataFetcher()
    tech_analyzer = TechnicalAnalyzer()
    context_engine = ContextEngine()
    news_fetcher = NewsFetcher()
    agent = TradingAgent(model_provider=args.model_provider, model_name=args.model_name, api_key=args.api_key)

    # 1. Update Geopolitical Memory (Optional but Recommended)
    if args.update_memory:
        tracker = GeopoliticalTracker()
        tracker.update_memory_with_latest_news(args.commodity)

    # 2. Fetch Market Data & Technicals
    logging.info(f"Gathering market data for {args.commodity}...")
    df_market = market_fetcher.fetch_historical_data(args.commodity, period="3mo")
    
    technical_summary = ""
    if df_market is not None and not df_market.empty:
        df_ind = tech_analyzer.compute_indicators(df_market)
        technical_summary = tech_analyzer.generate_summary(df_ind)
    else:
        logging.warning("Proceeding without technical data (API limit or invalid commodity).")

    # 3. Fetch immediate live news
    logging.info("Gathering real-time news...")
    recent_news_raw = news_fetcher.fetch_market_news(f"{args.commodity} price forecast", max_results=3)
    recent_news = "\n".join([f"- {n['title']}: {n['snippet']}" for n in recent_news_raw])

    # 4. Fetch Similar Historical Analogs from ChromaDB Memory
    logging.info("Retrieving historical analogs from Memory...")
    # Base the query on the most recent news
    analog_query = recent_news_raw[0]['title'] if recent_news_raw else f"Recent volatility in {args.commodity}"
    db_results = context_engine.get_similar_events(analog_query, commodity_filter=args.commodity, n_results=2)
    
    historical_analogs = ""
    if db_results and db_results['documents'] and db_results['documents'][0]:
        historical_analogs = "\n".join(db_results['documents'][0])

    # 5. Execute Agent Prediction
    logging.info("==== EXECUTING PREDICTION ENGINE ====")
    result = agent.generate_prediction(
        commodity=args.commodity,
        timeframe=args.timeframe,
        technical_data=technical_summary,
        news_data=recent_news,
        macro_data="Federal Reserve left interest rates unchanged.", # Mock macro data for default execution
        historical_analogs=historical_analogs
    )

    print("\n" + "="*50)
    print(f"[{args.commodity.upper()}] PREDICTION REPORT ({args.timeframe})")
    print("="*50)
    print(json.dumps(result, indent=2))
    print("="*50)

if __name__ == "__main__":
    main()
