import os
import logging
import chromadb
from chromadb.utils import embedding_functions

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ContextEngine:
    """
    Manages the local ChromaDB vector database to store and retrieve past market events and reactions.
    """
    def __init__(self, db_path="./chroma_db", collection_name="historical_market_events"):
        # Initialize persistent local ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        
        # We use a lightweight open-source embedding model from HuggingFace
        # all-MiniLM-L6-v2 is fast and effective for semantic search
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        
        # Get or create the collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name, 
            embedding_function=self.ef
        )
        
        logging.info(f"ContextEngine initialized. Found {self.collection.count()} events in memory.")

    def add_event(self, event_id, text_description, metadata):
        """
        Adds a single historical event to the database.
        :param event_id: Unique string ID (e.g. "news_2020-03-09_oil_crash")
        :param text_description: Text context (e.g., "OPEC fails to reach agreement, Russia increases oil production...")
        :param metadata: Dictionary of structured data (e.g. {'commodity': 'crude_oil', 'price_change_30d': -42.5})
        """
        self.collection.add(
            documents=[text_description],
            metadatas=[metadata],
            ids=[event_id]
        )
        logging.info(f"Added event {event_id} to Memory DB.")

    def get_similar_events(self, query_text, commodity_filter=None, n_results=3):
        """
        Queries the DB for historical events similar to the current situation.
        :param query_text: Current news/situation to match against (e.g. "Middle East tension escalating rapidly")
        :param commodity_filter: (Optional) restrict analogs to a specific commodity
        """
        where_clause = None
        if commodity_filter:
            where_clause = {"commodity": commodity_filter}
            
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where_clause
        )
        return results

if __name__ == "__main__":
    engine = ContextEngine()
    # Test adding a dummy event
    engine.add_event(
        event_id="test_event_1", 
        text_description="A major drought in the midwest reduces expected corn yields by 15%.",
        metadata={"commodity": "corn", "price_impact_14d": "+8.2%"}
    )
    
    # Test query
    print("Testing Vector DB Query:")
    res = engine.get_similar_events("Dry weather expected across agricultural states.", commodity_filter="corn", n_results=1)
    if res['documents'][0]:
        print(f"Matched Historical Event: {res['documents'][0][0]}")
        print(f"Historical Metadata: {res['metadatas'][0][0]}")
