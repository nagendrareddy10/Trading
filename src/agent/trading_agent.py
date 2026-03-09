import os
import json
import logging
from typing import Dict, Any

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.llms import Ollama
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PredictionOutput(BaseModel):
    prediction: str = Field(description="One of: 'Strong Buy', 'Buy', 'Hold', 'Sell', 'Strong Sell'")
    timeframe: str = Field(description="The timeframe for the prediction, e.g., 'next 2 days'")
    confidence: float = Field(description="A confidence score between 0.0 and 1.0")
    reasoning: str = Field(description="A detailed explanation citing technical indicators, news, and historical analogs")

class TradingAgent:
    """
    The core LLM Reasoning Agent. It takes in structured technical, fundamental, and 
    historical data, then synthesizes a trading recommendation based on a requested timeframe.
    """
    def __init__(self, model_provider="gemini", model_name="gemini-3.1-pro-preview", temperature=0.1, api_key=None):
        """
        Initializes the agent with either Gemini (default) or an open-source Ollama model.
        """
        self.model_provider = model_provider
        self.model_name = model_name
        self.temperature = temperature
        self.api_key = api_key
        
        logging.info(f"Initializing TradingAgent with provider: {self.model_provider}, model: {self.model_name}")
        self.llm = self._initialize_llm()
        self.parser = JsonOutputParser(pydantic_object=PredictionOutput)
        self.prompt = self._build_prompt()

    def _initialize_llm(self):
        if self.model_provider.lower() == "gemini":
            if self.api_key:
                os.environ["GOOGLE_API_KEY"] = self.api_key
            elif "GOOGLE_API_KEY" not in os.environ:
                logging.warning("GOOGLE_API_KEY not found in environment. Please provide it via --api-key or export GOOGLE_API_KEY=...")

            gemini_model = "models/gemini-3.1-pro-preview" if "3.1-pro-preview" in self.model_name else self.model_name
            return ChatGoogleGenerativeAI(
                model=gemini_model,
                temperature=self.temperature
            )
        elif self.model_provider.lower() == "ollama":
            # Locally hosted open-source models
            return Ollama(
                model=self.model_name,
                temperature=self.temperature
            )
        else:
            raise ValueError(f"Unsupported model provider: {self.model_provider}. Choose 'gemini' or 'ollama'.")

    def _build_prompt(self):
        template = """
You are an elite, highly accurate AI Commodity Trading Agent.
You are tasked with providing a trading prediction for `{commodity}` over the timeframe of `{timeframe}`.

You must synthesize the following incoming data strictly objectively. Do not hallucinate.

### 1. Current Technical Indicators
{technical_data}

### 2. Recent Fundamental & Geopolitical News
{news_data}

### 3. Macroeconomic Factors
{macro_data}

### 4. Historical Context & Analogs
(How the market reacted to similar situations previously)
{historical_analogs}

Based on the synthesis of technical momentum, news sentiment, macro trends, and historical analogs, 
produce a clear, definitive trading signal and detailed rationale.

{format_instructions}
"""
        return PromptTemplate(
            template=template,
            input_variables=["commodity", "timeframe", "technical_data", "news_data", "macro_data", "historical_analogs"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()},
        )

    def generate_prediction(
        self, 
        commodity: str, 
        timeframe: str, 
        technical_data: str, 
        news_data: str, 
        macro_data: str, 
        historical_analogs: str
    ) -> Dict[str, Any]:
        """
        Executes the agent reasoning pipeline and returns a structured JSON prediction.
        """
        chain = self.prompt | self.llm | self.parser
        
        logging.info(f"Invoking {self.model_name} to generate {timeframe} prediction for {commodity}...")
        try:
            result = chain.invoke({
                "commodity": commodity,
                "timeframe": timeframe,
                "technical_data": technical_data or "No recent technical data available.",
                "news_data": news_data or "No recent news available.",
                "macro_data": macro_data or "No recent macroeconomic changes.",
                "historical_analogs": historical_analogs or "No similar historical analogs found in memory."
            })
            return result
        except Exception as e:
            logging.error(f"Error generating prediction: {e}")
            return {"error": str(e)}

if __name__ == "__main__":
    # Test initialization (Requires export GOOGLE_API_KEY=xxx if testing gemini)
    print("Agent script defined successfully.")
