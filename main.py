import logging
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

from dotenv import load_dotenv

# Configure logging for debugging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('anthropic_client.log')
    ]
)

# Enable debug logging for anthropic client specifically
logging.getLogger('tradingagents.llm_clients.anthropic_client').setLevel(logging.DEBUG)

# Load environment variables from .env file
load_dotenv()

# Create a custom config
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "anthropic"  # Use Anthropic as LLM provider
config["backend_url"] = "http://127.0.0.1:15721"  # Use proxy for Anthropic
config["deep_think_llm"] = "claude-sonnet-4-5"  # Deep thinking model
config["quick_think_llm"] = "claude-haiku-4-5"  # Quick thinking model
config["max_debate_rounds"] = 1  # Reduce debate rounds for testing

# Configure data vendors (default uses yfinance, no extra API keys needed)
config["data_vendors"] = {
    "core_stock_apis": "yfinance",           # Options: alpha_vantage, yfinance
    "technical_indicators": "yfinance",      # Options: alpha_vantage, yfinance
    "fundamental_data": "yfinance",          # Options: alpha_vantage, yfinance
    "news_data": "yfinance",                 # Options: alpha_vantage, yfinance
}

# Initialize with custom config
ta = TradingAgentsGraph(debug=True, config=config)

# forward propagate
_, decision = ta.propagate("NVDA", "2024-05-10")
print(decision)

# Memorize mistakes and reflect
# ta.reflect_and_remember(1000) # parameter is the position returns
