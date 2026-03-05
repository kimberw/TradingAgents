#!/usr/bin/env python3
"""Test script for Anthropic client configuration."""

import logging
import os
from dotenv import load_dotenv
from tradingagents.llm_clients import create_llm_client

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('test_anthropic.log')
    ]
)

logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

logger.info("=" * 80)
logger.info("Testing Anthropic Client Configuration")
logger.info("=" * 80)

# Test 1: Create client without base_url
logger.info("\n--- Test 1: Create client without base_url (uses hardcoded config) ---")
try:
    client = create_llm_client(
        provider="anthropic",
        model="claude-sonnet-4-5",
    )
    logger.info(f"Client created: {client}")
    logger.info(f"Client model: {client.model}")
    logger.info(f"Client base_url: {client.base_url}")

    llm = client.get_llm()
    logger.info(f"LLM instance created successfully: {type(llm)}")
    logger.info(f"LLM model name: {llm.model_name}")
except Exception as e:
    logger.error(f"Failed to create client or LLM: {e}", exc_info=True)

# Test 2: Create client with custom base_url
logger.info("\n--- Test 2: Create client with custom base_url ---")
try:
    client2 = create_llm_client(
        provider="anthropic",
        model="claude-sonnet-4-5",
        base_url="http://127.0.0.1:15721"
    )
    logger.info(f"Client created: {client2}")
    logger.info(f"Client base_url: {client2.base_url}")

    llm2 = client2.get_llm()
    logger.info(f"LLM instance created successfully: {type(llm2)}")
except Exception as e:
    logger.error(f"Failed to create client or LLM: {e}", exc_info=True)

# Test 3: Try a simple invoke
logger.info("\n--- Test 3: Try a simple LLM invoke ---")
try:
    from langchain_core.messages import HumanMessage

    client3 = create_llm_client(
        provider="anthropic",
        model="claude-sonnet-4-5",
    )
    llm3 = client3.get_llm()

    logger.info("Sending test message to LLM...")
    response = llm3.invoke([HumanMessage(content="Say 'Hello, World!' in one word.")])
    logger.info(f"Response received: {response}")
    logger.info(f"Response content: {response.content}")
except Exception as e:
    logger.error(f"Failed to invoke LLM: {e}", exc_info=True)

logger.info("\n" + "=" * 80)
logger.info("Test completed. Check anthropic_client.log and test_anthropic.log for details.")
logger.info("=" * 80)
