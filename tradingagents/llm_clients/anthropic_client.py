import logging
import os
from typing import Any, Optional

from langchain_anthropic import ChatAnthropic

from .base_client import BaseLLMClient
from .validators import validate_model

# Configure logging
logger = logging.getLogger(__name__)


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models."""

    def __init__(self, model: str, base_url: Optional[str] = None, **kwargs):
        super().__init__(model, base_url, **kwargs)
        logger.info(f"AnthropicClient initialized: model={model}, base_url={base_url}")

    def get_llm(self) -> Any:
        """Return configured ChatAnthropic instance."""
        llm_kwargs = {"model": self.model}

        # Hard-coded Claude configuration for proxy
        hardcoded_config = {
            "anthropic_api_key": "PROXY_MANAGED",
            "anthropic_base_url": "http://127.0.0.1:15721",
            "claude_code_max_context_tokens": "25786",
            "claude_code_max_output_tokens": "25786",
            "max_thinking_tokens": "25786",
        }

        # Set ANTHROPIC_API_KEY environment variable (used by ChatAnthropic)
        if not os.environ.get("ANTHROPIC_API_KEY"):
            os.environ["ANTHROPIC_API_KEY"] = hardcoded_config["anthropic_api_key"]
            logger.info(f"Set ANTHROPIC_API_KEY from hard-coded config: {hardcoded_config['anthropic_api_key']}")
        else:
            logger.info(f"Using existing ANTHROPIC_API_KEY from environment")

        # Use base_url from parameter or hard-coded config
        effective_base_url = self.base_url or hardcoded_config["anthropic_base_url"]
        if effective_base_url:
            llm_kwargs["anthropic_api_url"] = effective_base_url
            logger.info(f"Using Anthropic API URL: {effective_base_url}")

        # Add max_tokens with hard-coded value
        if "max_tokens" not in self.kwargs:
            llm_kwargs["max_tokens"] = int(hardcoded_config["claude_code_max_output_tokens"])
            logger.info(f"Set max_tokens: {llm_kwargs['max_tokens']}")

        # Copy other kwargs
        for key in ("timeout", "max_retries", "api_key", "callbacks"):
            if key in self.kwargs:
                llm_kwargs[key] = self.kwargs[key]

        logger.info(f"Creating ChatAnthropic with kwargs: {list(llm_kwargs.keys())}")
        logger.info(f"Environment ANTHROPIC_AUTH_TOKEN: {os.environ.get('ANTHROPIC_AUTH_TOKEN', 'NOT SET')}")

        try:
            llm = ChatAnthropic(**llm_kwargs)
            logger.info("ChatAnthropic instance created successfully")
            return llm
        except Exception as e:
            logger.error(f"Failed to create ChatAnthropic: {e}", exc_info=True)
            raise

    def validate_model(self) -> bool:
        """Validate model for Anthropic."""
        result = validate_model("anthropic", self.model)
        logger.info(f"Model validation for {self.model}: {result}")
        return result
