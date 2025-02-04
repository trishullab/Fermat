from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any
import os
import anthropic
from pathlib import Path

@dataclass
class LLMResponse:
    """Response from an LLM."""
    text: str
    metadata: Dict[str, Any]  # Additional info like token usage, model used, etc.

class LLMCaller(ABC):
    """Abstract base class for LLM interactions."""
    
    @abstractmethod
    def call(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Make a call to the LLM.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional model-specific parameters
            
        Returns:
            LLMResponse containing the response and metadata
        """
        pass

class ClaudeCaller(LLMCaller):
    """Implementation for Claude models."""
    
    def __init__(self, model_name: str = "claude-3-sonnet-20240229"):
        self.model_name = model_name
        
        # Load API key from secrets
        secrets_path = Path(__file__).parent.parent.parent / "secrets" / "api_keys.py"
        if not secrets_path.exists():
            raise FileNotFoundError(
                f"API keys file not found at {secrets_path}. "
                "Please create this file with ANTHROPIC_API_KEY."
            )
            
        # This will be imported from the secrets file
        self.client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY")  # TODO: Replace with actual key from secrets
        )

    def call(self, prompt: str, **kwargs) -> LLMResponse:
        """Make a call to Claude."""
        try:
            message = self.client.messages.create(
                model=self.model_name,
                max_tokens=kwargs.get("max_tokens", 4096),
                temperature=kwargs.get("temperature", 0.7),
                messages=[{"role": "user", "content": prompt}]
            )
            
            return LLMResponse(
                text=message.content[0].text,
                metadata={
                    "model": self.model_name,
                    "usage": message.usage
                }
            )
        except Exception as e:
            raise Exception(f"Error calling Claude: {str(e)}")