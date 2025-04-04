import os
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from omegaconf import DictConfig
import logging
import asyncio
import time

@dataclass
class Message:
    role: str
    content: str

class Conversation:
    def __init__(self):
        self.messages: List[Message] = []
    
    def add_message(self, role: str, content: str):
        self.messages.append(Message(role=role, content=content))
    
    def get_messages(self) -> List[Message]:
        return self.messages
    
    def clear(self):
        self.messages = []

class LLMCaller:
    def __init__(self, model_config: Optional[DictConfig] = None, secrets_dir: str = "secrets", logger=None):
        self.logger = logger or logging.getLogger(__name__)
        # Get the directory containing this file
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        # Go up one level to project root
        project_root = os.path.dirname(current_file_dir)
        # Use project root for secrets directory
        self.secrets_dir = os.path.join(os.path.dirname(project_root), secrets_dir)
        self.model_config = model_config
        
        # Initialize API keys from secrets directory
        self._init_api_keys()
        
        # Initialize conversations
        self.conversations: Dict[str, Conversation] = {}
    
    def _init_api_keys(self):
        """Initialize OpenAI API key from secrets directory"""
        try:
            with open(os.path.join(self.secrets_dir, "openai.key")) as f:
                self.openai_key = f.read().strip()
        except FileNotFoundError as e:
            if self.logger:
                self.logger.error(f"API key file not found: {e}")
                self.logger.info(f"Please add your OpenAI API key to: {os.path.join(self.secrets_dir, 'openai.key')}")
            raise ValueError(f"Missing OpenAI API key file (expected at {os.path.join(self.secrets_dir, 'openai.key')})")
    
    def get_or_create_conversation(self, conversation_id: str) -> Conversation:
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = Conversation()
        return self.conversations[conversation_id]
    
    async def call_openai(
        self,
        conversation_id: str,
        prompt: str,
        model: str = "gpt-4-turbo-preview",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Call OpenAI API with conversation history"""
        try:
            from openai import AsyncOpenAI
            
            # Create client instance
            client = AsyncOpenAI(api_key=self.openai_key)
            
            conv = self.get_or_create_conversation(conversation_id)
            conv.add_message("user", prompt)
            
            messages = [{"role": msg.role, "content": msg.content} for msg in conv.get_messages()]
            
            # Add system message if provided
            if system_prompt is not None:
                if self.logger:
                    self.logger.info(f"Using system prompt for {conversation_id}")
                # Insert system message at the beginning
                messages.insert(0, {"role": "system", "content": system_prompt})
            
            # Prepare API parameters
            api_params = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                **kwargs
            }
            
            # Add max_tokens if provided
            if max_tokens is not None:
                api_params["max_tokens"] = max_tokens
            
            response = await client.chat.completions.create(**api_params)
            
            conv.add_message("assistant", response.choices[0].message.content)
            if self.logger:
                self.logger.info(f"Successfully called OpenAI API with model {model}")
            
            return response
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error calling OpenAI API: {e}")
            raise

    async def call_model(
        self,
        conversation_id: str,
        prompt: str,
        model: str = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Generic method to call OpenAI model"""
        # Use model from config if not provided
        if model is None and hasattr(self, "model_config") and hasattr(self.model_config, "name"):
            model = self.model_config.name
        
        # Use system_prompt from config if not provided
        if system_prompt is None and hasattr(self, "model_config") and hasattr(self.model_config, "system_prompt"):
            system_prompt = self.model_config.system_prompt
        
        # Use max_tokens from config if not provided
        if max_tokens is None and hasattr(self, "model_config") and hasattr(self.model_config, "max_tokens"):
            max_tokens = self.model_config.max_tokens
        
        # Call OpenAI
        response = await self.call_openai(
            conversation_id=conversation_id,
            prompt=prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            **kwargs
        )
        
        return response

async def test_llm_api():
    """Test the LLM API to ensure it's working correctly"""
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("llm_api_test")
    
    try:
        # Initialize LLMCaller
        logger.info("Initializing LLM caller...")
        caller = LLMCaller(logger=logger)
        
        # Create a simple test prompt
        test_prompt = "Respond with a very brief greeting, just 2-3 words."
        
        # Call the OpenAI API
        logger.info("Testing API connection with a simple prompt...")
        start_time = time.time()
        
        response = await caller.call_model(
            conversation_id="api_test",
            prompt=test_prompt,
            model="gpt-3.5-turbo",  # Using a cheaper model for testing
            temperature=0.7,
            system_prompt="You are a helpful assistant that keeps responses extremely brief."
        )
        
        elapsed = time.time() - start_time
        
        # Check response
        content = response.choices[0].message.content
        logger.info(f"Received response in {elapsed:.2f} seconds: '{content}'")
        logger.info(f"Model: {response.model}")
        logger.info("API test successful!")
        
        return True, content
    except Exception as e:
        logger.error(f"API test failed: {e}")
        return False, str(e)

if __name__ == "__main__":
    # Run the API test
    asyncio.run(test_llm_api())