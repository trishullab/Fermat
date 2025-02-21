import unittest
from unittest.mock import patch, MagicMock
from frame.tools.llm_caller import ClaudeCaller, LLMResponse

class TestClaudeCaller(unittest.TestCase):
    def setUp(self):
        with patch('anthropic.Anthropic'):
            self.caller = ClaudeCaller()
    
    @patch('anthropic.Anthropic')
    def test_call(self, mock_anthropic):
        # Mock the response
        mock_message = MagicMock()
        mock_message.content = [MagicMock(text="Test response")]
        mock_message.usage = {"prompt_tokens": 10, "completion_tokens": 20}
        
        mock_anthropic.return_value.messages.create.return_value = mock_message
        
        response = self.caller.call("Test prompt")
        
        self.assertIsInstance(response, LLMResponse)
        self.assertEqual(response.text, "Test response")
        self.assertEqual(response.metadata["model"], "claude-3-sonnet-20240229")
        self.assertEqual(response.metadata["usage"], mock_message.usage)

if __name__ == "__main__":
    unittest.main() 