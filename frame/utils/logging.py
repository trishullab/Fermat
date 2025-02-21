"""
This module provides logging utilities for the FRAME project.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime

# Configure the logger
logger = logging.getLogger('frame')
logger.setLevel(logging.INFO)

# Create console handler with a higher log level
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

# Create formatter and add it to the handler
formatter = logging.Formatter('%(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)

# Add the handler to the logger
logger.addHandler(console_handler)

class TheoryLogger:
    """Custom logger for theory exploration."""
    
    def __init__(self, 
                 name: str = "theory_explorer",
                 log_dir: Optional[str] = None,
                 level: int = logging.INFO):
        """
        Initialize the logger.
        
        Args:
            name: Name of the logger
            log_dir: Directory to store log files (default: logs/)
            level: Logging level
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # Create formatters
        console_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler
        if log_dir is None:
            log_dir = Path(__file__).parent.parent.parent / "logs"
        
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"theory_exploration_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)
    
    def debug(self, msg: str, *args, **kwargs):
        """Log debug message."""
        self.logger.debug(msg, *args, **kwargs)
    
    def info(self, msg: str, *args, **kwargs):
        """Log info message."""
        self.logger.info(msg, *args, **kwargs)
    
    def warning(self, msg: str, *args, **kwargs):
        """Log warning message."""
        self.logger.warning(msg, *args, **kwargs)
    
    def error(self, msg: str, *args, **kwargs):
        """Log error message."""
        self.logger.error(msg, *args, **kwargs)
    
    def critical(self, msg: str, *args, **kwargs):
        """Log critical message."""
        self.logger.critical(msg, *args, **kwargs)
    
    def log_concept(self, concept_id: str, concept_name: str, metadata: dict):
        """Log concept creation."""
        self.info(
            f"Created concept: {concept_name} (ID: {concept_id})\n"
            f"Metadata: {metadata}"
        )
    
    def log_conjecture(self, conjecture_id: str, statement: str, metadata: dict):
        """Log conjecture creation."""
        self.info(
            f"Generated conjecture (ID: {conjecture_id})\n"
            f"Statement: {statement}\n"
            f"Metadata: {metadata}"
        )
    
    def log_proof_attempt(self, 
                         conjecture_id: str,
                         prover_name: str,
                         success: bool,
                         metadata: dict):
        """Log proof attempt."""
        result = "succeeded" if success else "failed"
        self.info(
            f"Proof attempt {result} for conjecture {conjecture_id}\n"
            f"Prover: {prover_name}\n"
            f"Metadata: {metadata}"
        )
    
    def log_checkpoint(self, checkpoint_path: str, metadata: dict):
        """Log checkpoint creation."""
        self.info(
            f"Created checkpoint at: {checkpoint_path}\n"
            f"Metadata: {metadata}"
        )