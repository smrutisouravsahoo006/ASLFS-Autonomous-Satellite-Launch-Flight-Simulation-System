"""
llm.base_model
==============

Base LLM model loading and management.

Modules:
  - model_loader: QwenLLMLoader for downloading and loading models

Classes:
  - QwenLLMLoader: Robust model loader with auto-cleanup
"""

try:
    from .model_loader import QwenLLMLoader
    AVAILABLE = True
except ImportError:
    AVAILABLE = False
    QwenLLMLoader = None

__all__ = [
    'QwenLLMLoader',
    'AVAILABLE',
]