"""
llm.inference
=============

Real-time flight reasoning and analysis.

Modules:
  - flight_reasoning: FlightReasoningEngine for telemetry analysis

Classes:
  - FlightReasoningEngine: Multi-task flight analyst
"""

try:
    from .flight_reasoning import FlightReasoningEngine
    AVAILABLE = True
except ImportError:
    AVAILABLE = False
    FlightReasoningEngine = None

__all__ = [
    'FlightReasoningEngine',
    'AVAILABLE',
]


# Convenience functions
def create_engine(base_model_path, lora_path=None, load_now=True):
    """
    Create and optionally load flight reasoning engine.
    
    Args:
        base_model_path: Path to base Qwen model
        lora_path: Optional path to LoRA adapters
        load_now: If True, load model immediately
    
    Returns:
        FlightReasoningEngine instance
    
    Example:
        >>> from ASLFS.llm.inference import create_engine
        >>> engine = create_engine(
        ...     base_model_path="LLM_engine/base_model",
        ...     lora_path="LLM_engine/fine_tuning/lora_adapters"
        ... )
        >>> analysis = engine.analyze_telemetry(telemetry, "safety")
    """
    if not AVAILABLE:
        raise ImportError("flight_reasoning module not available")
    
    engine = FlightReasoningEngine(base_model_path, lora_path)
    
    if load_now:
        engine.load_model()
    
    return engine