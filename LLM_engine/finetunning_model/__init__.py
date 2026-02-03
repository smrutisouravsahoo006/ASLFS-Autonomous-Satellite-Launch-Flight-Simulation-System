"""
llm.fine_tuning
===============

LLM fine-tuning pipeline for flight data.

Modules:
  - dataset_prep: Convert telemetry to instruction-following format
  - fine_tune_lora: QLoRA fine-tuning with 4-bit quantization

Classes:
  - FlightDatasetPreparator: Telemetry → JSONL converter
  - FlightLLMFineTuner: LoRA training pipeline
"""

try:
    from .dataset_prep import FlightDatasetPreparator
    DATASET_PREP_AVAILABLE = True
except ImportError:
    DATASET_PREP_AVAILABLE = False
    FlightDatasetPreparator = None

try:
    from .fine_tune_lora import FlightLLMFineTuner
    FINE_TUNER_AVAILABLE = True
except ImportError:
    FINE_TUNER_AVAILABLE = False
    FlightLLMFineTuner = None

__all__ = [
    'FlightDatasetPreparator',
    'FlightLLMFineTuner',
    'DATASET_PREP_AVAILABLE',
    'FINE_TUNER_AVAILABLE',
]


# Convenience functions
def prepare_dataset(telemetry_csv, output_jsonl, annotations_file=None):
    """
    Prepare training dataset from telemetry CSV.
    
    Args:
        telemetry_csv: Path to telemetry CSV file
        output_jsonl: Where to save JSONL dataset
        annotations_file: Optional expert annotations JSON
    
    Returns:
        List of training examples
    
    Example:
        >>> from ASLFS.llm.fine_tuning import prepare_dataset
        >>> dataset = prepare_dataset(
        ...     "mission_data.csv",
        ...     "training.jsonl"
        ... )
    """
    if not DATASET_PREP_AVAILABLE:
        raise ImportError("dataset_prep module not available")
    
    prep = FlightDatasetPreparator()
    df = prep.load_telemetry(telemetry_csv)
    dataset = prep.create_dataset(df, annotations_file)
    prep.save_jsonl(dataset, output_jsonl)
    
    return dataset


def fine_tune(base_model_path, train_data_path, output_dir, **kwargs):
    """
    Fine-tune LLM on flight data.
    
    Args:
        base_model_path: Path to base Qwen model
        train_data_path: Path to training JSONL
        output_dir: Where to save LoRA adapters
        **kwargs: Additional training arguments
    
    Example:
        >>> from ASLFS.llm.fine_tuning import fine_tune
        >>> fine_tune(
        ...     base_model_path="LLM_engine/base_model",
        ...     train_data_path="training.jsonl",
        ...     output_dir="LLM_engine/fine_tuning/lora_adapters",
        ...     num_epochs=3
        ... )
    """
    if not FINE_TUNER_AVAILABLE:
        raise ImportError("fine_tune_lora module not available")
    
    tuner = FlightLLMFineTuner(base_model_path, output_dir)
    tuner.setup_model()
    tuner.configure_lora()
    tuner.train(train_data_path, **kwargs)