import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from datasets import load_dataset
from pathlib import Path
import json


class FlightLLMFineTuner:
    """
    Fine-tune a LLM on rocket telemetry using QLoRA (4-bit).
    Optimized for flight-phase reasoning and safety assessment.
    """

    def __init__(self, base_model_path: str, output_dir: str):
        self.base_model_path = base_model_path
        self.output_dir = output_dir
        self.model = None
        self.tokenizer = None

    # --------------------------------------------------
    # Load base model & tokenizer
    # --------------------------------------------------
    def setup_model(self):
        print("📦 Loading base model and tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_path,
            trust_remote_code=True,
            fix_mistral_regex=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        print("⚡ Loading model with 4-bit QLoRA...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

        self.model = prepare_model_for_kbit_training(self.model)
        self.model.config.use_cache = False  # important for training stability

        print("✅ Model loaded and ready")

    # --------------------------------------------------
    # Configure LoRA
    # --------------------------------------------------
    def configure_lora(self):
        print("🎛 Configuring LoRA adapters...")

        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ],
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    # --------------------------------------------------
    # Prepare dataset
    # --------------------------------------------------
    def prepare_dataset(self, dataset_path: str, max_length: int = 384):
        print(f"📚 Loading dataset from {dataset_path}...")
        dataset = load_dataset("json", data_files=dataset_path, split="train")

        def tokenize(batch):
            tokens = self.tokenizer(
                batch["text"],
                truncation=True,
                max_length=max_length,
                padding="max_length"
            )
            tokens["labels"] = tokens["input_ids"].copy()
            return tokens

        dataset = dataset.map(
            tokenize,
            batched=True,
            remove_columns=dataset.column_names,
            num_proc=1
        )

        return dataset

    # --------------------------------------------------
    # Train model
    # --------------------------------------------------
    def train(self, dataset_path: str):
        train_dataset = self.prepare_dataset(dataset_path)

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=2,                 # ✅ correct
            per_device_train_batch_size=5,      # ✅ correct
            gradient_accumulation_steps=1,      # ✅ correct
            learning_rate=7e-5,                 # ✅ correct
            fp16=True,
            logging_steps=10,
            save_strategy="epoch",
            save_total_limit=2,
            optim="paged_adamw_8bit",
            warmup_ratio=0.03,
            report_to="none"
        )

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator
        )

        print("🔥 Starting LoRA fine-tuning...")
        trainer.train()
        self.save_model()
        print("✅ Training completed successfully")

    # --------------------------------------------------
    # Save LoRA adapters
    # --------------------------------------------------
    def save_model(self):
        print(f"💾 Saving LoRA adapters to {self.output_dir}...")
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)

        with open(f"{self.output_dir}/training_config.json", "w") as f:
            json.dump(
                {
                    "base_model": self.base_model_path,
                    "model": "Qwen2.5-1.5B",
                    "epochs": 2,
                    "batch_size": 5,
                    "learning_rate": "7e-5",
                    "lora": {
                        "r": 8,
                        "alpha": 16,
                        "dropout": 0.05,
                        "quantization": "4bit NF4"
                    }
                },
                f,
                indent=2
            )


# --------------------------------------------------
# 🚀 Entry Point
# --------------------------------------------------
if __name__ == "__main__":
    finetuner = FlightLLMFineTuner(
        base_model_path="LLM_engine/base_model",
        output_dir="LLM_engine/finetunning_model/lora_adapters"
    )

    finetuner.setup_model()
    finetuner.configure_lora()
    finetuner.train(
        dataset_path="dataset/qwen_flight_data.jsonl"
    )
