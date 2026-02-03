import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import shutil

class QwenLLMLoader:
    """
    Robust Qwen model loader for GPU (RTX 4050 6GB)
    Supports FP16 + 8-bit quantization
    Auto-cleans broken local folders.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B",
        model_path: str | None = "LLM_engine/base_model"
    ):
        self.model_name = model_name
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None

        if self.device != "cuda":
            raise RuntimeError("❌ CUDA not available. GPU is required.")

    def _clean_broken_folder(self):
        """Delete local folder if it does not contain valid Hugging Face model files"""
        if self.model_path and os.path.exists(self.model_path):
            required_files = ["config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json"]
            files_present = os.listdir(self.model_path)
            if not all(f in files_present for f in required_files):
                print("⚠️ Broken local model detected, deleting folder...")
                shutil.rmtree(self.model_path)
                print("✅ Broken folder deleted.")

    def download_model(self):
        """Download model from Hugging Face and save locally"""
        os.makedirs(self.model_path, exist_ok=True)
        print(f"📥 Downloading {self.model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.save_pretrained(self.model_path)

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="cuda",
            low_cpu_mem_usage=True
        )
        self.model.save_pretrained(self.model_path)
        print(f"✅ Model downloaded and saved to {self.model_path}")

    def load_model(self, use_8bit: bool = True):
        """Load model into GPU, downloading if needed"""
        self._clean_broken_folder()

        if not self.model_path or not os.path.exists(self.model_path):
            self.download_model()

        print(f"📂 Loading model from {self.model_path} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            load_in_8bit=use_8bit,   # 👈 critical for 6GB GPU
            torch_dtype=torch.float16,
            device_map="cuda"
        )
        self.model.eval()
        torch.cuda.empty_cache()
        print("✅ Model loaded on GPU successfully!")
        return self.model, self.tokenizer

    def get_model_info(self):
        if self.model is None:
            return "Model not loaded"

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        return {
            "device": self.device,
            "total_parameters": f"{total_params/1e9:.2f}B",
            "trainable_parameters": trainable_params,
            "model_type": self.model.config.model_type,
            "hidden_size": getattr(self.model.config, "hidden_size", "N/A"),
            "num_layers": getattr(self.model.config, "num_hidden_layers", "N/A"),
            "dtype": str(self.model.dtype)
        }

# ---------------------------
# Test loader
# ---------------------------
if __name__ == "__main__":
    loader = QwenLLMLoader(model_path="LLM_engine/base_model")
    model, tokenizer = loader.load_model(use_8bit=True)
    info = loader.get_model_info()

    print("\n📊 Model Info")
    for k, v in info.items():
        print(f"{k}: {v}")
