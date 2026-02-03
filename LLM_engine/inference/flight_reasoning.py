import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from typing import Dict, List


class FlightReasoningEngine:
    """
    Onboard flight reasoning & safety analysis engine
    using a LoRA-fine-tuned LLM (4-bit QLoRA).
    """

    def __init__(
        self,
        base_model_path: str,
        lora_adapter_path: str | None = None,
    ):
        self.base_model_path = base_model_path
        self.lora_adapter_path = lora_adapter_path
        self.model = None
        self.tokenizer = None

    # --------------------------------------------------
    # Load model + tokenizer
    # --------------------------------------------------
    def load_model(self):
        print("📦 Loading tokenizer...")

        tokenizer_path = (
            self.lora_adapter_path
            if self.lora_adapter_path
            else self.base_model_path
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True
        )

        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        print("⚡ Loading base model (4-bit QLoRA)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

        if self.lora_adapter_path:
            print("🔗 Attaching LoRA adapters...")
            self.model = PeftModel.from_pretrained(
                base_model,
                self.lora_adapter_path
            )
        else:
            self.model = base_model

        self.model.eval()
        print("✅ Model loaded successfully")

    # --------------------------------------------------
    # Telemetry formatting
    # --------------------------------------------------
    def format_telemetry(self, telemetry: Dict) -> str:
        return f"""
Flight Time: {telemetry.get('time')} s
Altitude: {telemetry.get('altitude')} m
Velocity: {telemetry.get('velocity')} m/s
Acceleration: {telemetry.get('acceleration')} m/s²
Pitch: {telemetry.get('pitch')} °
Roll: {telemetry.get('roll')} °
Yaw: {telemetry.get('yaw')} °
Thrust: {telemetry.get('thrust')} N
Fuel Remaining: {telemetry.get('fuel_percent')} %
Temperature: {telemetry.get('temperature')} °C
Pressure: {telemetry.get('pressure')} Pa
""".strip()

    # --------------------------------------------------
    # Prompt construction (FIXES YOUR ISSUE)
    # --------------------------------------------------
    def create_prompt(self, telemetry_text: str, analysis_type: str) -> str:
        task_map = {
            "explanation": "Explain the current flight behavior.",
            "safety": "Assess the overall safety state.",
            "anomaly": (
                "Identify anomalies. "
                "If temperature exceeds nominal limits, prioritize thermal risks "
                "over propulsion issues."
            ),
            "recommendation": "Suggest corrective or safety actions.",
            "prediction": "Predict the next phase of flight."
        }

        task = task_map.get(analysis_type, "Analyze the telemetry.")

        return f"""
You are an onboard rocket flight reasoning and safety AI.

Flight phase:
High-speed powered ascent with significant aerodynamic heating.

Context rules:
- High temperature indicates thermal stress.
- Do NOT report propulsion failure unless thrust is clearly degraded.
- Be concise, factual, and safety-oriented.

Task:
{task}

Telemetry Data:
{telemetry_text}

Response:
""".strip()

    # --------------------------------------------------
    # Single analysis
    # --------------------------------------------------
    def analyze_telemetry(
        self,
        telemetry: Dict,
        analysis_type: str = "explanation",
        max_new_tokens: int = 180
    ) -> str:

        telemetry_text = self.format_telemetry(telemetry)
        prompt = self.create_prompt(telemetry_text, analysis_type)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.45,
                top_p=0.85,
                repetition_penalty=1.2,
                pad_token_id=self.tokenizer.eos_token_id
            )

        decoded = self.tokenizer.decode(
            output[0],
            skip_special_tokens=True
        )

        return decoded.split("Response:")[-1].strip()

    # --------------------------------------------------
    # Multi-task analysis
    # --------------------------------------------------
    def multi_analysis(self, telemetry: Dict) -> Dict[str, str]:
        return {
            task: self.analyze_telemetry(telemetry, task)
            for task in ["explanation", "safety", "anomaly", "recommendation"]
        }

    # --------------------------------------------------
    # Stream analysis (timeline)
    # --------------------------------------------------
    def stream_analysis(
        self,
        telemetry_stream: List[Dict],
        analysis_type: str = "safety"
    ) -> List[Dict]:

        outputs = []
        for t in telemetry_stream:
            outputs.append({
                "time": t.get("time"),
                "analysis": self.analyze_telemetry(t, analysis_type)
            })
        return outputs


# --------------------------------------------------
# 🚀 Demo run
# --------------------------------------------------
if __name__ == "__main__":

    engine = FlightReasoningEngine(
        base_model_path="LLM_engine/base_model",
        lora_adapter_path="LLM_engine/finetunning_model/lora_adapters"
    )

    engine.load_model()

    telemetry_thermal = {
        "time": 130,
        "altitude": 21000,
        "velocity": 980,
        "acceleration": 19.8,
        "pitch": 55,
        "roll": 0.8,
        "yaw": -0.6,
        "thrust": 820000,
        "fuel_percent": 41,
        "temperature": 385,
        "pressure": 18000
    }

    print("\n🛡 SAFETY ANALYSIS")
    print(engine.analyze_telemetry(telemetry_thermal, "safety"))

    print("\n🧠 FULL ANALYSIS")
    full = engine.multi_analysis(telemetry_thermal)
    for k, v in full.items():
        print(f"\n{k.upper()}:\n{v}")





        