"""
Prepare rocket telemetry data for Qwen LLM fine-tuning
Outputs instruction-following JSONL (LoRA-ready)
"""

import pandas as pd
import json
from pathlib import Path
from typing import List, Dict, Any


class FlightDatasetPreparator:
    """Convert rocket telemetry into LLM training samples"""

    INSTRUCTION_TEMPLATES = {
        "anomaly": "Analyze the telemetry and identify anomalies or faults.",
        "prediction": "Predict the next flight phase based on this telemetry.",
        "explanation": "Explain the current flight phase using the telemetry.",
        "recommendation": "Recommend flight control actions based on the telemetry.",
        "safety": "Assess the safety status of the rocket."
    }

    # -----------------------------
    # Load telemetry
    # -----------------------------
    def load_telemetry(self, path: str) -> pd.DataFrame:
        path = Path(path)
        if path.suffix == ".csv":
            return pd.read_csv(path)
        elif path.suffix == ".json":
            return pd.read_json(path)
        else:
            raise ValueError("Unsupported telemetry format")

    # -----------------------------
    # Telemetry → readable text
    # -----------------------------
    def telemetry_to_text(self, row: pd.Series) -> str:
        def v(key, unit=""):
            val = row.get(key)
            return f"{val}{unit}" if val is not None else "N/A"

        return (
            f"Time: {v('time', ' s')}\n"
            f"Altitude: {v('altitude', ' m')}\n"
            f"Velocity: {v('velocity', ' m/s')}\n"
            f"Acceleration: {v('acceleration', ' m/s²')}\n"
            f"Pitch: {v('pitch', ' deg')}\n"
            f"Roll: {v('roll', ' deg')}\n"
            f"Yaw: {v('yaw', ' deg')}\n"
            f"Thrust: {v('thrust', ' N')}\n"
            f"Fuel Remaining: {v('fuel_percent', ' %')}\n"
            f"Temperature: {v('temperature', ' °C')}\n"
            f"Pressure: {v('pressure', ' Pa')}"
        )

    # -----------------------------
    # Qwen-style instruction sample
    # -----------------------------
    def build_sample(
        self,
        instruction: str,
        telemetry_text: str,
        answer: str
    ) -> Dict[str, Any]:
        return {
            "instruction": instruction,
            "input": telemetry_text,
            "output": answer,
            "text": (
                f"### Instruction:\n{instruction}\n\n"
                f"### Telemetry:\n{telemetry_text}\n\n"
                f"### Response:\n{answer}"
            )
        }

    # -----------------------------
    # Dataset creation
    # -----------------------------
    def create_dataset(
        self,
        telemetry_df: pd.DataFrame,
        annotations_file: str | None = None
    ) -> List[Dict]:
        annotations = {}
        if annotations_file and Path(annotations_file).exists():
            with open(annotations_file, "r") as f:
                annotations = json.load(f)

        dataset = []

        for _, row in telemetry_df.iterrows():
            telemetry_text = self.telemetry_to_text(row)
            timestamp = str(row.get("time"))

            if timestamp in annotations:
                for q_type, answer in annotations[timestamp].items():
                    dataset.append(
                        self.build_sample(
                            self.INSTRUCTION_TEMPLATES[q_type],
                            telemetry_text,
                            answer
                        )
                    )
            else:
                dataset.extend(
                    self._synthetic_samples(row, telemetry_text)
                )

        return dataset

    # -----------------------------
    # Synthetic labeling
    # -----------------------------
    def _synthetic_samples(
        self,
        row: pd.Series,
        telemetry_text: str
    ) -> List[Dict]:

        samples = []

        altitude = row.get("altitude", 0)
        velocity = row.get("velocity", 0)
        thrust = row.get("thrust", 0)
        temp = row.get("temperature", 0)

        # ---- Flight phase explanation
        if altitude < 100:
            phase = "Pre-launch or ignition phase."
        elif altitude < 1000:
            phase = "Initial ascent through dense atmosphere."
        elif altitude < 10000:
            phase = "Mid-ascent phase with increasing velocity."
        elif velocity < 0:
            phase = "Descent or recovery phase."
        else:
            phase = "High-altitude or near-orbital flight."

        samples.append(
            self.build_sample(
                self.INSTRUCTION_TEMPLATES["explanation"],
                telemetry_text,
                phase
            )
        )

        # ---- Safety assessment
        if temp > 150:
            safety = (
                "Critical temperature detected. "
                "Thermal protection or engine cooling may be compromised."
            )
        elif thrust < 0.5 * row.get("thrust", 1):
            safety = (
                "Abnormally low thrust detected. "
                "Possible engine degradation."
            )
        else:
            safety = "All telemetry within nominal operational limits."

        samples.append(
            self.build_sample(
                self.INSTRUCTION_TEMPLATES["safety"],
                telemetry_text,
                safety
            )
        )

        return samples

    # -----------------------------
    # Save JSONL
    # -----------------------------
    def save_jsonl(self, dataset: List[Dict], path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print(f"✅ Saved {len(dataset)} samples → {path}")


# -----------------------------
# Main function
# -----------------------------
def main():
    # -------- Paths (edit as needed) --------
    telemetry_path = r"LLM_engine/data/global_space_agency_telemetry_5k.csv"          # or .json
    annotations_path = r"LLM_engine/data/global_space_agency_annotations_5k.json"     # optional
    output_path = "dataset/qwen_flight_data.jsonl"

    # -------- Initialize preparator --------
    preparator = FlightDatasetPreparator()

    # -------- Load telemetry --------
    print("📡 Loading telemetry...")
    telemetry_df = preparator.load_telemetry(telemetry_path)

    # -------- Create dataset --------
    print("🧠 Creating instruction-following samples...")
    dataset = preparator.create_dataset(
        telemetry_df,
        annotations_file=annotations_path
    )

    # -------- Save JSONL --------
    print("💾 Saving dataset...")
    preparator.save_jsonl(dataset, output_path)

    print("🚀 Dataset preparation complete!")


if __name__ == "__main__":
    main()


    
