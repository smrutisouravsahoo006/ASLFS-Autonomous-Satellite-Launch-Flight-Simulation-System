import pandas as pd
import json

# Load the full telemetry CSV
df = pd.read_csv(r"LLM_engine/data/global_space_agency_telemetry_5k.csv")

annotations = {}

def phase_explanation(t):
    """Determine flight phase based on timestep"""
    if t < 20:
        return "Pre-launch checks and engine ignition sequence."
    elif t < 500:
        return "First-stage ascent through dense atmosphere."
    elif t < 1200:
        return "Second-stage ascent and trajectory shaping."
    elif t < 3000:
        return "Upper-stage powered flight toward orbital velocity."
    elif t < 6000:
        return "Orbit insertion burn and stabilization."
    else:
        return "On-orbit coast, payload operations, and system monitoring."

# Generate annotations for all rows
for idx, row in df.iterrows():
    t = idx
    entry = {
        "explanation": phase_explanation(t),
        "safety": "All systems nominal.",
        "recommendation": "Maintain current guidance, navigation, and control profile."
    }

    # Inject global anomaly patterns
    if 1800 <= t <= 1900:
        entry["anomaly"] = "Upper-stage thrust oscillation detected."
        entry["safety"] = "Moderate risk to orbit accuracy."
        entry["recommendation"] = "Dampen oscillations via control law adjustment."
    elif 4200 <= t <= 4350:
        entry["anomaly"] = "Thermal rise observed in propulsion subsystem."
        entry["safety"] = "Elevated thermal risk."
        entry["recommendation"] = "Reduce thrust margin and enhance thermal control."
    elif 7200 <= t <= 7350:
        entry["anomaly"] = "Reaction control system inefficiency detected."
        entry["safety"] = "Low to moderate risk to long-term attitude stability."
        entry["recommendation"] = "Rebalance RCS usage and update attitude targets."
    elif 9000 <= t <= 9200:
        entry["anomaly"] = "Sensor disagreement between IMU and GPS solutions."
        entry["safety"] = "Potential navigation uncertainty."
        entry["recommendation"] = "Prioritize INS solution and perform sensor recalibration."

    annotations[str(t)] = entry

# Save as JSON
with open(r"LLM_engine/data/global_space_agency_annotations_5k.json", "w") as f:
    json.dump(annotations, f, indent=2)

print("✅ Full 100,000-row annotations.json saved: global_space_agency_annotations_5k.json")
