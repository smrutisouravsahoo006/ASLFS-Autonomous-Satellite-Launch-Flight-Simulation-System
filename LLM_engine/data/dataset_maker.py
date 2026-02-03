import pandas as pd

# Load your large telemetry CSV
large_csv_path = r"LLM_engine/data/global_space_agency_telemetry_30k.csv"  # Replace with your CSV path
df = pd.read_csv(large_csv_path)

# Randomly sample 30,000 rows
df_30k = df.sample(n=5000, random_state=42)

# Save as new CSV
output_csv_path = r"LLM_engine/data/global_space_agency_telemetry_5k.csv"
df_30k.to_csv(output_csv_path, index=False)

print(f"✅ 5k-row CSV saved to {output_csv_path}")
