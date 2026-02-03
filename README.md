# ASLFS – Autonomous Satellite Launch & Flight Simulation System 🚀🧠

ASLFS is an **end-to-end autonomous launch simulation framework** that combines **rocket flight dynamics, sensor modeling, state estimation (EKF), and LLM-based reasoning** into a single modular system.
The project is designed as a **digital twin + AI safety monitor** for satellite launch vehicles.

> **Pipeline:**
> **Physics → Sensors → EKF → LLM Reasoning → (Optional) Visualization**

---

## ✨ Key Features

* 🚀 **Physics-based rocket dynamics** (thrust, gravity, drag, mass depletion)
* 📡 **Integrated sensor suite** (IMU, altimeter, velocity estimation)
* 📐 **Extended Kalman Filter (EKF)** for state estimation & uncertainty tracking
* 🧠 **LLM-based flight reasoning engine** (QLoRA fine-tuned)
* ⚠️ **Autonomous safety & anomaly assessment** from telemetry
* 🧩 Modular & extensible architecture
* 🪟 Windows-friendly (no strict package structure required)

---

## 🧠 Why LLMs in Launch Simulation?

The LLM does **NOT control the rocket**.

Instead, it acts as a:

* Safety officer
* Mission analyst
* Anomaly detector
* Human-readable reasoning layer

It consumes real-time telemetry and outputs **natural-language assessments** such as:

* Risk levels
* Possible causes of anomalies
* Engineering-style interpretations

This mirrors real-world aerospace workflows used in mission control rooms.

---

## 📁 Project Structure

```
ASLFS/
│
├── simulation/
│   └── launch_sim.py            # Main simulation pipeline
│
├── flight_dynamics/
│   └── rocket_dynamics.py       # Vehicle + kinematics models
│
├── sensors/
│   └── sensor_suite.py          # Sensor abstractions
│
├── signal_processing/
│   └── kalman_fliter.py         # Extended Kalman Filter (EKF)
│
├── LLM_engine/
│   ├── base_model/              # Base LLM (quantized)
│   ├── finetunning_model/
│   │   └── lora_adapters/        # LoRA adapters
│   └── inference/
│       └── flight_reasoning.py  # LLM reasoning engine
│
├── visualization/
│   └── trajectory_plotter.py    # Optional plotting
│
├── simulation_results/
│   └── telemetry_*.csv          # Output telemetry logs
│
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Python Version

```bash
Python 3.10 – 3.11 (recommended)
```

### 2️⃣ Install Dependencies

```bash
pip install numpy pandas matplotlib tensorflow torch transformers accelerate bitsandbytes
```

> ⚠️ For Windows users:
> Ensure **Microsoft Visual C++ Build Tools** are installed (required for TensorFlow & some native ops).

---

## ▶️ Running the Simulation

### Basic Run (EKF + Physics)

```bash
python simulation/launch_sim.py
```

### Enable LLM Reasoning (Recommended)

```bash
python simulation/launch_sim.py --enable-llm
```

### Disable EKF (Debugging)

```bash
python simulation/launch_sim.py --disable-ekf
```

---

## 📊 Outputs

### 1️⃣ Console Output

* Real-time LLM safety assessments every 10 seconds
* Mission summary

Example:

```
🧠 LLM @ t=60.0s → Abnormally low thrust detected. Possible engine degradation.
```

---

### 2️⃣ Telemetry CSV

Saved to:

```
simulation_results/telemetry_YYYYMMDD_HHMMSS.csv
```

Contains:

* Time
* Altitude
* Speed
* Mach number
* Dynamic pressure

---

## 🧪 Current Limitations (Known)

* Single-stage rocket model
* Simplified atmosphere
* No guidance law / control feedback
* Negative altitude possible if physics constraints are not enforced
* Visualization module optional

These are **intentional simplifications** to keep focus on AI + system integration.

---

## 🚧 Roadmap

Planned upgrades:

* 🛰️ Multi-stage rockets
* 🌍 More realistic atmosphere & Earth model
* ✂️ Abort decision logic (LLM-assisted)
* 📈 Real-time trajectory plots
* 🧠 Structured LLM outputs (JSON risk reports)

---

## 🧑‍🚀 Use Cases

* Aerospace academic projects
* Digital twin research
* AI-assisted mission monitoring
* Autonomous systems experimentation
* Safety & anomaly detection studies

---

## 📜 Disclaimer

This project is **for educational and research purposes only**.
It is **NOT flight-certified software** and must not be used for real launch operations.

---

## 🙌 Author

**Smruti Sourav Sahoo**
CSE (AI / ML) | Robotics | Autonomous Systems

---

## ⭐ Final Note

ASLFS demonstrates how **classical aerospace engineering** and **modern AI reasoning** can work together.

> *Physics computes the truth.
> AI explains the risk.*

If you’re building autonomous systems — this is the direction 🚀
