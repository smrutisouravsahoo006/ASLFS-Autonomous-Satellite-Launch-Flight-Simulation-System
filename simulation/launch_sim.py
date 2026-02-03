"""
launch_sim.py
=============
ASLFS :-Autonomous Satellite Launch & Flight Simulation System

Pipeline:
Physics → Sensors → EKF → LLM Reasoning → Visualization

Windows-safe | CLI & Live plotting
"""

# ----------------------------------------------------------------------
# Path setup (Windows-safe)
# ----------------------------------------------------------------------
import sys
from pathlib import Path
import argparse

current_dir = Path(__file__).parent
project_root = current_dir.parent

sys.path.extend([
    str(project_root),
    str(project_root / "flight_dynamics"),
    str(project_root / "sensors"),
    str(project_root / "signal_processing"),
    str(project_root / "LLM_engine" / "inference"),
    str(project_root / "visualization"),
])

# ----------------------------------------------------------------------
# Standard imports
# ----------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Optional

# ----------------------------------------------------------------------
# Module imports
# ----------------------------------------------------------------------
from rocket_dynamics import RocketVehicle, RocketKinematics
print("✓ Loaded rocket_dynamics.py")

# Sensors
try:
    from sensor_suite import IntegratedSensorSuite
    SENSORS_AVAILABLE = True
    print("✓ Loaded sensor_suite.py")
except ImportError:
    IntegratedSensorSuite = None
    SENSORS_AVAILABLE = False
    print("⚠ Sensors unavailable")

# EKF
try:
    from kalman_filter import ExtendedKalmanFilter, EKFConfig
    EKF_AVAILABLE = True
    print("✓ Loaded kalman_filter.py")
except ImportError:
    ExtendedKalmanFilter = None
    EKFConfig = None
    EKF_AVAILABLE = False
    print("⚠ EKF unavailable")

# LLM
try:
    from flight_reasoning import FlightReasoningEngine
    LLM_AVAILABLE = True
    print("✓ Loaded flight_reasoning.py")
except ImportError:
    FlightReasoningEngine = None
    LLM_AVAILABLE = False
    print("⚠ LLM unavailable")

# ----------------------------------------------------------------------
# Launch Simulation Class
# ----------------------------------------------------------------------
class LaunchSimulation:
    """
    End-to-end launch simulation with autonomous AI reasoning and live plotting
    """

    def __init__(
        self,
        vehicle_config: Optional[str] = None,
        enable_llm: bool = True,
        enable_ekf: bool = True,
    ):
        print("\nInitializing ASLFS Launch Simulation")

        # ---------------- Physics ----------------
        self.vehicle = RocketVehicle(vehicle_config) if vehicle_config else RocketVehicle()
        self.launch_site = {"latitude": 13.72, "longitude": 80.23, "altitude": 10.0}
        self.kinematics = RocketKinematics(self.vehicle, self.launch_site)

        # ---------------- Sensors ----------------
        self.sensors = IntegratedSensorSuite() if SENSORS_AVAILABLE else None

        # ---------------- EKF ----------------
        self.ekf = ExtendedKalmanFilter(EKFConfig()) if enable_ekf and EKF_AVAILABLE else None

        # ---------------- LLM ----------------
        self.llm = None
        if enable_llm and LLM_AVAILABLE:
            try:
                self.llm = FlightReasoningEngine(
                    base_model_path=str(project_root / "LLM_engine" / "base_model"),
                    lora_adapter_path=str(project_root / "LLM_engine" / "finetunning_model" / "lora_adapters"),
                )
                self.llm.load_model()
                print("🧠 LLM reasoning ENABLED")
            except Exception as e:
                print(f"⚠ LLM init failed: {e}")
                self.llm = None

        self.results = None

    # ----------------------------------------------------------------------
    def run(self, duration=150.0, dt=0.1, output_dir="simulation_results", live_plot=True):
        print("\nRunning physics simulation...")
        physics = self.kinematics.simulate(duration=duration, dt=dt)

        time = physics["time"]
        llm_log = []
        ekf_log = []

        print("Post-processing telemetry...")
        for i, t in enumerate(time):
            alt = physics["altitude"][i]
            speed = physics["speed"][i]

            # EKF update
            if self.ekf:
                try:
                    self.ekf.predict(np.zeros(3), np.zeros(3), dt)
                    ekf_log.append({"time": t, "pos_uncertainty": self.ekf.get_position_uncertainty()})
                except Exception:
                    pass

            # LLM analysis every 10s
            if self.llm and i % max(1, int(10 / dt)) == 0:
                telemetry = {
                    "time": t,
                    "altitude": alt,
                    "velocity": speed,
                    "acceleration": 0.0,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "yaw": 0.0,
                    "thrust": self.vehicle.get_thrust(t),
                    "fuel_percent": 100 * self.vehicle.get_mass(t) / (self.vehicle.m_dry + self.vehicle.m_payload + self.vehicle.m_prop),
                    "temperature": 25.0,
                    "pressure": 101325.0,
                }
                try:
                    analysis = self.llm.analyze_telemetry(telemetry, "safety")
                    llm_log.append({"time": t, "analysis": analysis})
                    print(f"\n🧠 LLM @ t={t:.1f}s → {analysis}")
                except Exception as e:
                    print(f"⚠ LLM error @ t={t:.1f}s: {e}")

        self.results = {**physics, "ekf_log": ekf_log, "llm_log": llm_log}
        self._save(output_dir)
        self._summary()

        if live_plot:
            self._plot()

        return self.results

    # ----------------------------------------------------------------------
    def _save(self, output_dir):
        Path(output_dir).mkdir(exist_ok=True)
        file = Path(output_dir) / f"telemetry_{datetime.now():%Y%m%d_%H%M%S}.csv"
        df = pd.DataFrame({
            "time": self.results["time"],
            "altitude": self.results["altitude"],
            "speed": self.results["speed"],
            "mach": self.results["mach"],
            "dynamic_pressure": self.results["dynamic_pressure"],
        })
        df.to_csv(file, index=False)
        print(f"\n✓ Telemetry saved → {file}")

    # ----------------------------------------------------------------------
    def _summary(self):
        r = self.results
        print("\nMISSION SUMMARY")
        print("-" * 60)
        print(f"Final Altitude: {r['altitude'][-1]/1000:.2f} km")
        print(f"Max Speed:      {np.max(r['speed']):.1f} m/s")
        print(f"Max Mach:       {np.max(r['mach']):.2f}")
        if r["llm_log"]:
            print(f"LLM Analyses Generated: {len(r['llm_log'])}")
        print("-" * 60)

    # ----------------------------------------------------------------------
    def _plot(self):
        r = self.results
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        axs[0].plot(r['time'], r['altitude']/1000, label="Altitude [km]", color="blue")
        axs[0].set_ylabel("Altitude [km]")
        axs[0].legend()

        axs[1].plot(r['time'], r['mach'], label="Mach", color="red")
        axs[1].set_ylabel("Mach")
        axs[1].legend()

        axs[2].plot(r['time'], r['dynamic_pressure']/1000, label="Dynamic Pressure [kPa]", color="green")
        axs[2].set_xlabel("Time [s]")
        axs[2].set_ylabel("q [kPa]")
        axs[2].legend()

        plt.tight_layout()
        plt.show()


# ----------------------------------------------------------------------
# CLI Entry
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="ASLFS Launch Simulation")
    parser.add_argument("--duration", type=float, default=150.0, help="Simulation duration [s]")
    parser.add_argument("--dt", type=float, default=0.1, help="Simulation timestep [s]")
    parser.add_argument("--llm", type=int, default=1, help="Enable LLM reasoning (1=yes,0=no)")
    parser.add_argument("--ekf", type=int, default=1, help="Enable EKF (1=yes,0=no)")
    parser.add_argument("--output", type=str, default="simulation_results", help="Output folder")
    parser.add_argument("--plot", type=int, default=1, help="Enable live plotting (1=yes,0=no)")
    args = parser.parse_args()

    sim = LaunchSimulation(enable_llm=bool(args.llm), enable_ekf=bool(args.ekf))
    sim.run(duration=args.duration, dt=args.dt, output_dir=args.output, live_plot=bool(args.plot))


if __name__ == "__main__":
    main()
