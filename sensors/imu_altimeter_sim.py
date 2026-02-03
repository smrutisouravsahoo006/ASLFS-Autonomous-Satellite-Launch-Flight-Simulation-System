import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
import matplotlib.pyplot as plt

@dataclass
class IMUData:
    acceleration: np.ndarray
    timestamp: float

@dataclass
class AltimeterData:
    altitude: float
    pressure: float
    temperature: float
    timestamp: float

class IMUsensor:
    def __init__(self, sampling_rate: float = 100.0, noise_density: float = 0.01,
                 bias_stability: float = 0.05, random_walk: float = 0.001):
        self.sampling_rate = sampling_rate
        self.dt = 1 / sampling_rate
        self.noise_density = noise_density
        self.bias_stability = bias_stability
        self.random_walk_rate = random_walk

        self.bias = np.random.randn(3) * bias_stability
        self.random_walk_state = np.zeros(3)

    def read(self, true_acceleration: np.ndarray, timestamp: float) -> IMUData:
        white_noise = np.random.randn(3) * self.noise_density * np.sqrt(self.sampling_rate)
        self.random_walk_state += np.random.randn(3) * self.random_walk_rate * np.sqrt(self.dt)
        self.bias += np.random.randn(3) * 0.00001 * np.sqrt(self.dt)
        measured_acceleration = true_acceleration + white_noise + self.random_walk_state + self.bias
        return IMUData(acceleration=measured_acceleration, timestamp=timestamp)

    def reset(self):
        self.bias = np.random.randn(3) * self.bias_stability
        self.random_walk_state = np.zeros(3)

class BarometricAltimeter:
    P0 = 101325.0
    T0 = 288.15
    L = 0.0065
    g = 9.80665
    M = 0.0289644
    R = 8.31447

    def __init__(self, ground_pressure: float = P0, sampling_rate: float = 50.0,
                 pressure_noise: float = 10.0, altitude_noise: float = 0.5):
        self.ground_pressure = ground_pressure
        self.sampling_rate = sampling_rate
        self.dt = 1.0 / sampling_rate
        self.pressure_noise = pressure_noise
        self.altitude_noise = altitude_noise

    def altitude_to_pressure(self, altitude: float) -> float:
        return self.ground_pressure * (1 - (self.L * altitude) / self.T0)

    def pressure_to_altitude(self, pressure: float) -> float:
        exponent = (self.R * self.L) / (self.g * self.M)
        return (self.T0 / self.L) * (1 - (pressure / self.ground_pressure) ** exponent)

    def read(self, true_altitude: float, timestamp: float) -> AltimeterData:
        true_pressure = self.altitude_to_pressure(true_altitude)
        measured_pressure = true_pressure + np.random.randn() * self.pressure_noise
        measured_altitude = self.pressure_to_altitude(measured_pressure)
        measured_altitude += np.random.randn() * self.altitude_noise
        temperature = (self.T0 - self.L * true_altitude) - 273.15  # Celsius
        return AltimeterData(
            altitude=max(0.0, measured_altitude),
            pressure=measured_pressure,
            temperature=temperature,
            timestamp=timestamp
        )

    def calibrate(self, ground_pressure: float):
        self.ground_pressure = ground_pressure

class CombinedIMUAltimeter:
    def __init__(self, imu_sampling_rate: float = 100.0, altimeter_sampling_rate: float = 50.0,
                 ground_pressure: float = 101325.0):
        self.imu = IMUsensor(sampling_rate=imu_sampling_rate)
        self.altimeter = BarometricAltimeter(ground_pressure=ground_pressure,
                                             sampling_rate=altimeter_sampling_rate)
        self.imu_dt = 1.0 / imu_sampling_rate
        self.altimeter_dt = 1.0 / altimeter_sampling_rate
        self.last_imu_time = 0.0
        self.last_altimeter_time = 0.0

    def read_imu_if_ready(self, true_acceleration: np.ndarray, timestamp: float) -> Tuple[bool, Optional[IMUData]]:
        if timestamp - self.last_imu_time >= self.imu_dt:
            self.last_imu_time = timestamp
            return True, self.imu.read(true_acceleration, timestamp)
        return False, None

    def read_altimeter_if_ready(self, true_altitude: float, timestamp: float) -> Tuple[bool, Optional[AltimeterData]]:
        if timestamp - self.last_altimeter_time >= self.altimeter_dt:
            self.last_altimeter_time = timestamp
            return True, self.altimeter.read(true_altitude, timestamp)
        return False, None

    def reset(self):
        self.imu.reset()
        self.last_imu_time = 0.0
        self.last_altimeter_time = 0.0


# ==================== TEST SCRIPT ====================

if __name__ == "__main__":
    # Initialize combined sensor
 import numpy as np
import matplotlib.pyplot as plt
from imu_altimeter_sim import CombinedIMUAltimeter  # make sure this is your module name

# --- Initialize sensor suite ---
sensor_suite = CombinedIMUAltimeter(
    imu_sampling_rate=100.0,
    altimeter_sampling_rate=50.0
)

# --- Simulation parameters ---
duration = 10.0  # seconds
dt = 0.01
time = np.arange(0, duration, dt)

# Simulated vertical acceleration (m/s^2)
true_acceleration = np.zeros((len(time), 3))
true_acceleration[:, 2] = -9.81  # gravity only

# Simulated altitude: simple ascent then descent
true_altitude = 5.0 * time - 0.5 * 9.81 * time**2
true_altitude = np.maximum(true_altitude, 0)

# --- Data storage ---
imu_data = []
altimeter_data = []

# --- Simulation loop ---
for i, t in enumerate(time):
    # IMU read
    ready, imu = sensor_suite.read_imu_if_ready(true_acceleration[i], t)
    if ready:
        imu_data.append([t, *imu.acceleration])  # flatten into [time, ax, ay, az]

    # Altimeter read
    ready, alt = sensor_suite.read_altimeter_if_ready(true_altitude[i], t)
    if ready:
        altimeter_data.append([t, alt.altitude])

# --- Convert lists to NumPy arrays ---
imu_data = np.array(imu_data)          # shape: (N, 4)
altimeter_data = np.array(altimeter_data)  # shape: (N, 2)

# --- Plot Altimeter ---
plt.figure(figsize=(10,6))
plt.plot(time, true_altitude, 'k--', label='True Altitude')
plt.plot(altimeter_data[:,0], altimeter_data[:,1], 'r.', label='Altimeter Readings')
plt.xlabel('Time [s]')
plt.ylabel('Altitude [m]')
plt.title('Barometric Altimeter Simulation')
plt.legend()
plt.grid(True)
plt.show()

# --- Plot IMU Z-axis ---
plt.figure(figsize=(10,6))
plt.plot(imu_data[:,0], imu_data[:,3], 'b', label='Measured Acc Z')
plt.plot(time, true_acceleration[:,2], 'k--', label='True Acc Z')
plt.xlabel('Time [s]')
plt.ylabel('Acceleration [m/s^2]')
plt.title('IMU Z-axis Acceleration')
plt.legend()
plt.grid(True)
plt.show()

