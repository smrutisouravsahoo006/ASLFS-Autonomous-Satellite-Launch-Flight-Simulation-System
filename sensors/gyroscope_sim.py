import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class GyroscopeData:
    angular_velocity: np.ndarray  # [wx, wy, wz] rad/s
    timestamp: float

class Gyroscope:
    def __init__(self, sampling_rate: float = 100.0,
                 noise_density: float = 0.0001,
                 bias_stability: float = 0.001,
                 bias_instability: float = 0.0005,
                 scale_factor_error: float = 0.001,
                 misalignment: float = 0.0001,
                 temperature_coefficient: float = 0.0001):
        self.sampling_rate = sampling_rate
        self.dt = 1.0 / sampling_rate
        self.noise_density = noise_density
        self.bias_stability = bias_stability
        self.bias_instability = bias_instability
        self.scale_factor_error = scale_factor_error
        self.misalignment = misalignment
        self.temperature_coefficient = temperature_coefficient

        self.bias = np.random.randn(3) * bias_stability
        self.bias_drift = np.zeros(3)
        self.scale_factors = 1.0 + np.random.randn(3) * scale_factor_error
        self.cross_axis_matrix = self._generate_cross_axis_matrix()
        self.temperature = 25.0

    def _generate_cross_axis_matrix(self):
        theta_x = np.random.randn() * self.misalignment
        theta_y = np.random.randn() * self.misalignment
        theta_z = np.random.randn() * self.misalignment

        Rx = np.array([[1, 0, 0],
                       [0, np.cos(theta_x), -np.sin(theta_x)],
                       [0, np.sin(theta_x), np.cos(theta_x)]])
        Ry = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                       [0, 1, 0],
                       [-np.sin(theta_y), 0, np.cos(theta_y)]])
        Rz = np.array([[np.cos(theta_z), -np.sin(theta_z), 0],
                       [np.sin(theta_z), np.cos(theta_z), 0],
                       [0, 0, 1]])
        return Rz @ Ry @ Rx

    def set_temperature(self, temperature: float):
        self.temperature = temperature

    def read(self, true_angular_velocity: np.ndarray, timestamp: float, temperature: Optional[float] = None):
        if temperature is not None:
            self.set_temperature(temperature)
        temp_bias = (self.temperature - 25.0) * self.temperature_coefficient * np.ones(3)
        white_noise = np.random.randn(3) * self.noise_density * np.sqrt(self.sampling_rate)
        self.bias_drift += np.random.randn(3) * self.bias_instability * np.sqrt(self.dt)
        rotated = self.cross_axis_matrix @ true_angular_velocity
        scaled = rotated * self.scale_factors
        measured = scaled + white_noise + self.bias + self.bias_drift + temp_bias
        return GyroscopeData(measured, timestamp)

    def reset(self):
        self.bias = np.random.randn(3) * self.bias_stability
        self.bias_drift = np.zeros(3)
        self.temperature = 25.0
if __name__=="__main__":
  import numpy as np
  import matplotlib.pyplot as plt


# --- Initialize gyro ---
  gyro = Gyroscope(sampling_rate=100.0, noise_density=0.001)

# Simulation parameters
  duration = 5.0  # seconds
  dt = 0.01
  time = np.arange(0, duration, dt)

# Simulated true angular velocity: simple rotation about z-axis
  true_angular_velocity = np.zeros((len(time), 3))
  true_angular_velocity[:, 2] = np.pi / 4  # 45 deg/s yaw

  gyro_measurements = []

# --- Collect gyro data ---
  for i, t in enumerate(time):
     data = gyro.read(true_angular_velocity[i], t)
     gyro_measurements.append(data.angular_velocity)

  gyro_measurements = np.array(gyro_measurements)

# --- Integrate to estimate yaw (simple dead-reckoning) ---
  yaw_estimate = np.cumsum(gyro_measurements[:, 2]) * dt
  roll_estimate = np.cumsum(gyro_measurements[:, 0]) * dt
  pitch_estimate = np.cumsum(gyro_measurements[:, 1]) * dt

# --- Plot ---
  plt.figure(figsize=(10, 6))
  plt.plot(time, roll_estimate, label='Roll')
  plt.plot(time, pitch_estimate, label='Pitch')
  plt.plot(time, yaw_estimate, label='Yaw')
  plt.plot(time, np.pi/4 * time, 'k--', label='True Yaw')
  plt.xlabel('Time [s]')
  plt.ylabel('Angle [rad]')
  plt.title('Gyroscope Dead-Reckoning Simulation')
  plt.legend()
  plt.grid(True)
  plt.show()
