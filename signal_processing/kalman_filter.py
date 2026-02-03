import numpy as np
from dataclasses import dataclass
from typing import Dict, List

# =============================================================================
# EKF CONFIG
# =============================================================================
@dataclass
class EKFConfig:
    state_dim: int = 16

    # Process noise
    process_noise_pos: float = 0.1
    process_noise_vel: float = 0.5
    process_noise_att: float = 0.001
    process_noise_acc_bias: float = 1e-4
    process_noise_gyro_bias: float = 1e-4

    # Measurement noise
    gps_pos_noise: float = 5.0
    gps_vel_noise: float = 0.5
    baro_noise: float = 1.0

    # Initial uncertainty
    initial_pos_uncertainty: float = 10.0
    initial_vel_uncertainty: float = 1.0
    initial_att_uncertainty: float = 0.1
    initial_bias_uncertainty: float = 0.01

    # Earth constants
    earth_radius: float = 6378137.0
    earth_mu: float = 3.986004418e14


# =============================================================================
# EXTENDED KALMAN FILTER
# =============================================================================
class ExtendedKalmanFilter:
    def __init__(self, config: EKFConfig = EKFConfig()):
        self.cfg = config
        self.n = config.state_dim

        # -------------------- STATE --------------------
        self.x = np.zeros(self.n)

        # Initialize at launch site (NOT Earth center)
        self.x[0:3] = np.array([config.earth_radius + 10.0, 0.0, 0.0])
        self.x[6] = 1.0  # identity quaternion

        self.P = self._init_covariance()
        self.Q = self._init_process_noise()

        self.time = 0.0
        self.innovation_history: List[Dict] = []

    # -------------------------------------------------------------------------
    def _init_covariance(self):
        P = np.zeros((self.n, self.n))
        P[0:3, 0:3] = np.eye(3) * self.cfg.initial_pos_uncertainty**2
        P[3:6, 3:6] = np.eye(3) * self.cfg.initial_vel_uncertainty**2
        P[6:10, 6:10] = np.eye(4) * self.cfg.initial_att_uncertainty**2
        P[10:16, 10:16] = np.eye(6) * self.cfg.initial_bias_uncertainty**2
        return P

    def _init_process_noise(self):
        Q = np.zeros((self.n, self.n))
        Q[0:3, 0:3] = np.eye(3) * self.cfg.process_noise_pos**2
        Q[3:6, 3:6] = np.eye(3) * self.cfg.process_noise_vel**2
        Q[6:10, 6:10] = np.eye(4) * self.cfg.process_noise_att**2
        Q[10:16, 10:16] = np.eye(6) * self.cfg.process_noise_acc_bias**2
        return Q

    # -------------------------------------------------------------------------
    def predict(self, accel: np.ndarray, gyro: np.ndarray, dt: float):
        pos, vel = self.x[0:3], self.x[3:6]
        q = self._safe_normalize(self.x[6:10])

        # Gravity (SAFE)
        g = self._gravity(pos)

        # Propagate kinematics
        pos_new = pos + vel * dt + 0.5 * g * dt**2
        vel_new = vel + g * dt
        q_new = self._propagate_quat(q, gyro, dt)

        self.x[0:3] = pos_new
        self.x[3:6] = vel_new
        self.x[6:10] = q_new

        # Covariance propagation (simple model)
        F = np.eye(self.n)
        F[0:3, 3:6] = np.eye(3) * dt
        self.P = F @ self.P @ F.T + self.Q * dt
        self.P = self._symmetrize(self.P)

        self.time += dt

        self._nan_guard()

    # -------------------------------------------------------------------------
    def update_gps(self, z_pos: np.ndarray, z_vel: np.ndarray):
        H = np.zeros((6, self.n))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 3:6] = np.eye(3)

        z = np.hstack([z_pos, z_vel])
        z_hat = np.hstack([self.x[0:3], self.x[3:6]])
        y = z - z_hat

        R = np.diag([
            self.cfg.gps_pos_noise**2]*3 +
            [self.cfg.gps_vel_noise**2]*3
        )

        self._kalman_update(y, H, R, sensor="GPS")

    # -------------------------------------------------------------------------
    def update_barometer(self, z_alt: float):
        pos = self.x[0:3]
        r = max(np.linalg.norm(pos), 1.0)

        h_hat = r - self.cfg.earth_radius
        y = np.array([z_alt - h_hat])

        H = np.zeros((1, self.n))
        H[0, 0:3] = pos / r
        R = np.array([[self.cfg.baro_noise**2]])

        self._kalman_update(y, H, R, sensor="Barometer")

    # -------------------------------------------------------------------------
    def _kalman_update(self, y, H, R, sensor):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x += (K @ y).flatten()
        self.x[6:10] = self._safe_normalize(self.x[6:10])

        I = np.eye(self.n)
        self.P = (I - K @ H) @ self.P
        self.P = self._symmetrize(self.P)

        self.innovation_history.append({
            "time": self.time,
            "sensor": sensor,
            "innovation": y
        })

        self._nan_guard()

    # -------------------------------------------------------------------------
    def _gravity(self, pos):
        r = max(np.linalg.norm(pos), 1.0)
        return -self.cfg.earth_mu * pos / r**3

    def _propagate_quat(self, q, omega, dt):
        wx, wy, wz = omega
        Omega = np.array([
            [0, -wx, -wy, -wz],
            [wx, 0, wz, -wy],
            [wy, -wz, 0, wx],
            [wz, wy, -wx, 0]
        ])
        q_new = (np.eye(4) + 0.5 * Omega * dt) @ q
        return self._safe_normalize(q_new)

    # -------------------------------------------------------------------------
    def _safe_normalize(self, v):
        n = np.linalg.norm(v)
        return v / n if n > 1e-8 else np.array([1, 0, 0, 0])

    def _symmetrize(self, M):
        return 0.5 * (M + M.T)

    def _nan_guard(self):
        if np.isnan(self.x).any() or np.isnan(self.P).any():
            print("⚠ EKF NaN detected → resetting filter")
            self.__init__(self.cfg)

    # -------------------------------------------------------------------------
    def get_position_uncertainty(self):
        return np.sqrt(np.trace(self.P[0:3, 0:3]))

    def get_velocity_uncertainty(self):
        return np.sqrt(np.trace(self.P[3:6, 3:6]))

    def get_attitude_uncertainty(self):
        return np.sqrt(np.trace(self.P[6:10, 6:10]))
