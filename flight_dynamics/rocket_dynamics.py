import numpy as np
from scipy.integrate import solve_ivp
from typing import Dict, Optional
import json

# ==========================================================
# ATMOSPHERIC MODEL — ISA
# ==========================================================
class AtmosphericModel:
    """International Standard Atmosphere (ISA)"""

    LAYERS = [
        (0,     -0.0065, 288.15, 101325),
        (11000,  0.0,    216.65, 22632.1),
        (20000,  0.001,  216.65, 5474.89),
        (32000,  0.0028, 228.65, 868.019),
        (47000,  0.0,    270.65, 110.906),
        (51000, -0.0028, 270.65, 66.9389),
        (71000, -0.002,  214.65, 3.95642),
    ]

    g0 = 9.80665
    R = 287.05
    gamma = 1.4

    @staticmethod
    def get_properties(altitude: float) -> Dict[str, float]:
        h = max(0.0, altitude)

        for i, (h0, L, T0, P0) in enumerate(AtmosphericModel.LAYERS):
            h1 = AtmosphericModel.LAYERS[i + 1][0] if i + 1 < len(AtmosphericModel.LAYERS) else np.inf
            if h0 <= h < h1:
                dh = h - h0
                break

        if L == 0.0:
            T = T0
            P = P0 * np.exp(-AtmosphericModel.g0 * dh / (AtmosphericModel.R * T))
        else:
            T = T0 + L * dh
            P = P0 * (T / T0) ** (-AtmosphericModel.g0 / (AtmosphericModel.R * L))

        rho = P / (AtmosphericModel.R * T)
        a = np.sqrt(AtmosphericModel.gamma * AtmosphericModel.R * T)

        return {
            "temperature": T,
            "pressure": P,
            "density": rho,
            "speed_of_sound": a
        }


# ==========================================================
# ROCKET VEHICLE MODEL
# ==========================================================
class RocketVehicle:
    def __init__(self, config_file: Optional[str] = None):
        cfg = json.load(open(config_file)) if config_file else self._default_config()

        self.name = cfg["name"]
        self.m_dry = cfg["mass"]["dry"]
        self.m_prop = cfg["mass"]["propellant"]
        self.m_payload = cfg["mass"]["payload"]

        self.I_body = np.array(cfg["inertia"])
        self.length = cfg["geometry"]["length"]
        self.diameter = cfg["geometry"]["diameter"]
        self.reference_area = np.pi * (self.diameter / 2) ** 2

        self.thrust_max = cfg["propulsion"]["thrust"]
        self.isp = cfg["propulsion"]["specific_impulse"]
        self.burn_time = cfg["propulsion"]["burn_time"]

        self.cd = cfg["aerodynamics"]["drag_coefficient"]

    @staticmethod
    def _default_config() -> Dict:
        return {
            "name": "GSLV-MkIII",
            "mass": {"dry": 25000, "propellant": 200000, "payload": 4000},
            "inertia": [[2e6, 0, 0], [0, 2e6, 0], [0, 0, 5e4]],
            "geometry": {"length": 43.0, "diameter": 4.0},
            "propulsion": {"thrust": 5e6, "specific_impulse": 270, "burn_time": 120},
            "aerodynamics": {"drag_coefficient": 0.3}
        }

    def get_mass(self, t: float) -> float:
        if t < self.burn_time:
            mdot = self.thrust_max / (self.isp * AtmosphericModel.g0)
            return self.m_dry + self.m_payload + max(0.0, self.m_prop - mdot * t)
        return self.m_dry + self.m_payload

    def get_thrust(self, t: float) -> float:
        return self.thrust_max if t < self.burn_time else 0.0


# ==========================================================
# ROCKET KINEMATICS & DYNAMICS (6-DOF)
# ==========================================================
class RocketKinematics:
    def __init__(self, vehicle: RocketVehicle, launch_site: Dict[str, float]):
        self.vehicle = vehicle

        self.mu = 3.986004418e14
        self.R_earth = 6378137.0
        self.omega_earth = 7.2921159e-5

        self.state0 = self._initialize_state(launch_site)

    # ------------------------------------------------------
    def _initialize_state(self, site: Dict[str, float]) -> np.ndarray:
        lat = np.radians(site["latitude"])
        lon = np.radians(site["longitude"])
        alt = site["altitude"]

        r = (self.R_earth + alt) * np.array([
            np.cos(lat) * np.cos(lon),
            np.cos(lat) * np.sin(lon),
            np.sin(lat)
        ])

        v = np.cross([0, 0, self.omega_earth], r)

        # Align body +X with radial direction (vertical launch)
        x_b = r / np.linalg.norm(r)
        y_b = np.cross([0, 0, 1], x_b)
        y_b /= np.linalg.norm(y_b)
        z_b = np.cross(x_b, y_b)

        C_ib = np.column_stack([x_b, y_b, z_b])

        q0 = 0.5 * np.sqrt(1 + np.trace(C_ib))
        q1 = (C_ib[2,1] - C_ib[1,2]) / (4*q0)
        q2 = (C_ib[0,2] - C_ib[2,0]) / (4*q0)
        q3 = (C_ib[1,0] - C_ib[0,1]) / (4*q0)

        q = np.array([q0, q1, q2, q3])
        w = np.zeros(3)

        return np.hstack([r, v, q, w])

    # ------------------------------------------------------
    @staticmethod
    def quat_to_dcm(q: np.ndarray) -> np.ndarray:
        q0, q1, q2, q3 = q
        return np.array([
            [1 - 2*(q2**2 + q3**2), 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2)],
            [2*(q1*q2 + q0*q3), 1 - 2*(q1**2 + q3**2), 2*(q2*q3 - q0*q1)],
            [2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), 1 - 2*(q1**2 + q2**2)]
        ])

    # ------------------------------------------------------
    def dynamics(self, t: float, y: np.ndarray) -> np.ndarray:
        r, v = y[0:3], y[3:6]
        q, w = y[6:10], y[10:13]
        q /= np.linalg.norm(q)

        m = self.vehicle.get_mass(t)

        # Thrust (body → inertial)
        T_body = np.array([self.vehicle.get_thrust(t), 0.0, 0.0])
        C_bi = self.quat_to_dcm(q)
        thrust = C_bi @ T_body

        alt = np.linalg.norm(r) - self.R_earth
        atm = AtmosphericModel.get_properties(alt)

        vmag = np.linalg.norm(v)
        if vmag > 1e-3:
            drag = -0.5 * atm["density"] * vmag**2 * self.vehicle.cd \
                   * self.vehicle.reference_area * (v / vmag)
        else:
            drag = np.zeros(3)

        gravity = -self.mu * r / np.linalg.norm(r)**3
        accel = (thrust + drag) / m + gravity

        qdot = np.zeros(4)
        wdot = np.zeros(3)

        return np.hstack([v, accel, qdot, wdot])

    # ------------------------------------------------------
    def simulate(self, duration: float = 150.0, dt: float = 0.1) -> Dict[str, np.ndarray]:
        t_eval = np.arange(0, duration + dt, dt)

        sol = solve_ivp(
            self.dynamics,
            (0, duration),
            self.state0,
            t_eval=t_eval,
            rtol=1e-6,
            atol=1e-9,
            max_step=0.5
        )

        r = sol.y[0:3].T
        v = sol.y[3:6].T

        altitude = np.linalg.norm(r, axis=1) - self.R_earth
        speed = np.linalg.norm(v, axis=1)

        mach = np.zeros_like(speed)
        qdyn = np.zeros_like(speed)

        for i in range(len(altitude)):
            atm = AtmosphericModel.get_properties(altitude[i])
            mach[i] = speed[i] / atm["speed_of_sound"]
            qdyn[i] = 0.5 * atm["density"] * speed[i]**2

        return {
            "time": sol.t,
            "altitude": altitude,
            "speed": speed,
            "mach": mach,
            "dynamic_pressure": qdyn
        }

