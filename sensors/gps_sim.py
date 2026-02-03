import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from enum import Enum

class GPSFixType(Enum):
    NO_FIX = 0
    GPS_FIX = 1
    DGPS_FIX = 2
    RTK_FLOAT = 3
    RTK_FIXED = 4

@dataclass
class GPSData:
    latitude: float
    longitude: float
    altitude: float
    velocity_ned: np.ndarray
    num_satellites: int
    hdop: float
    vdop: float
    fix_type: GPSFixType
    timestamp: float

class GPSReceiver:
    EARTH_RADIUS = 6371000.0      # mean Earth radius
    EARTH_A = 6378137.0           # WGS84 semi-major
    EARTH_B = 6356752.314245      # WGS84 semi-minor
    EARTH_F = 1/298.257223563     # flattening

    def __init__(self,
                 sampling_rate: float = 10.0,
                 position_noise_std: float = 2.5,
                 altitude_noise_std: float = 5.0,
                 velocity_noise_std: float = 0.1,
                 startup_time: float = 30.0,
                 min_satellites: int = 4,
                 max_satellites: int = 12,
                 reference_lat: float = 0.0,
                 reference_lon: float = 0.0):
        self.sampling_rate = sampling_rate
        self.dt = 1.0 / sampling_rate
        self.position_noise_std = position_noise_std
        self.altitude_noise_std = altitude_noise_std
        self.velocity_noise_std = velocity_noise_std
        self.startup_time = startup_time
        self.min_satellites = min_satellites
        self.max_satellites = max_satellites

        self.ref_lat = reference_lat
        self.ref_lon = reference_lon

        self.sim_start_time: Optional[float] = None
        self.fix_acquired = False
        self.num_satellites = 0

        # Random errors
        self.multipath_error = np.zeros(3)
        self.ionospheric_delay = 0.0

    # --- Coordinate conversions ---
    def _lla_to_ecef(self, lat: float, lon: float, alt: float) -> np.ndarray:
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        N = self.EARTH_A / np.sqrt(1 - (2*self.EARTH_F - self.EARTH_F**2) * np.sin(lat_rad)**2)
        x = (N + alt) * np.cos(lat_rad) * np.cos(lon_rad)
        y = (N + alt) * np.cos(lat_rad) * np.sin(lon_rad)
        z = (N * (1 - (2*self.EARTH_F - self.EARTH_F**2)) + alt) * np.sin(lat_rad)
        return np.array([x, y, z])

    def _ecef_to_lla(self, ecef: np.ndarray) -> Tuple[float, float, float]:
        x, y, z = ecef
        lon = np.arctan2(y, x)
        p = np.sqrt(x**2 + y**2)
        lat = np.arctan2(z, p * (1 - (2*self.EARTH_F - self.EARTH_F**2)))
        for _ in range(5):
            N = self.EARTH_A / np.sqrt(1 - (2*self.EARTH_F - self.EARTH_F**2) * np.sin(lat)**2)
            alt = p / np.cos(lat) - N
            lat = np.arctan2(z, p * (1 - (2*self.EARTH_F - self.EARTH_F**2) * N / (N + alt)))
        return np.degrees(lat), np.degrees(lon), alt

    # --- Dilution of precision ---
    def _calculate_dop(self, num_satellites: int) -> Tuple[float, float]:
        if num_satellites < 4:
            return 99.9, 99.9
        elif num_satellites < 6:
            hdop = 3.0 + np.random.randn() * 0.5
            vdop = 4.0 + np.random.randn() * 0.5
        elif num_satellites < 8:
            hdop = 1.5 + np.random.randn() * 0.3
            vdop = 2.0 + np.random.randn() * 0.3
        else:
            hdop = 0.8 + np.random.randn() * 0.2
            vdop = 1.2 + np.random.randn() * 0.2
        return hdop, vdop

    # --- Satellite visibility simulation ---
    def _simulate_satellite_visibility(self, timestamp: float, altitude: float):
        base = self.min_satellites
        bonus = int(min(4, altitude / 5000.0))
        variation = int(2 * np.sin(timestamp / 60.0))
        self.num_satellites = np.clip(base + bonus + variation, self.min_satellites, self.max_satellites)

    # --- Public API ---
    def set_reference_position(self, lat: float, lon: float):
        self.ref_lat = lat
        self.ref_lon = lon

    def read(self,
             true_lat: float,
             true_lon: float,
             true_alt: float,
             true_velocity_ned: np.ndarray,
             timestamp: float) -> Optional[GPSData]:

        # Initialize simulation start time
        if self.sim_start_time is None:
            self.sim_start_time = timestamp

        # Startup delay
        if timestamp - self.sim_start_time < self.startup_time:
            self.fix_acquired = False
            return None

        self.fix_acquired = True
        self._simulate_satellite_visibility(timestamp, true_alt)

        if self.num_satellites < self.min_satellites:
            return None

        hdop, vdop = self._calculate_dop(self.num_satellites)

        # Occasionally add multipath/ionospheric errors
        if np.random.rand() < 0.01:
            self.multipath_error = np.random.randn(3) * 2.0
            self.ionospheric_delay = np.random.randn() * 3.0

        # True position in ECEF
        true_ecef = self._lla_to_ecef(true_lat, true_lon, true_alt)

        # Construct NED basis vectors
        lat_rad = np.radians(true_lat)
        lon_rad = np.radians(true_lon)
        north_ecef = np.array([-np.sin(lat_rad)*np.cos(lon_rad),
                               -np.sin(lat_rad)*np.sin(lon_rad),
                                np.cos(lat_rad)])
        east_ecef = np.array([-np.sin(lon_rad),
                               np.cos(lon_rad),
                               0.0])
        down_ecef = -np.array([north_ecef, east_ecef]).sum(axis=0)
        down_ecef = np.array([0, 0, -1])  # simple approximation

        # Add random noise
        horiz_noise = np.random.randn(2) * self.position_noise_std * hdop
        vert_noise = np.random.randn() * self.altitude_noise_std * vdop
        position_error = (horiz_noise[0] * north_ecef +
                          horiz_noise[1] * east_ecef +
                          vert_noise * down_ecef +
                          self.multipath_error +
                          self.ionospheric_delay * down_ecef)

        measured_ecef = true_ecef + position_error
        measured_lat, measured_lon, measured_alt = self._ecef_to_lla(measured_ecef)

        # Add velocity noise
        measured_velocity = true_velocity_ned + np.random.randn(3) * self.velocity_noise_std

        # Determine fix type
        if hdop < 1.0:
            fix_type = GPSFixType.RTK_FIXED
        elif hdop < 2.0:
            fix_type = GPSFixType.DGPS_FIX
        else:
            fix_type = GPSFixType.GPS_FIX

        return GPSData(
            latitude=measured_lat,
            longitude=measured_lon,
            altitude=measured_alt,
            velocity_ned=measured_velocity,
            num_satellites=self.num_satellites,
            hdop=hdop,
            vdop=vdop,
            fix_type=fix_type,
            timestamp=timestamp
        )

    def lla_to_local_ned(self, lat: float, lon: float, alt: float) -> np.ndarray:
        dlat = np.radians(lat - self.ref_lat)
        dlon = np.radians(lon - self.ref_lon)
        ref_lat_rad = np.radians(self.ref_lat)

        north = dlat * self.EARTH_RADIUS
        east = dlon * self.EARTH_RADIUS * np.cos(ref_lat_rad)
        down = -alt  # NED convention

        return np.array([north, east, down])

    def reset(self):
        self.sim_start_time = None
        self.fix_acquired = False
        self.num_satellites = 0
        self.multipath_error = np.zeros(3)
        self.ionospheric_delay = 0.0
if __name__=="__main__":
    import numpy as np
import matplotlib.pyplot as plt
from gps_sim import GPSReceiver  # assuming your class is saved as gps_sim.py

# --- Test parameters ---
ref_lat = 28.5729   # Example: Kennedy Space Center
ref_lon = -80.6490

gps = GPSReceiver(
    sampling_rate=10.0,
    position_noise_std=2.5,
    altitude_noise_std=5.0,
    velocity_noise_std=0.1,
    startup_time=5.0,   # seconds
    reference_lat=ref_lat,
    reference_lon=ref_lon
)

# Simulation parameters
duration = 60.0  # seconds
dt = 0.01
time = np.arange(0, duration, dt)

# Simple rocket trajectory
max_altitude = 5000.0  # meters
downrange = 3000.0      # meters

gps_readings = []
true_positions = []

for t in time:
    # Ascent phase
    progress = min(t / 10.0, 1.0)  # simple 10s ascent
    altitude = max_altitude * progress
    north = downrange * progress
    east = 50.0 * np.sin(t / 5.0)  # small lateral motion

    vn = downrange / 10.0
    ve = 50.0 / 5.0 * np.cos(t / 5.0)
    vd = max_altitude / 10.0

    velocity_ned = np.array([vn, ve, vd])
    
    # Convert to LLA
    lat = ref_lat + north / gps.EARTH_RADIUS * 180.0 / np.pi
    lon = ref_lon + east / (gps.EARTH_RADIUS * np.cos(np.radians(ref_lat))) * 180.0 / np.pi

    true_positions.append((north, east, altitude))

    # Read GPS at GPS update rate
    if len(gps_readings) == 0 or t - gps_readings[-1]['time'] >= gps.dt:
        data = gps.read(lat, lon, altitude, velocity_ned, t)
        if data:
            ned = gps.lla_to_local_ned(data.latitude, data.longitude, data.altitude)
            gps_readings.append({
                'time': t,
                'north': ned[0],
                'east': ned[1],
                'down': ned[2],
                'alt': data.altitude,
                'lat': data.latitude,
                'lon': data.longitude,
                'sats': data.num_satellites,
                'hdop': data.hdop
            })

# --- Plot results ---
true_north, true_east, true_alt = zip(*true_positions)
gps_north = [r['north'] for r in gps_readings]
gps_east = [r['east'] for r in gps_readings]
gps_alt = [r['alt'] for r in gps_readings]
gps_time = [r['time'] for r in gps_readings]
gps_sats = [r['sats'] for r in gps_readings]

plt.figure(figsize=(12, 8))

# 3D trajectory
ax1 = plt.subplot(221, projection='3d')
ax1.plot(true_north, true_east, true_alt, 'b-', label='True', alpha=0.6)
ax1.scatter(gps_north, gps_east, gps_alt, c='r', s=10, label='GPS')
ax1.set_xlabel('North (m)')
ax1.set_ylabel('East (m)')
ax1.set_zlabel('Altitude (m)')
ax1.set_title('3D Trajectory')
ax1.legend()

# Altitude vs time
ax2 = plt.subplot(222)
ax2.plot(time, np.array(true_alt), 'b-', label='True')
ax2.scatter(gps_time, gps_alt, c='r', s=10, label='GPS')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Altitude (m)')
ax2.set_title('Altitude Profile')
ax2.legend()
ax2.grid(True)

# Satellite count
ax3 = plt.subplot(223)
ax3.plot(gps_time, gps_sats, 'g-')
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Number of Satellites')
ax3.set_title('Satellite Visibility')
ax3.grid(True)

# Top-down view
ax4 = plt.subplot(224)
ax4.plot(true_north, true_east, 'b-', label='True')
ax4.scatter(gps_north, gps_east, c='r', s=10, label='GPS')
ax4.set_xlabel('North (m)')
ax4.set_ylabel('East (m)')
ax4.set_title('Ground Track (Top View)')
ax4.axis('equal')
ax4.legend()

plt.tight_layout()
plt.show()
