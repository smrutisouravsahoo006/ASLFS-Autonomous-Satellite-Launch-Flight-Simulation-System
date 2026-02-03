"""
sensor_suite.py
===============
Unified sensor suite combining all uploaded sensor modules:
  - gps_sim.py (GPSReceiver)
  - gyroscope_sim.py (Gyroscope)
  - imu_altimeter_sim.py (IMUsensor, BarometricAltimeter)

This provides a single interface for the simulation orchestrator.
"""

import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass, field


# =============================================================================
# Import your uploaded sensor modules
# =============================================================================
try:
    from gps_sim import GPSReceiver, GPSData, GPSFixType
    from gyroscope_sim import Gyroscope, GyroscopeData
    from imu_altimeter_sim import IMUsensor, IMUData, BarometricAltimeter, AltimeterData
    SENSORS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import sensor modules: {e}")
    print("Using stub implementations...")
    SENSORS_AVAILABLE = False
    
    # Minimal stubs if imports fail
    @dataclass
    class GPSData:
        latitude: float = 0.0
        longitude: float = 0.0
        altitude: float = 0.0
        velocity_ned: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    @dataclass
    class GyroscopeData:
        angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    @dataclass
    class IMUData:
        acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    @dataclass
    class AltimeterData:
        altitude: float = 0.0
        pressure: float = 101325.0


# =============================================================================
# Unified Reading
# =============================================================================
@dataclass
class CompleteSensorReading:
    """All sensor data at one timestamp"""
    timestamp: float
    gps: Optional[GPSData]
    gyro: GyroscopeData
    imu: Optional[IMUData]
    altimeter: Optional[AltimeterData]


# =============================================================================
# Integrated Sensor Suite
# =============================================================================
class IntegratedSensorSuite:
    """
    Complete sensor package for rocket flight.
    
    Combines:
      - GPS (10 Hz)
      - Gyroscope (100 Hz)
      - IMU accelerometer (100 Hz)
      - Barometric altimeter (50 Hz)
    
    Usage:
        sensors = IntegratedSensorSuite(launch_lat=13.72, launch_lon=80.23)
        reading = sensors.read_all(true_state, timestamp)
    """
    
    def __init__(self, 
                 launch_lat: float = 13.72,
                 launch_lon: float = 80.23,
                 launch_alt: float = 10.0):
        
        self.launch_lat = launch_lat
        self.launch_lon = launch_lon
        self.launch_alt = launch_alt
        
        if SENSORS_AVAILABLE:
            # GPS
            self.gps = GPSReceiver(
                sampling_rate=10.0,
                position_noise_std=2.5,
                altitude_noise_std=5.0,
                velocity_noise_std=0.1,
                startup_time=30.0,
                reference_lat=launch_lat,
                reference_lon=launch_lon
            )
            
            # Gyroscope
            self.gyro = Gyroscope(
                sampling_rate=100.0,
                noise_density=0.0001,
                bias_stability=0.001
            )
            
            # IMU (accelerometer)
            self.imu = IMUsensor(
                sampling_rate=100.0,
                noise_density=0.01,
                bias_stability=0.05
            )
            
            # Barometric Altimeter
            self.altimeter = BarometricAltimeter(
                ground_pressure=101325.0,
                sampling_rate=50.0,
                pressure_noise=10.0,
                altitude_noise=0.5
            )
            
            # Timing trackers
            self.last_imu_time = 0.0
            self.last_altimeter_time = 0.0
            self.imu_dt = 1.0 / 100.0
            self.altimeter_dt = 1.0 / 50.0
        else:
            # Stub mode
            self.gps = None
            self.gyro = None
            self.imu = None
            self.altimeter = None
    
    # -------------------------------------------------------------------------
    def read_all(self, 
                 true_state: Dict,
                 timestamp: float) -> CompleteSensorReading:
        """
        Read all sensors at current timestamp.
        
        Args:
            true_state: Dictionary with ground-truth values:
                {
                    'position': [x, y, z]  (ECEF m),
                    'velocity': [vx, vy, vz]  (ECEF m/s),
                    'angular_velocity': [wx, wy, wz]  (rad/s),
                    'acceleration': [ax, ay, az]  (body frame m/s²),
                    'altitude': float  (m above ground),
                    'latitude': float  (degrees),
                    'longitude': float  (degrees),
                }
            timestamp: Current simulation time (s)
        
        Returns:
            CompleteSensorReading with all sensor outputs
        """
        
        if not SENSORS_AVAILABLE:
            return CompleteSensorReading(
                timestamp=timestamp,
                gps=GPSData(),
                gyro=GyroscopeData(),
                imu=IMUData(),
                altimeter=AltimeterData()
            )
        
        # Extract state
        pos = true_state.get('position', np.zeros(3))
        vel = true_state.get('velocity', np.zeros(3))
        ang_vel = true_state.get('angular_velocity', np.zeros(3))
        accel = true_state.get('acceleration', np.zeros(3))
        alt = true_state.get('altitude', 0.0)
        lat = true_state.get('latitude', self.launch_lat)
        lon = true_state.get('longitude', self.launch_lon)
        
        # GPS (10 Hz, async)
        gps_data = self.gps.read(
            true_lat=lat,
            true_lon=lon,
            true_alt=alt,
            true_velocity_ned=vel,  # Assumes NED or converts internally
            timestamp=timestamp
        )
        
        # Gyroscope (100 Hz, always fires)
        gyro_data = self.gyro.read(
            true_angular_velocity=ang_vel,
            timestamp=timestamp
        )
        
        # IMU accelerometer (100 Hz, rate-limited)
        imu_data = None
        if timestamp - self.last_imu_time >= self.imu_dt:
            self.last_imu_time = timestamp
            imu_data = self.imu.read(
                true_acceleration=accel,
                timestamp=timestamp
            )
        
        # Barometric altimeter (50 Hz, rate-limited)
        alt_data = None
        if timestamp - self.last_altimeter_time >= self.altimeter_dt:
            self.last_altimeter_time = timestamp
            alt_data = self.altimeter.read(
                true_altitude=alt,
                timestamp=timestamp
            )
        
        return CompleteSensorReading(
            timestamp=timestamp,
            gps=gps_data,
            gyro=gyro_data,
            imu=imu_data,
            altimeter=alt_data
        )
    
    # -------------------------------------------------------------------------
    def reset(self):
        """Reset all sensors to initial state"""
        if not SENSORS_AVAILABLE:
            return
        
        self.gps.reset()
        self.gyro.reset()
        self.imu.reset()
        
        self.last_imu_time = 0.0
        self.last_altimeter_time = 0.0


# =============================================================================
# Test
# =============================================================================
if __name__ == "__main__":
    print("Testing IntegratedSensorSuite...")
    
    suite = IntegratedSensorSuite(
        launch_lat=13.72,
        launch_lon=80.23
    )
    
    # Fake state
    test_state = {
        'position': np.array([6378137.0, 0, 100.0]),
        'velocity': np.array([0, 50.0, 10.0]),
        'angular_velocity': np.array([0.01, 0.02, 0.03]),
        'acceleration': np.array([0, 0, 15.0]),
        'altitude': 100.0,
        'latitude': 13.72,
        'longitude': 80.23,
    }
    
    # Read sensors
    reading = suite.read_all(test_state, timestamp=1.0)
    
    print("\n✓ Sensor Reading:")
    print(f"  GPS: {reading.gps}")
    print(f"  Gyro: {reading.gyro}")
    print(f"  IMU: {reading.imu}")
    print(f"  Altimeter: {reading.altimeter}")