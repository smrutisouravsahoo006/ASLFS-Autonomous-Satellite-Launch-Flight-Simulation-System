"""
sensors
=======

Multi-sensor simulation suite for rocket flight.

Modules:
  - gps_sim: GPS receiver with multipath, ionospheric delay, and dropout
  - gyroscope_sim: 3-axis rate gyroscope with bias drift
  - imu_altimeter_sim: IMU accelerometer and barometric altimeter
  - sensor_suite: Unified interface combining all sensors

Classes:
  - GPSReceiver: GPS position and velocity measurements
  - Gyroscope: Angular velocity measurements
  - IMUsensor: 3-axis acceleration measurements
  - BarometricAltimeter: Pressure-based altitude
  - IntegratedSensorSuite: Combined sensor package
"""

# Import individual sensors
try:
    from .gps_sim import GPSReceiver, GPSData, GPSFixType
    GPS_AVAILABLE = True
except ImportError:
    GPS_AVAILABLE = False
    GPSReceiver = None
    GPSData = None
    GPSFixType = None

try:
    from .gyroscope_sim import Gyroscope, GyroscopeData
    GYRO_AVAILABLE = True
except ImportError:
    GYRO_AVAILABLE = False
    Gyroscope = None
    GyroscopeData = None

try:
    from .imu_altimeter_sim import (
        IMUsensor,
        IMUData,
        BarometricAltimeter,
        AltimeterData,
        CombinedIMUAltimeter
    )
    IMU_AVAILABLE = True
except ImportError:
    IMU_AVAILABLE = False
    IMUsensor = None
    IMUData = None
    BarometricAltimeter = None
    AltimeterData = None
    CombinedIMUAltimeter = None

# Import unified suite
try:
    from .sensor_suite import IntegratedSensorSuite, CompleteSensorReading
    SUITE_AVAILABLE = True
except ImportError:
    SUITE_AVAILABLE = False
    IntegratedSensorSuite = None
    CompleteSensorReading = None


__all__ = [
    # Individual sensors
    'GPSReceiver',
    'GPSData',
    'GPSFixType',
    'Gyroscope',
    'GyroscopeData',
    'IMUsensor',
    'IMUData',
    'BarometricAltimeter',
    'AltimeterData',
    'CombinedIMUAltimeter',
    
    # Integrated suite
    'IntegratedSensorSuite',
    'CompleteSensorReading',
    
    # Availability flags
    'GPS_AVAILABLE',
    'GYRO_AVAILABLE',
    'IMU_AVAILABLE',
    'SUITE_AVAILABLE',
]


# Convenience functions
def create_sensor_suite(launch_lat=13.72, launch_lon=80.23):
    """
    Create integrated sensor suite with default configuration.
    
    Args:
        launch_lat: Launch site latitude (degrees)
        launch_lon: Launch site longitude (degrees)
    
    Returns:
        IntegratedSensorSuite instance
    
    Example:
        >>> from ASLFS.sensors import create_sensor_suite
        >>> sensors = create_sensor_suite(launch_lat=28.5, launch_lon=-80.6)
    """
    if not SUITE_AVAILABLE:
        raise ImportError("sensor_suite module not available")
    
    return IntegratedSensorSuite(
        launch_lat=launch_lat,
        launch_lon=launch_lon
    )


def get_sensor_availability():
    """Return dictionary of sensor availability"""
    return {
        'GPS': GPS_AVAILABLE,
        'Gyroscope': GYRO_AVAILABLE,
        'IMU': IMU_AVAILABLE,
        'IntegratedSuite': SUITE_AVAILABLE,
    }