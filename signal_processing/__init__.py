"""
signal_processing
=================

Sensor fusion and state estimation algorithms.

Modules:
  - kalman_filter: Extended Kalman Filter for multi-sensor fusion

Classes:
  - ExtendedKalmanFilter: 16-state EKF (position, velocity, attitude, biases)
  - EKFConfig: Configuration parameters for the EKF
"""

try:
    from kalman_filter import ExtendedKalmanFilter, EKFConfig
    EKF_AVAILABLE = True
except ImportError:
    EKF_AVAILABLE = False
    ExtendedKalmanFilter = None
    EKFConfig = None

__all__ = [
    'ExtendedKalmanFilter',
    'EKFConfig',
    'EKF_AVAILABLE',
]


# Convenience functions
def create_ekf(custom_config=None):
    """
    Create Extended Kalman Filter with default or custom configuration.
    
    Args:
        custom_config: Optional EKFConfig instance
    
    Returns:
        ExtendedKalmanFilter instance
    
    Example:
        >>> from ASLFS.signal_processing import create_ekf
        >>> ekf = create_ekf()
        >>> ekf.predict(accel, gyro, dt=0.1)
    """
    if not EKF_AVAILABLE:
        raise ImportError("kalman_filter module not available")
    
    config = custom_config if custom_config else EKFConfig()
    return ExtendedKalmanFilter(config)


def create_high_precision_ekf():
    """Create EKF with tighter process noise for high-precision applications"""
    if not EKF_AVAILABLE:
        raise ImportError("kalman_filter module not available")
    
    config = EKFConfig()
    config.process_noise_pos = 0.01  # Tighter
    config.process_noise_vel = 0.1
    config.process_noise_att = 0.0001
    
    return ExtendedKalmanFilter(config)


def create_robust_ekf():
    """Create EKF with higher process noise for robustness to model errors"""
    if not EKF_AVAILABLE:
        raise ImportError("kalman_filter module not available")
    
    config = EKFConfig()
    config.process_noise_pos = 1.0  # More tolerant
    config.process_noise_vel = 2.0
    config.process_noise_att = 0.01
    
    return ExtendedKalmanFilter(config)