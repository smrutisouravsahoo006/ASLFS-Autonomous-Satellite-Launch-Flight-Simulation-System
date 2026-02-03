"""
flight_dynamics
===============

Rocket physics and dynamics simulation.

Modules:
  - rocket_dynamics: 6-DOF kinematics, atmospheric model, vehicle configuration
  - control_sim: Flight control systems and guidance algorithms

Classes:
  - RocketVehicle: Vehicle configuration and mass properties
  - RocketKinematics: 6-DOF dynamics simulation
  - AtmosphericModel: ISA atmosphere model
"""

from rocket_dynamics import (
    RocketVehicle,
    RocketKinematics,
    AtmosphericModel
)

# Import control system if available
try:
    from control_sim import FlightControlSystem
    CONTROL_AVAILABLE = True
except ImportError:
    CONTROL_AVAILABLE = False
    FlightControlSystem = None

__all__ = [
    'RocketVehicle',
    'RocketKinematics',
    'AtmosphericModel',
    'FlightControlSystem',
    'CONTROL_AVAILABLE',
]


# Convenience functions
def create_default_vehicle():
    """Create GSLV Mk-III vehicle with default configuration"""
    return RocketVehicle()


def create_pslv():
    """Create PSLV vehicle configuration"""
    return RocketVehicle()  # TODO: Add PSLV-specific config


def create_gslv():
    """Create GSLV vehicle configuration"""
    return RocketVehicle()  # TODO: Add GSLV-specific config


def get_atmospheric_properties(altitude):
    """
    Get atmospheric properties at given altitude.
    
    Args:
        altitude: Height above sea level (m)
    
    Returns:
        Dictionary with temperature, pressure, density, speed_of_sound
    
    Example:
        >>> from ASLFS.flight_dynamics import get_atmospheric_properties
        >>> atm = get_atmospheric_properties(5000)
        >>> print(f"Density at 5km: {atm['density']:.4f} kg/m³")
    """
    return AtmosphericModel.get_properties(altitude)