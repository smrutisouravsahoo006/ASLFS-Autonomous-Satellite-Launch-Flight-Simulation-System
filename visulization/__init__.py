"""
visualization
=============

Flight trajectory plotting and visualization.

Modules:
  - trajectory_plotter: TrajectoryPlotter for generating plots

Classes:
  - TrajectoryPlotter: Multi-panel dashboard plots
"""

try:
    from .trajectory_plotter import TrajectoryVisualizer
    AVAILABLE = True
except ImportError:
    AVAILABLE = False
    TrajectoryPlotter = None

__all__ = [
    'Trajectoryvisualizer',
    'AVAILABLE',
]


# Convenience functions
def quick_plot(results, vehicle_name="Rocket", save_path=None):
    """
    Quickly generate standard dashboard plot.
    
    Args:
        results: Simulation results dictionary
        vehicle_name: Name to display on plot
        save_path: Optional path to save PNG
    
    Example:
        >>> from ASLFS.visualization import quick_plot
        >>> quick_plot(results, "PSLV-C58", "dashboard.png")
    """
    if not AVAILABLE:
        raise ImportError("trajectory_plotter module not available")
    
    plotter = TrajectoryPlotter(results, vehicle_name)
    plotter.plot_telemetry_dashboard(save_path=save_path)