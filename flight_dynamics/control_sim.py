import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

class FlightPhase(Enum):
    """Flight phase enumeration"""
    PRELAUNCH = 0
    LIFTOFF = 1
    VERTICAL_ASCENT = 2
    PITCH_OVER = 3
    GRAVITY_TURN = 4
    MECO = 5
    COAST = 6
    SECOND_STAGE = 7
    ORBITAL = 8


@dataclass
class PIDGains:
    """PID controller gains"""
    kp: float = 0.5
    ki: float = 0.01
    kd: float = 0.1


class PIDController:
    def __init__(
        self,
        kp: float = 1.0,
        ki: float = 0.1,
        kd: float = 0.05,
        dt: float = 0.01,
        output_min: float = -1e6,
        output_max: float = 1e6,
        integral_max: float = 1e6
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.output_min = output_min
        self.output_max = output_max
        self.integral_max = integral_max
        
        # Internal state
        self.integral = 0.0
        self.prev_error = 0.0
        
    def update(self, setpoint: float, measured: float) -> float:
        # Error
        error = setpoint - measured
        
        # Proportional term
        p_term = self.kp * error
        
        # Integral term with clamping
        self.integral += error * self.dt
        self.integral = np.clip(self.integral, -self.integral_max, self.integral_max)
        i_term = self.ki * self.integral
        
        # Derivative term
        d_term = self.kd * (error - self.prev_error) / self.dt
        self.prev_error = error
        
        # Sum and saturate
        output_unconstrained = p_term + i_term + d_term
        output = np.clip(output_unconstrained, self.output_min, self.output_max)
        
        # Back-calculation anti-windup
        if output != output_unconstrained and abs(self.ki) > 1e-10:
            excess = output_unconstrained - output
            self.integral -= excess / self.ki
        
        return output
    
    def reset(self):
        """Reset controller state"""
        self.integral = 0.0
        self.prev_error = 0.0
    
    def set_gains(self, kp: float, ki: float, kd: float):
        """Update controller gains"""
        self.kp = kp
        self.ki = ki
        self.kd = kd


class Quaternion:
    def __init__(self, w: float = 1.0, x: float = 0.0, 
                 y: float = 0.0, z: float = 0.0):
        """Initialize quaternion"""
        self.w = w
        self.x = x
        self.y = y
        self.z = z
    
    @property
    def array(self) -> np.ndarray:
        """Return as numpy array"""
        return np.array([self.w, self.x, self.y, self.z])
    
    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'Quaternion':
        """Create from numpy array"""
        return cls(arr[0], arr[1], arr[2], arr[3])
    
    def __mul__(self, other: 'Quaternion') -> 'Quaternion':
        w = self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z
        x = self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y
        y = self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x
        z = self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w
        
        return Quaternion(w, x, y, z)
    
    def conjugate(self) -> 'Quaternion':
        return Quaternion(self.w, -self.x, -self.y, -self.z)
    
    def norm(self) -> float:
        return np.sqrt(self.w**2 + self.x**2 + self.y**2 + self.z**2)
    
    def normalize(self) -> 'Quaternion':
        """Return normalized quaternion"""
        n = self.norm()
        if n > 1e-10:
            return Quaternion(self.w/n, self.x/n, self.y/n, self.z/n)
        return Quaternion(1, 0, 0, 0)
    
    def to_angle_axis(self) -> np.ndarray:
        """
        Convert to angle-axis representation
        
        Returns:
            angle_axis: Vector [θ*nx, θ*ny, θ*nz]
        
        Where:
            θ = 2*arccos(w)
            n̂ = [x, y, z] / sin(θ/2)
        """
        angle = 2.0 * np.arccos(np.clip(self.w, -1.0, 1.0))
        sin_half = np.sin(angle / 2.0)
        
        if abs(sin_half) < 1e-6:
            return np.zeros(3)
        
        axis = np.array([self.x, self.y, self.z]) / sin_half
        return angle * axis
    
    @classmethod
    def from_angle_axis(cls, angle_axis: np.ndarray) -> 'Quaternion':
        """
        Create quaternion from angle-axis
        
        Args:
            angle_axis: Vector [θ*nx, θ*ny, θ*nz]
        
        Returns:
            q: Quaternion
        """
        angle = np.linalg.norm(angle_axis)
        if angle < 1e-6:
            return cls(1, 0, 0, 0)
        
        axis = angle_axis / angle
        half_angle = angle / 2.0
        sin_half = np.sin(half_angle)
        
        return cls(
            np.cos(half_angle),
            axis[0] * sin_half,
            axis[1] * sin_half,
            axis[2] * sin_half
        )
    
    @classmethod
    def from_euler(cls, roll: float, pitch: float, yaw: float) -> 'Quaternion':
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        
        return cls(w, x, y, z)
    
    def to_dcm(self) -> np.ndarray:
        w, x, y, z = self.w, self.x, self.y, self.z
        
        C = np.array([
            [1-2*(y*y+z*z),   2*(x*y-w*z),     2*(x*z+w*y)],
            [2*(x*y+w*z),     1-2*(x*x+z*z),   2*(y*z-w*x)],
            [2*(x*z-w*y),     2*(y*z+w*x),     1-2*(x*x+y*y)]
        ])
        
        return C
    
    def to_euler(self) -> Tuple[float, float, float]:
        w, x, y, z = self.w, self.x, self.y, self.z
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)
        else:
            pitch = np.arcsin(sinp)
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        return roll, pitch, yaw


class AttitudeController:
    def __init__(
        self,
        dt: float = 0.01,
        max_gimbal_angle: float = np.radians(6)
    ):
        self.dt = dt
        self.max_gimbal_angle = max_gimbal_angle
        
        # PID controllers for each axis
        self.pid_roll = PIDController(0.5, 0.01, 0.1, dt, 
                                      -max_gimbal_angle, max_gimbal_angle)
        self.pid_pitch = PIDController(0.5, 0.01, 0.1, dt,
                                       -max_gimbal_angle, max_gimbal_angle)
        self.pid_yaw = PIDController(0.5, 0.01, 0.1, dt,
                                     -max_gimbal_angle, max_gimbal_angle)
        
        self.current_phase = FlightPhase.PRELAUNCH
    
    def compute_control(
        self,
        q_desired: Quaternion,
        q_current: Quaternion,
        omega_body: np.ndarray
    ) -> np.ndarray:
        """
        Compute gimbal commands from attitude error
        
        Args:
            q_desired: Desired orientation quaternion
            q_current: Current orientation quaternion
            omega_body: Current angular velocity (body frame) [rad/s]
        
        Returns:
            gimbal_cmd: [pitch_gimbal, yaw_gimbal] in radians
        """
        # Error quaternion: q_e = q_d ⊗ q_c*
        q_error = q_desired * q_current.conjugate()
        q_error = q_error.normalize()
        
        # Convert to angle-axis error
        error_angle_axis = q_error.to_angle_axis()
        
        # Extract errors
        roll_error = error_angle_axis[0]
        pitch_error = error_angle_axis[1]
        yaw_error = error_angle_axis[2]
        
        # Update PIDs (setpoint = 0, measured = -error)
        roll_cmd = self.pid_roll.update(0.0, -roll_error)
        pitch_cmd = self.pid_pitch.update(0.0, -pitch_error)
        yaw_cmd = self.pid_yaw.update(0.0, -yaw_error)
        
        # Map to gimbal angles (TVC controls pitch and yaw)
        gimbal_cmd = np.array([pitch_cmd, yaw_cmd])
        
        # Saturate
        gimbal_cmd = np.clip(gimbal_cmd, -self.max_gimbal_angle, self.max_gimbal_angle)
        
        return gimbal_cmd
    
    def update_gains(self, phase: FlightPhase, dynamic_pressure: float):

        self.current_phase = phase
        
        # Determine gains based on phase
        if phase in [FlightPhase.LIFTOFF, FlightPhase.VERTICAL_ASCENT]:
            # Conservative gains during liftoff
            kp, ki, kd = 0.3, 0.005, 0.08
        
        elif phase in [FlightPhase.PITCH_OVER, FlightPhase.GRAVITY_TURN]:
            # Moderate gains, reduce during max-Q
            if dynamic_pressure > 30000:  # High Q
                kp, ki, kd = 0.2, 0.003, 0.05
            else:
                kp, ki, kd = 0.5, 0.01, 0.1
        
        elif phase in [FlightPhase.MECO, FlightPhase.COAST]:
            # Minimal control during coast
            kp, ki, kd = 0.1, 0.0, 0.02
        
        else:  # SECOND_STAGE, ORBITAL
            # Aggressive gains in thin atmosphere
            kp, ki, kd = 0.8, 0.02, 0.15
        
        # Update all PIDs
        self.pid_pitch.set_gains(kp, ki, kd)
        self.pid_yaw.set_gains(kp, ki, kd)
        self.pid_roll.set_gains(kp * 0.5, ki * 0.5, kd * 0.5)  # Roll less critical
    
    def reset(self):
        """Reset controller state"""
        self.pid_roll.reset()
        self.pid_pitch.reset()
        self.pid_yaw.reset()


class GuidanceComputer:
    """
    Trajectory guidance computer
    
    Generates desired attitude and throttle commands
    """
    
    def __init__(
        self,
        target_position: np.ndarray,
        target_velocity: np.ndarray
    ):
        """
        Initialize guidance
        
        Args:
            target_position: Target position (ECI) [m]
            target_velocity: Target velocity (ECI) [m/s]
        """
        self.target_position = target_position
        self.target_velocity = target_velocity
        self.launch_time = 0.0
    
    def get_pitch_angle(self, time: float) -> float:
        """
        Pitch-over profile
        
        Typical trajectory:
        t = 0-10s:   Vertical (0°)
        t = 10-30s:  Pitch-over (0° → 45°)
        t = 30-120s: Maintain (45°)
        
        Uses smoothstep interpolation
        
        Args:
            time: Time since launch (s)
        
        Returns:
            pitch: Desired pitch angle (radians)
        """
        if time < 10.0:
            return 0.0  # Vertical
        
        elif time < 30.0:
            # Smoothstep from 0° to 45°
            t_norm = (time - 10.0) / 20.0
            smooth = t_norm * t_norm * (3.0 - 2.0 * t_norm)
            return np.radians(45.0) * smooth
        
        else:
            return np.radians(45.0)
    
    def get_desired_attitude(
        self,
        time: float,
        position: np.ndarray,
        velocity: np.ndarray
    ) -> Quaternion:
        """
        Compute desired quaternion for given time
        
        Args:
            time: Time since launch (s)
            position: Current position (ECI) [m]
            velocity: Current velocity (ECI) [m/s]
        
        Returns:
            q_desired: Desired attitude quaternion
        """
        pitch = self.get_pitch_angle(time)
        roll = 0.0
        yaw = 0.0
        
        # For gravity turn phase, align with velocity vector
        if time > 30.0 and np.linalg.norm(velocity) > 100.0:
            vel_unit = velocity / np.linalg.norm(velocity)
            
            # Compute pitch and yaw from velocity vector
            pitch = np.arcsin(-vel_unit[2])
            yaw = np.arctan2(vel_unit[1], vel_unit[0])
        
        return Quaternion.from_euler(roll, pitch, yaw)
    
    def get_throttle(
        self,
        time: float,
        altitude: float,
        dynamic_pressure: float
    ) -> float:
        """
        Throttle command
        
        Args:
            time: Time since launch (s)
            altitude: Current altitude (m)
            dynamic_pressure: Current Q (Pa)
        
        Returns:
            throttle: Throttle setting [0, 1]
        """
        # Reduce throttle during max-Q
        if dynamic_pressure > 35000 and altitude < 15000:
            return 0.65  # 65% throttle
        
        return 1.0  # Full throttle


@dataclass
class ControlOutput:
    """Control system output"""
    throttle: float
    gimbal_pitch: float
    gimbal_yaw: float


class FlightControlSystem:
    """
    Integrated flight control system
    
    Combines:
    - Attitude controller
    - Guidance computer
    - Gain scheduling
    """
    
    def __init__(
        self,
        dt: float,
        target_position: np.ndarray,
        target_velocity: np.ndarray
    ):
        """
        Initialize FCS
        
        Args:
            dt: Control time step (s)
            target_position: Target position [m]
            target_velocity: Target velocity [m/s]
        """
        self.dt = dt
        self.time = 0.0
        self.phase = FlightPhase.PRELAUNCH
        
        self.attitude_controller = AttitudeController(dt)
        self.guidance = GuidanceComputer(target_position, target_velocity)
    
    def update(
        self,
        state: np.ndarray,
        altitude: float,
        dynamic_pressure: float
    ) -> ControlOutput:
        """
        Main control loop
        
        Args:
            state: Vehicle state [pos(3), vel(3), quat(4), omega(3)]
            altitude: Current altitude (m)
            dynamic_pressure: Current Q (Pa)
        
        Returns:
            control: Control commands
        """
        # Extract state
        position = state[0:3]
        velocity = state[3:6]
        q_current = Quaternion.from_array(state[6:10])
        omega = state[10:13]
        
        # Update flight phase
        self._update_phase(self.time, altitude, np.linalg.norm(velocity))
        
        # Update controller gains
        self.attitude_controller.update_gains(self.phase, dynamic_pressure)
        
        # Get desired attitude from guidance
        q_desired = self.guidance.get_desired_attitude(self.time, position, velocity)
        
        # Compute attitude control
        gimbal = self.attitude_controller.compute_control(q_desired, q_current, omega)
        
        # Get throttle command
        throttle = self.guidance.get_throttle(self.time, altitude, dynamic_pressure)
        
        # Advance time
        self.time += self.dt
        
        return ControlOutput(
            throttle=throttle,
            gimbal_pitch=gimbal[0],
            gimbal_yaw=gimbal[1]
        )
    
    def _update_phase(self, t: float, alt: float, speed: float):
        """Determine current flight phase"""
        if t < 0.1:
            self.phase = FlightPhase.PRELAUNCH
        elif t < 10.0:
            self.phase = FlightPhase.LIFTOFF
        elif t < 30.0:
            self.phase = FlightPhase.PITCH_OVER
        elif t < 120.0:
            self.phase = FlightPhase.GRAVITY_TURN
        elif t < 125.0:
            self.phase = FlightPhase.MECO
        elif alt > 100000 and speed > 7000:
            self.phase = FlightPhase.ORBITAL
        else:
            self.phase = FlightPhase.SECOND_STAGE


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("Flight Control System - Python Implementation")
    print("="*80)
    
    # Test 1: PID Controller
    print("\n1. Testing PID Controller...")
    pid = PIDController(kp=1.0, ki=0.1, kd=0.05, dt=0.01)
    
    setpoint = 10.0
    measured = 0.0
    
    for i in range(100):
        control = pid.update(setpoint, measured)
        measured += control * 0.01  # Simple plant
        
        if i % 20 == 0:
            print(f"  t={i*0.01:.2f}s: error={setpoint-measured:.4f}, control={control:.4f}")
    
    # Test 2: Quaternion Math
    print("\n2. Testing Quaternion Math...")
    q1 = Quaternion.from_euler(0.1, 0.2, 0.3)
    print(f"  Quaternion from Euler(0.1, 0.2, 0.3): {q1.array}")
    
    angle_axis = q1.to_angle_axis()
    print(f"  Angle-axis: {angle_axis}")
    
    q2 = q1.conjugate()
    q_identity = q1 * q2
    print(f"  q * q* = {q_identity.array} (should be ≈ [1, 0, 0, 0])")
    
    # Test 3: Attitude Controller
    print("\n3. Testing Attitude Controller...")
    controller = AttitudeController(dt=0.01)
    
    q_desired = Quaternion.from_euler(0, np.radians(10), 0)  # 10° pitch
    q_current = Quaternion(1, 0, 0, 0)  # Identity
    omega = np.array([0, 0, 0])
    
    gimbal = controller.compute_control(q_desired, q_current, omega)
    print(f"  Desired pitch: 10°, Gimbal command: {np.degrees(gimbal[0]):.2f}° pitch")
    
    # Test 4: Full Flight Control System
    print("\n4. Testing Flight Control System...")
    target_pos = np.array([0, 0, 600000])  # 600 km altitude
    target_vel = np.array([0, 7500, 0])    # Orbital velocity
    
    fcs = FlightControlSystem(0.01, target_pos, target_vel)
    
    # Simulate state
    state = np.zeros(13)
    state[0:3] = [6378137, 0, 0]  # On surface
    state[6] = 1.0  # Identity quaternion
    
    for i in range(50):
        t = i * 0.1
        altitude = 1000 * t
        q_dyn = 20000
        
        control = fcs.update(state, altitude, q_dyn)
        
        if i % 10 == 0:
            print(f"  t={t:.1f}s: throttle={control.throttle:.2f}, "
                  f"pitch={np.degrees(control.gimbal_pitch):.2f}°, "
                  f"yaw={np.degrees(control.gimbal_yaw):.2f}°")
    
    print("\n" + "="*80)
    print("All tests complete!")
    print("="*80)
