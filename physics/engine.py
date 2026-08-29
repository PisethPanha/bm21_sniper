"""
Physics Engine for Flight Trajectory Simulation
Uses RK4 solver to model rocket dynamics (gravity, drag, thrust).
"""
import numpy as np
from scipy.integrate import solve_ivp

class FlightTrajectoryEngine:
    def __init__(self, m_initial=30.0, m_burnout=15.0, thrust_time=2.0, thrust_force=40000.0, cd=0.25, area=0.018):
        """
        Initialize the Flight Trajectory Engine.
        
        Args:
            m_initial (float): Initial launch mass (kg)
            m_burnout (float): Mass after propellant is expended (kg)
            thrust_time (float): Duration of the thrust phase (s)
            thrust_force (float): Constant thrust force during burn (N)
            cd (float): Drag coefficient
            area (float): Cross-sectional reference area (m^2)
        """
        self.m_initial = m_initial
        self.m_burnout = m_burnout
        self.thrust_time = thrust_time
        self.thrust_force = thrust_force
        self.cd = cd
        self.area = area
        self.g = 9.81  # Gravity acceleration (m/s^2)
        
    def _density(self, altitude):
        """
        Calculate atmospheric density based on a simple exponential atmosphere model.
        """
        # Limit altitude to avoid overflow or non-physical negative densities
        alt = max(0, altitude)
        return 1.225 * np.exp(-alt / 8500.0)
        
    def _mass(self, t):
        """Calculate the mass of the rocket at time t."""
        if t < self.thrust_time:
            return self.m_initial - (self.m_initial - self.m_burnout) * (t / self.thrust_time)
        return self.m_burnout
        
    def _derivatives(self, t, state, azimuth_rad, elevation_rad, wind_x, wind_y):
        """
        System of ODEs for the rocket's flight.
        state = [x, y, z, vx, vy, vz]
        """
        x, y, z, vx, vy, vz = state
        
        m = self._mass(t)
        
        # Thrust phase: Un-guided, assumed fixed launch orientation for simplicity
        if t <= self.thrust_time:
            Tx = self.thrust_force * np.cos(elevation_rad) * np.cos(azimuth_rad)
            Ty = self.thrust_force * np.cos(elevation_rad) * np.sin(azimuth_rad)
            Tz = self.thrust_force * np.sin(elevation_rad)
        else:
            Tx, Ty, Tz = 0.0, 0.0, 0.0
            
        # Altitude-dependent wind shear (Power Law profile)
        z_safe = max(1.0, z)
        wind_profile = (z_safe / 10.0) ** 0.14
        current_wind_x = wind_x * wind_profile
        current_wind_y = wind_y * wind_profile
        
        # Relative velocity vector (Wind affects aerodynamic drag)
        v_rel_x = vx - current_wind_x
        v_rel_y = vy - current_wind_y
        v_rel_z = vz
        
        v_rel_mag = np.sqrt(v_rel_x**2 + v_rel_y**2 + v_rel_z**2)
        rho = self._density(z)
        
        # Drag magnitude
        drag_mag = 0.5 * rho * (v_rel_mag**2) * self.cd * self.area
        
        if v_rel_mag > 0:
            Dx = -drag_mag * (v_rel_x / v_rel_mag)
            Dy = -drag_mag * (v_rel_y / v_rel_mag)
            Dz = -drag_mag * (v_rel_z / v_rel_mag)
        else:
            Dx, Dy, Dz = 0.0, 0.0, 0.0
            
        # Gravity
        Gx, Gy, Gz = 0.0, 0.0, -self.g * m
        
        # Accelerations
        ax = (Tx + Dx + Gx) / m
        ay = (Ty + Dy + Gy) / m
        az = (Tz + Dz + Gz) / m
        
        return [vx, vy, vz, ax, ay, az]

    def simulate_flight(self, azimuth_rad, elevation_rad, wind_vector, landing_z=0.0):
        """
        Simulate the flight of the rocket and return landing coordinates.
        
        Args:
            azimuth_rad (float): Launch azimuth in radians
            elevation_rad (float): Launch elevation in radians
            wind_vector (tuple): (wind_x, wind_y) in m/s
            landing_z (float): Elevation of the landing zone above sea level (m)
            
        Returns:
            tuple: (landing_x, landing_y, landing_z) or None if simulation invalid
        """
        # Initial state: x, y, z, vx, vy, vz
        initial_state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        wind_x, wind_y = wind_vector
        
        # Event 1: Rocket reaches the target landing_z on descent
        def event_landing(t, state):
            return state[2] - landing_z
        event_landing.terminal = True
        event_landing.direction = -1  # Trigger only when passing descending
        
        # Event 2: Rocket falls below safety threshold (e.g., missed landing_z)
        def event_ground(t, state):
            return state[2] - (-100.0)
        event_ground.terminal = True
        event_ground.direction = -1
        
        # We integrate up to 1000 seconds
        t_span = (0, 1000)
        
        sol = solve_ivp(
            fun=lambda t, s: self._derivatives(t, s, azimuth_rad, elevation_rad, wind_x, wind_y),
            t_span=t_span,
            y0=initial_state,
            method='DOP853', # High-precision solver
            events=[event_landing, event_ground],
            max_step=0.05, # Finer step for higher tracking precision
            rtol=1e-6,
            atol=1e-8
        )
        
        # Check if we successfully triggered event_landing (events[0])
        if len(sol.t_events[0]) > 0:
            final_state = sol.y[:, -1]
            return (float(final_state[0]), float(final_state[1]), float(final_state[2]))
        
        return None

    def simulate_flight_full_trajectory(self, azimuth_rad, elevation_rad, wind_vector, landing_z=0.0):
        """
        Simulate the flight and return the full 3D trajectory array.
        """
        initial_state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        wind_x, wind_y = wind_vector
        
        def event_landing(t, state):
            return state[2] - landing_z
        event_landing.terminal = True
        event_landing.direction = -1
        
        def event_ground(t, state):
            return state[2] - (-100.0)
        event_ground.terminal = True
        event_ground.direction = -1
        
        sol = solve_ivp(
            fun=lambda t, s: self._derivatives(t, s, azimuth_rad, elevation_rad, wind_x, wind_y),
            t_span=(0, 1000),
            y0=initial_state,
            method='DOP853',
            events=[event_landing, event_ground],
            max_step=0.5, # Slightly larger step for full trajectory to save memory/time while plotting
            rtol=1e-5,
            atol=1e-7
        )
        
        x_points = sol.y[0, :]
        y_points = sol.y[1, :]
        z_points = sol.y[2, :]
        
        return (x_points, y_points, z_points)
