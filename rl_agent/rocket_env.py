import os
import sys
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Add physics engine to python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, 'physics'))

try:
    from engine import FlightTrajectoryEngine
except ImportError as e:
    print(f"Error: Could not import FlightTrajectoryEngine. Details: {e}")
    sys.exit(1)

class RocketEnv(gym.Env):
    """
    Custom Gymnasium Environment for Reinforcement Learning
    Wraps the FlightTrajectoryEngine RK4 physics solver.
    """
    metadata = {'render_modes': ['console']}

    def __init__(self):
        super(RocketEnv, self).__init__()
        self.engine = FlightTrajectoryEngine()
        
        # Action Space: [az_sin, az_cos, elevation] normalized strictly between [-1.0, 1.0]
        # PPO requires symmetrically scaled continuous bounds for maximum stability
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
        # Observation Space (State): [target_x, target_y, target_z, wind_x, wind_y, norm_dist, norm_bearing, norm_z_delta]
        high = np.array([25000.0, 25000.0, 3000.0, 20.0, 20.0, 1.0, 1.0, 1.0], dtype=np.float32)
        low = np.array([-25000.0, -25000.0, -50.0, -20.0, -20.0, -1.0, -1.0, -1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        self.state = None

    def reset(self, seed=None, options=None):
        """Resets the environment with a randomized target and wind configuration."""
        super().reset(seed=seed)
        
        # Randomize Target distance: 1000m to 25000m
        distance = self.np_random.uniform(1000.0, 25000.0)
        angle = self.np_random.uniform(0.0, 2.0 * math.pi)
        
        target_x = distance * math.cos(angle)
        target_y = distance * math.sin(angle)
        target_z = self.np_random.uniform(-50.0, 3000.0)
        
        # Randomize Wind
        wind_x = self.np_random.uniform(-20.0, 20.0)
        wind_y = self.np_random.uniform(-20.0, 20.0)
        
        norm_distance = math.hypot(target_x, target_y) / 25000.0
        norm_bearing = math.atan2(target_y, target_x) / math.pi
        norm_z_delta = target_z / 5000.0
        
        self.state = np.array([target_x, target_y, target_z, wind_x, wind_y, norm_distance, norm_bearing, norm_z_delta], dtype=np.float32)
        return self.state, {}

    def step(self, action):
        """Executes a single launch trajectory based on the AI's action."""
        
        # 1. Map continuous actions from [-1, 1] up to raw hardware limits
        az_sin = action[0]
        az_cos = action[1]
        raw_el = action[2]
        
        # Decode continuous Azimuth using ATAN2
        azimuth_rad = math.atan2(az_sin, az_cos)
        
        # Elevation [1.0, 85.0]
        elevation_deg = 1.0 + (raw_el + 1.0) / 2.0 * (85.0 - 1.0)
        elevation_rad = math.radians(elevation_deg)
        
        target_x, target_y, target_z, wind_x, wind_y, _, _, _ = self.state
        
        # 2. Run physics simulation
        sim_result = self.engine.simulate_flight(
            azimuth_rad, 
            elevation_rad, 
            (wind_x, wind_y), 
            landing_z=target_z
        )
        
        # 3. Calculate Reward
        if sim_result is not None:
            sim_x, sim_y, sim_z = sim_result
            landing_zone_error = math.dist([target_x, target_y, target_z], [sim_x, sim_y, sim_z])
            
            # Smooth exponential gradient reward (dense shaping)
            reward = 1000.0 * math.exp(-landing_zone_error / 2000.0)
            
            # Huge Bonus for pinpoint payload deployments (< 15 meters)
            if landing_zone_error < 15.0:
                reward += 100.0
                
        else:
            # Complete physical failure (e.g., flight unstable)
            reward = 0.0
            landing_zone_error = float('inf')

        # Payload deployments are one-shot (Stateless episodes)
        terminated = True
        truncated = False
        
        info = {"landing_zone_error": landing_zone_error}
        
        return self.state, float(reward), terminated, truncated, info

    def render(self):
        # Render unsupported in base environment implementation
        pass
