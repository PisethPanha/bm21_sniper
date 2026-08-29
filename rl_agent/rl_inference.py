import os
import math
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from rocket_env import RocketEnv

# Configuration Paths
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "ppo_rocket_agent.zip")
STATS_PATH = os.path.join(MODEL_DIR, "vec_normalize.pkl")

class RLInferenceNode:
    """
    Sub-millisecond PPO Inference execution handler.
    Injects target data, normalizes bounds, queries the policy network, and reconstructs hardware trajectories.
    """
    def __init__(self):
        # We spawn a dummy environment solely to act as a container for VecNormalize
        self.dummy_env = DummyVecEnv([lambda: RocketEnv()])
        
        if not os.path.exists(STATS_PATH):
            raise FileNotFoundError(f"Missing normalization stats at {STATS_PATH}. Train the RL agent first.")
        
        # Load the running statistics from the training environment
        self.env = VecNormalize.load(STATS_PATH, self.dummy_env)
        
        # Lock the stats so they do not update during live inference
        self.env.training = False
        self.env.norm_reward = False
        
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Missing PPO model at {MODEL_PATH}. Train the RL agent first.")
            
        # Initialize standard PPO mapping
        self.model = PPO.load(MODEL_PATH)
        
    def calculate_deployment_solution(self, target_x, target_y, target_z, wind_x=0.0, wind_y=0.0):
        """
        Executes a deterministic forward-pass on the PPO policy graph.
        """
        # 1. Structure the raw state array with augmented features
        norm_distance = math.hypot(target_x, target_y) / 25000.0
        norm_bearing = math.atan2(target_y, target_x) / math.pi
        norm_z_delta = target_z / 5000.0
        state = np.array([target_x, target_y, target_z, wind_x, wind_y, norm_distance, norm_bearing, norm_z_delta], dtype=np.float32)
        
        # 2. Normalize state observations to align with the PPO training distribution
        normalized_state = self.env.normalize_obs(state)
        
        # 3. Query Policy Network (Deterministic=True to disable exploration noise)
        action, _states = self.model.predict(normalized_state, deterministic=True)
        
        # Safely unwrap batch dimension if present
        if len(action.shape) > 1:
            action = action[0]
            
        az_sin = action[0]
        az_cos = action[1]
        raw_el = action[2]
        
        # 4. Inverse map [-1.0, 1.0] actions back to raw hardware bounds
        az_rad = math.atan2(az_sin, az_cos)
        elevation_deg = 1.0 + (raw_el + 1.0) / 2.0 * (85.0 - 1.0)
        
        # 5. Apply rigid mechanical clamping
        final_azimuth = float(math.degrees(az_rad) % 360.0)
        final_elevation = float(max(1.0, min(85.0, elevation_deg)))
        
        return {
            "azimuth": final_azimuth,
            "elevation": final_elevation
        }

if __name__ == "__main__":
    print("[*] Booting RL Inference Node...")
    try:
        node = RLInferenceNode()
        print("[*] Active Neural Policy Hooked.")
        
        # Live System Execution Test
        tx, ty, tz = 15000.0, -8000.0, 250.0
        wx, wy = 5.0, -3.0
        
        print(f"\n[Test] Target: [{tx}, {ty}, {tz}] | Wind: [{wx}, {wy}]")
        solution = node.calculate_deployment_solution(tx, ty, tz, wx, wy)
        print(f"       -> AI Response: Azimuth {solution['azimuth']:.2f}°, Elevation {solution['elevation']:.2f}°")
        
    except FileNotFoundError as e:
        print(f"\n[!] Offline: {e}")
    except Exception as e:
        print(f"\n[!] Critical System Failure: {e}")
