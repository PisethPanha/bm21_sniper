import os

# CRITICAL: Prevent OpenBLAS memory crash by restricting threads per parallel worker
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

from rocket_env import RocketEnv

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "ppo_rocket_agent.zip")
STATS_PATH = os.path.join(MODEL_DIR, "vec_normalize.pkl")

def main():
    print("=====================================================")
    print("  Scientific Sounding Rocket - PPO Training Pipeline ")
    print("=====================================================")
    
    # Cap parallel workers at 8 to prevent RAM exhaustion on 16+ thread machines
    n_cores = min(8, max(1, multiprocessing.cpu_count() - 1))
    print(f"[*] Initializing SubprocVecEnv with {n_cores} parallel CPU workers...")
    
    env = make_vec_env(
        lambda: RocketEnv(), 
        n_envs=n_cores, 
        vec_env_cls=SubprocVecEnv
    )
    
    if os.path.exists(MODEL_PATH) and os.path.exists(STATS_PATH):
        print("[*] Detected existing checkpoint! Resuming training...")
        env = VecNormalize.load(STATS_PATH, env)
        env.training = True
        env.norm_reward = True
        
        print("[*] Loading PPO Neural Policy onto CUDA device...")
        model = PPO.load(MODEL_PATH, env=env, device="cuda")
    else:
        print("[*] Starting fresh training cycle...")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        
        policy_kwargs = dict(net_arch=dict(pi=[512, 512, 512], vf=[512, 512, 512]))
        
        print("[*] Instantiating PPO Neural Policy on CUDA device...")
        model = PPO(
            "MlpPolicy", 
            env, 
            learning_rate=3e-4,
            policy_kwargs=policy_kwargs,
            verbose=1,
            device="cuda"
        )
    
    print("[*] Commencing PPO Training (1,000,000 timesteps)...")
    
    # Custom Callback to save model state frequently due to server instabilities
    checkpoint_callback = CheckpointCallback(
        save_freq=50000 // n_cores, 
        save_path=MODEL_DIR,
        name_prefix="ppo_rocket_agent_ckpt"
    )
    
    class CustomSaveCallback(CheckpointCallback):
        def _on_step(self) -> bool:
            result = super()._on_step()
            if self.num_timesteps % self.save_freq == 0:
                self.model.save(MODEL_PATH)
                self.training_env.save(STATS_PATH)
            return result
            
    custom_saver = CustomSaveCallback(save_freq=50000 // n_cores, save_path=MODEL_DIR, name_prefix="temp")
    
    model.learn(total_timesteps=1_000_000, progress_bar=True, callback=custom_saver)
    
    model.save(MODEL_PATH)
    env.save(STATS_PATH)
    
    print(f"\n[*] Scientific Training Complete.")
    print(f"[*] Optimal Payload Deployment Policy saved to: {MODEL_PATH}")
    print(f"[*] Vector Normalization Stats saved to: {STATS_PATH}")

if __name__ == "__main__":
    main()
