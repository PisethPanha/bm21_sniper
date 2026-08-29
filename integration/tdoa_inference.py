import os
import sys
import time
import torch
import joblib
import numpy as np
import math

# Dynamically add the model directory to Python path to import TrajectoryNet
INTEGRATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(INTEGRATION_DIR)
MODEL_DIR = os.path.join(PROJECT_ROOT, 'model')
sys.path.append(MODEL_DIR)

try:
    from network import TrajectoryNet
except ImportError:
    print("Error: Could not import TrajectoryNet. Ensure model/network.py exists.")
    sys.exit(1)

# --- Configuration Paths ---
MODEL_WEIGHTS_PATH = os.path.join(MODEL_DIR, 'best_trajectory_net.pth')
SCALER_X_PATH = os.path.join(MODEL_DIR, 'scaler_X.pkl')
SCALER_Y_PATH = os.path.join(MODEL_DIR, 'scaler_Y.pkl')

class AILaunchCalculator:
    """
    Inference Node designed for sub-millisecond execution latency.
    Encapsulates PyTorch execution context and data pre/post processing.
    """
    def __init__(self):
        """Initializes the AI Launch Calculator by loading weights and scalers."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load Preprocessing Scalers
        if not os.path.exists(SCALER_X_PATH) or not os.path.exists(SCALER_Y_PATH):
            raise FileNotFoundError(f"Scalers not found. Ensure {SCALER_X_PATH} and {SCALER_Y_PATH} exist.")
        self.scaler_X = joblib.load(SCALER_X_PATH)
        self.scaler_Y = joblib.load(SCALER_Y_PATH)
        
        # Load Neural Network Model
        self.model = TrajectoryNet().to(self.device)
        if not os.path.exists(MODEL_WEIGHTS_PATH):
            raise FileNotFoundError(f"Model weights not found at {MODEL_WEIGHTS_PATH}.")
            
        # Map location ensures compatibility whether the user trained on CPU or GPU
        self.model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=self.device, weights_only=True))
        
        # Set to evaluation mode (critical for BatchNorm layers)
        self.model.eval()
        
        # Warm-up the model: PyTorch's first inference step is usually slower due to memory allocation
        # We run a dummy inference to ensure our `perf_counter` latency tests are accurate.
        with torch.no_grad():
            dummy_input = torch.zeros((1, 5)).to(self.device)
            _ = self.model(dummy_input)
            
    def calculate_firing_solution(self, target_x, target_y, target_z, wind_x=0.0, wind_y=0.0):
        """
        Calculates the required launch azimuth and elevation for a given target.
        Thread-safe for high-frequency polling.
        """
        # 1. Prepare raw input array: shape (1, 5)
        features = np.array([[target_x, target_y, target_z, wind_x, wind_y]])
        
        # 2. Normalize inputs using our pre-fitted Standard Scaler
        features_scaled = self.scaler_X.transform(features)
        
        # 3. Cast to GPU/CPU Tensor
        input_tensor = torch.tensor(features_scaled, dtype=torch.float32).to(self.device)
        
        # 4. Neural Network Inference
        with torch.no_grad():
            output_tensor = self.model(input_tensor)
            
        # 5. Extract output and inverse transform to real-world angles
        predictions_scaled = output_tensor.cpu().numpy()
        predictions = self.scaler_Y.inverse_transform(predictions_scaled)
        
        pred_az_sin, pred_az_cos, raw_elevation = predictions[0]
        
        # Reconstruct Azimuth using atan2
        raw_azimuth = math.degrees(math.atan2(pred_az_sin, pred_az_cos))
        
        # 6. Apply hardware safety bounds
        final_azimuth = float(raw_azimuth % 360.0)
        final_elevation = float(max(10.0, min(85.0, raw_elevation)))
        
        return {
            "azimuth": final_azimuth,
            "elevation": final_elevation
        }

def run_simulation_test(calculator_instance, num_tests=5):
    """Runs a series of simulated targets to test the model's performance and accuracy."""
    print("\n=========================================================================================================")
    print("                              AI TRAJECTORY ENGINE - INFERENCE SIMULATION                                ")
    print("=========================================================================================================")
    print(f"{'TEST':<6} | {'TARGET (X, Y, Z) [m]':<28} | {'WIND (X, Y) [m/s]':<18} | {'PREDICTION (Az, El) [deg]':<26} | {'LATENCY [ms]':<10}")
    print("-" * 105)
    
    # Set seed for reproducible simulated targets
    np.random.seed(42)
    
    for i in range(1, num_tests + 1):
        # Generate random inputs bounded within realistic parameters
        tx = np.random.uniform(5000.0, 20000.0)
        ty = np.random.uniform(-10000.0, 10000.0)
        tz = np.random.uniform(0.0, 500.0)
        wx = np.random.uniform(-10.0, 10.0)
        wy = np.random.uniform(-10.0, 10.0)
        
        # High-resolution precision timer start
        start_time = time.perf_counter()
        
        # --- CRITICAL PATH: Calculate Solution ---
        solution = calculator_instance.calculate_firing_solution(tx, ty, tz, wx, wy)
        
        # High-resolution precision timer stop
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000.0
        
        # Format strings for our console table
        target_str = f"{tx:>8.1f}, {ty:>8.1f}, {tz:>5.1f}"
        wind_str = f"{wx:>6.1f}, {wy:>6.1f}"
        pred_str = f"Az: {solution['azimuth']:>6.2f}, El: {solution['elevation']:>5.2f}"
        
        print(f"#{i:<5} | {target_str:<28} | {wind_str:<18} | {pred_str:<26} | {latency_ms:>7.4f} ms")
        
    print("=========================================================================================================\n")


if __name__ == "__main__":
    try:
        print("[*] Initializing AI Launch Calculator Node...")
        start_init = time.time()
        
        ai_calculator = AILaunchCalculator()
        
        print(f"[*] Initialization complete in {time.time() - start_init:.3f} seconds.")
        print(f"[*] Hardware Accelerator Active: {ai_calculator.device.type.upper()}")
        
        # Trigger the load test
        run_simulation_test(ai_calculator, num_tests=10)
        
    except FileNotFoundError as e:
        print("\n[!] FATAL ERROR: Missing Model Assets")
        print(f"    {e}")
        print("    Please ensure you have fully completed STEP 1 (Dataset Generation)")
        print("    and STEP 2 (Model Training) to generate the required `.pth` and `.pkl` files.")
    except Exception as e:
        print(f"\n[!] UNEXPECTED ERROR: {e}")
