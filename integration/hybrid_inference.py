import os
import sys
import math
import numpy as np
import torch
import joblib

# Setup paths to import physics engine and neural network
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, 'physics'))
sys.path.append(os.path.join(PROJECT_ROOT, 'model'))

from engine import FlightTrajectoryEngine
from network import TrajectoryNet

MODEL_DIR = os.path.join(PROJECT_ROOT, 'model')
SCALER_X_PATH = os.path.join(MODEL_DIR, 'scaler_X.pkl')
SCALER_Y_PATH = os.path.join(MODEL_DIR, 'scaler_Y.pkl')
BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_trajectory_net.pth')

class HybridInferenceEngine:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load Data Scalers
        self.scaler_X = joblib.load(SCALER_X_PATH)
        self.scaler_Y = joblib.load(SCALER_Y_PATH)
        
        # Load Trained Supervised MLP
        self.model = TrajectoryNet().to(self.device)
        self.model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=self.device))
        self.model.eval()
        
        # Initialize Physics Engine
        self.physics = FlightTrajectoryEngine()
        
    def calculate_solution(self, target_x, target_y, target_z, wind_x=0.0, wind_y=0.0):
        # ---------------------------------------------------------
        # STEP A: AI Baseline Guess
        # ---------------------------------------------------------
        X_raw = np.array([[target_x, target_y, target_z, wind_x, wind_y]])
        X_scaled = self.scaler_X.transform(X_raw)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            Y_pred_scaled = self.model(X_tensor).cpu().numpy()
            
        Y_pred_raw = self.scaler_Y.inverse_transform(Y_pred_scaled)[0]
        
        az_sin = Y_pred_raw[0]
        az_cos = Y_pred_raw[1]
        base_elevation = Y_pred_raw[2]
        
        base_azimuth = math.degrees(math.atan2(az_sin, az_cos)) % 360.0
        
        # Limit base elevation strictly to hardware bounds
        base_elevation = max(1.0, min(85.0, base_elevation))
        
        print(f"[*] AI Baseline Guess: Azimuth {base_azimuth:.2f}°, Elevation {base_elevation:.2f}°")
        
        # ---------------------------------------------------------
        # STEP A.5: Smart High-Arc Override Logic
        # ---------------------------------------------------------
        distance_2d = math.hypot(target_x, target_y)
        if distance_2d < 10000.0:
            print("[*] Short-range target detected (D < 10km). Forcing High-Arc Plunging Fire baseline!")
            base_azimuth = math.degrees(math.atan2(target_y, target_x)) % 360.0
            base_elevation = 85.0  # Start directly at the high-angle gradient to climb to 89 deg

        # ---------------------------------------------------------
        # STEP B: Stage 1 (Coarse Grid Search)
        # ---------------------------------------------------------
        coarse_best_error = float('inf')
        coarse_best_az = base_azimuth
        coarse_best_el = base_elevation
        coarse_best_impact = None
        
        # ±1.5 degrees with 0.25° steps
        coarse_az_range = np.arange(base_azimuth - 1.5, base_azimuth + 1.51, 0.25)
        coarse_el_range = np.arange(base_elevation - 1.5, base_elevation + 1.51, 0.25)
        
        print(f"[*] Commencing Coarse Grid Search ({len(coarse_az_range) * len(coarse_el_range)} simulations)...")
        
        for az in coarse_az_range:
            for el in coarse_el_range:
                safe_el = max(1.0, min(85.0, el))
                safe_az = az % 360.0
                
                result = self.physics.simulate_flight(
                    math.radians(safe_az),
                    math.radians(safe_el),
                    (wind_x, wind_y),
                    landing_z=target_z
                )
                
                if result is not None:
                    sim_x, sim_y, sim_z = result
                    error = math.dist([target_x, target_y, target_z], [sim_x, sim_y, sim_z])
                    
                    if error < coarse_best_error:
                        coarse_best_error = error
                        coarse_best_az = safe_az
                        coarse_best_el = safe_el
                        coarse_best_impact = (sim_x, sim_y, sim_z)
                        
        print(f"[*] Coarse Result: Azimuth {coarse_best_az:.2f}°, Elevation {coarse_best_el:.2f}° (Error: {coarse_best_error:.2f}m)")

        # ---------------------------------------------------------
        # STEP C: Stage 2 (Nelder-Mead Continuous Optimization)
        # ---------------------------------------------------------
        print("[*] Commencing Continuous Gradient Optimization (Nelder-Mead)...")
        
        # We need to track the impact coordinates globally so we can retrieve them after optimization
        final_impact = [None]
        
        def objective_function(coords):
            az, el = coords
            
            # Clamp elevation and wrap azimuth
            safe_el = max(1.0, min(89.9, el))
            safe_az = az % 360.0
            
            result = self.physics.simulate_flight(
                math.radians(safe_az),
                math.radians(safe_el),
                (wind_x, wind_y),
                landing_z=target_z
            )
            
            if result is not None:
                sim_x, sim_y, sim_z = result
                error = math.dist([target_x, target_y, target_z], [sim_x, sim_y, sim_z])
                final_impact[0] = (sim_x, sim_y, sim_z)
                return error
            return 999999.0  # Heavy penalty for invalid flights

        from scipy.optimize import minimize
        opt_result = minimize(
            objective_function, 
            x0=[coarse_best_az, coarse_best_el], 
            method='Nelder-Mead', 
            options={'xatol': 1e-4, 'fatol': 0.1}
        )
        
        fine_best_az = opt_result.x[0] % 360.0
        fine_best_el = max(1.0, min(89.9, opt_result.x[1]))
        fine_best_error = opt_result.fun
        
        # Run one final simulation to guarantee we have the exact impact coords for the optimal result
        objective_function([fine_best_az, fine_best_el])
        fine_best_impact = final_impact[0]
                        
        return {
            'azimuth': fine_best_az,
            'elevation': fine_best_el,
            'error': fine_best_error,
            'impact': fine_best_impact
        }

_global_engine = None

def calculate_optimal_trajectory(target_x, target_y, target_z, wind_x=0.0, wind_y=0.0):
    """
    Modular wrapper for the Mission Control GUI to call.
    Instantiates the engine lazily to avoid redundant model loading.
    """
    global _global_engine
    if _global_engine is None:
        _global_engine = HybridInferenceEngine()
        
    solution = _global_engine.calculate_solution(target_x, target_y, target_z, wind_x, wind_y)
    
    impact_x, impact_y, impact_z = (0.0, 0.0, 0.0)
    if solution['impact']:
        impact_x, impact_y, impact_z = solution['impact']
        
    # Get full 3D trajectory using the final optimal angles
    x_points, y_points, z_points = _global_engine.physics.simulate_flight_full_trajectory(
        math.radians(solution['azimuth']),
        math.radians(solution['elevation']),
        (wind_x, wind_y),
        landing_z=target_z
    )
        
    return {
        'final_azimuth': solution['azimuth'],
        'final_elevation': solution['elevation'],
        'error': solution['error'],
        'impact_x': impact_x,
        'impact_y': impact_y,
        'impact_z': impact_z,
        'x_points': x_points,
        'y_points': y_points,
        'z_points': z_points
    }

if __name__ == "__main__":
    print("==================================================")
    print("  Scientific Payload - Hybrid Inference Engine")
    print("==================================================")
    try:
        # Live System Execution Test - Near to Far
        targets = [
            {"id": "Target Near (2km)", "tx": 1500.0, "ty": 1322.0, "tz": 0.0, "wx": 2.0, "wy": -2.0},
            {"id": "Target Short-Mid (7km)", "tx": -5000.0, "ty": 4899.0, "tz": 50.0, "wx": -5.0, "wy": 0.0},
            {"id": "Target Mid (15km)", "tx": 10000.0, "ty": -11180.0, "tz": 100.0, "wx": 10.0, "wy": 5.0},
            {"id": "Target Far (35km)", "tx": 0.0, "ty": 35000.0, "tz": 200.0, "wx": 0.0, "wy": -10.0},
            {"id": "Target Extreme (50km)", "tx": -35355.0, "ty": -35355.0, "tz": 500.0, "wx": 15.0, "wy": 15.0}
        ]
        
        for t in targets:
            print(f"\n==================================================")
            print(f"  Testing {t['id']}")
            print(f"==================================================")
            print(f"Target: X={t['tx']}, Y={t['ty']}, Z={t['tz']} | Wind: [{t['wx']}, {t['wy']}]")
            
            result = calculate_optimal_trajectory(t['tx'], t['ty'], t['tz'], t['wx'], t['wy'])
            
            print(f"\n[*] FINAL OPTIMIZED SOLUTION ({t['id']}):")
            print(f"    Azimuth:   {result['final_azimuth']:.2f}°")
            print(f"    Elevation: {result['final_elevation']:.2f}°")
            print(f"    Error:     {result['error']:.2f} meters")
            print(f"    Impact:    X={result['impact_x']:.1f}, Y={result['impact_y']:.1f}, Z={result['impact_z']:.1f}")
            
    except FileNotFoundError as e:
        print(f"\n[!] Offline: Missing trained files. Ensure generate_dataset.py and train.py are run first. ({e})")
    except Exception as e:
        print(f"\n[!] Critical System Failure: {e}")
