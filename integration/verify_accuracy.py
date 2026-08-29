import os
import sys
import time
import math
import numpy as np

# Dynamically setup Python path for module resolution across directories
INTEGRATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(INTEGRATION_DIR)

sys.path.append(os.path.join(PROJECT_ROOT, 'physics'))
sys.path.append(INTEGRATION_DIR)

try:
    from engine import FlightTrajectoryEngine
    from tdoa_inference import AILaunchCalculator
except ImportError as e:
    print(f"[!] Error: Could not import required modules. {e}")
    sys.exit(1)


def run_verification(num_tests=5):
    """
    Executes a closed-loop verification test by simulating targets, having the AI predict the angles,
    and running those predicted angles through the Physics RK4 Engine to measure the actual miss distance.
    """
    print("\n=========================================================================================================")
    print("                             AI TRAJECTORY ENGINE - CLOSED-LOOP VERIFICATION                             ")
    print("=========================================================================================================")
    print(f"{'TEST':<6} | {'TARGET (X, Y) [m]':<22} | {'AI ANGLES (Az, El)':<20} | {'SIM IMPACT (X, Y) [m]':<25} | {'MISS DISTANCE [m]':<15}")
    print("-" * 105)
    
    # 1. Initialize Engines
    try:
        ai_calc = AILaunchCalculator()
    except FileNotFoundError as e:
        print(f"\n[!] Missing model assets: {e}")
        return
        
    physics_engine = FlightTrajectoryEngine()
    
    # Set seed for reproducible targets
    np.random.seed(99) 
    
    successful_tests = 0
    total_error = 0.0
    
    for i in range(1, num_tests + 1):
        # Generate Random Target parameters
        tx = np.random.uniform(5000.0, 20000.0)
        ty = np.random.uniform(-10000.0, 10000.0)
        tz = np.random.uniform(0.0, 500.0) # Target elevation (Z)
        wx = np.random.uniform(-10.0, 10.0)
        wy = np.random.uniform(-10.0, 10.0)
        
        # --- Step A: AI Prediction ---
        ai_solution = ai_calc.calculate_firing_solution(tx, ty, tz, wx, wy)
        az_deg = ai_solution["azimuth"]
        el_deg = ai_solution["elevation"]
        
        # Convert predictions to radians for the physics engine
        az_rad = math.radians(az_deg)
        el_rad = math.radians(el_deg)
        
        # --- Step B: Physics Verification ---
        # Run the true physics RK4 solver with the AI's predicted launch vectors
        sim_result = physics_engine.simulate_flight(
            azimuth_rad=az_rad,
            elevation_rad=el_rad,
            wind_vector=(wx, wy),
            landing_z=tz
        )
        
        # --- Step C: Calculate Accuracy ---
        target_str = f"{tx:>8.1f}, {ty:>8.1f}"
        angles_str = f"{az_deg:>6.2f}°, {el_deg:>5.2f}°"
        
        if sim_result is not None:
            sim_x, sim_y, sim_z = sim_result
            
            # Calculate 2D Euclidean Error (X,Y plane) using math.dist
            miss_distance = math.dist([tx, ty], [sim_x, sim_y])
            
            total_error += miss_distance
            successful_tests += 1
            
            impact_str = f"{sim_x:>9.1f}, {sim_y:>9.1f}"
            print(f"#{i:<5} | {target_str:<22} | {angles_str:<20} | {impact_str:<25} | {miss_distance:>11.2f} m")
        else:
            # Trajectory failed (e.g. didn't reach target altitude or mathematical breakdown)
            print(f"#{i:<5} | {target_str:<22} | {angles_str:<20} | {'FAILED (No Impact)':<25} | {'N/A':>15}")
            
    print("=========================================================================================================\n")
    
    if successful_tests > 0:
        avg_error = total_error / successful_tests
        print(f"[*] VERIFICATION COMPLETE: Average Miss Distance across {successful_tests} valid simulations: {avg_error:.2f} meters")
    else:
        print("[!] VERIFICATION FAILED: No valid trajectories were completed.")

if __name__ == "__main__":
    print("[*] Initializing Closed-Loop Verification Suite...")
    run_verification(num_tests=10)
