import os
import sys
import math
import numpy as np

# Add physics engine to python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, 'physics'))

from engine import FlightTrajectoryEngine
from rl_inference import RLInferenceNode

def run_verification(num_tests=10):
    print("=========================================================")
    print("  Scientific Payload Delivery - Closed-Loop Verification ")
    print("=========================================================")
    
    # Initialize Engine and AI Node
    engine = FlightTrajectoryEngine()
    try:
        ai_node = RLInferenceNode()
    except Exception as e:
        print(f"[!] Could not initialize RL node: {e}")
        return
        
    print(f"[*] Engine and AI initialized. Generating {num_tests} completely random, unseen scenarios...\n")
    
    total_error = 0.0
    
    for i in range(num_tests):
        # Generate random unseen target (Distance between 2km and 20km)
        distance = np.random.uniform(2000.0, 20000.0)
        angle = np.random.uniform(0.0, 2.0 * math.pi)
        
        target_x = distance * math.cos(angle)
        target_y = distance * math.sin(angle)
        target_z = np.random.uniform(-50.0, 2500.0)
        
        wind_x = np.random.uniform(-15.0, 15.0)
        wind_y = np.random.uniform(-15.0, 15.0)
        
        print(f"--- Test #{i+1} ---")
        print(f"Target: X={target_x:.1f}, Y={target_y:.1f}, Z={target_z:.1f} | Wind: [{wind_x:.1f}, {wind_y:.1f}]")
        
        # 1. Ask AI for solution
        solution = ai_node.calculate_deployment_solution(target_x, target_y, target_z, wind_x, wind_y)
        az_deg = solution["azimuth"]
        el_deg = solution["elevation"]
        
        print(f"AI Solution: Azimuth {az_deg:.2f}°, Elevation {el_deg:.2f}°")
        
        # 2. Simulate in physics engine
        sim_result = engine.simulate_flight(
            math.radians(az_deg), 
            math.radians(el_deg), 
            (wind_x, wind_y), 
            landing_z=target_z
        )
        
        if sim_result is not None:
            sim_x, sim_y, sim_z = sim_result
            error = math.dist([target_x, target_y, target_z], [sim_x, sim_y, sim_z])
            total_error += error
            print(f"Actual Deployment: X={sim_x:.1f}, Y={sim_y:.1f}, Z={sim_z:.1f}")
            print(f"Landing Zone Error: {error:.2f} meters")
        else:
            print("[!] Simulation failed (trajectory crashed early).")
            # Penalize heavily on average error
            total_error += 5000.0
            
        print("")
        
    avg_error = total_error / num_tests
    print("=========================================================")
    print(f"  Average Landing Zone Error: {avg_error:.2f} meters")
    print("=========================================================")

if __name__ == "__main__":
    run_verification(10)
