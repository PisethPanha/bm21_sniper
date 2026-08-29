"""
Dataset Generator for AI Trajectory Engine
Runs the physics simulation across randomized parameters using multiprocessing.
"""
import numpy as np
import pandas as pd
import multiprocessing
import os
import time
from engine import FlightTrajectoryEngine

# Configuration
NUM_SAMPLES = 200000
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset', 'flight_data.csv')

def simulate_single_sample(args):
    """Worker function to simulate a single flight and return dataset row."""
    azimuth_deg, elevation_deg, wind_x, wind_y, landing_z = args
    
    azimuth_rad = np.radians(azimuth_deg)
    elevation_rad = np.radians(elevation_deg)
    
    # Initialize engine for each process
    engine = FlightTrajectoryEngine()
    
    result = engine.simulate_flight(
        azimuth_rad, 
        elevation_rad, 
        wind_vector=(wind_x, wind_y),
        landing_z=landing_z
    )
    
    if result is not None:
        landing_x, landing_y, actual_landing_z = result
        return (
            landing_x, 
            landing_y, 
            actual_landing_z, 
            wind_x, 
            wind_y, 
            azimuth_deg, 
            elevation_deg
        )
    return None

def main():
    print("--- AI Trajectory Dataset Generator ---")
    print(f"Target samples: {NUM_SAMPLES}")
    
    # Over-generate by 20% to account for invalid flights
    pool_size = int(NUM_SAMPLES * 1.2)
    np.random.seed(42)
    
    azimuths = np.random.uniform(0.0, 360.0, pool_size)
    elevations = np.random.uniform(1.0, 85.0, pool_size)
    wind_xs = np.random.uniform(-20.0, 20.0, pool_size)
    wind_ys = np.random.uniform(-20.0, 20.0, pool_size)
    landing_zs = np.random.uniform(-50.0, 3000.0, pool_size)
    
    args_list = list(zip(azimuths, elevations, wind_xs, wind_ys, landing_zs))
    
    cores = max(1, multiprocessing.cpu_count() - 1)
    print(f"Starting simulation using {cores} CPU cores...")
    
    valid_results = []
    start_time = time.time()
    
    with multiprocessing.Pool(processes=cores) as pool:
        for i, result in enumerate(pool.imap_unordered(simulate_single_sample, args_list, chunksize=100)):
            if result is not None:
                valid_results.append(result)
            
            if (i + 1) % 1000 == 0:
                elapsed = time.time() - start_time
                rate = len(valid_results) / elapsed if elapsed > 0 else 0
                print(f"Processed {i+1} inputs | Valid: {len(valid_results)}/{NUM_SAMPLES} | Rate: {rate:.1f} samples/s")
                
            if len(valid_results) >= NUM_SAMPLES:
                break
                
    print(f"Simulation complete in {time.time() - start_time:.2f} seconds. Saving dataset...")
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    df = pd.DataFrame(
        valid_results[:NUM_SAMPLES], 
        columns=['landing_x', 'landing_y', 'landing_z', 'wind_x', 'wind_y', 'label_azimuth', 'label_elevation']
    )
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Successfully saved {NUM_SAMPLES} trajectories to {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
