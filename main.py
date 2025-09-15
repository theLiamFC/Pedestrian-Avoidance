import argparse
import time
import os
import webbrowser
from src.simulation import Simulation
from src.drake import DrakeSimulation

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a robot simulation. Choose between the 'drake' diff-drive simulation or the 'basic' pedestrian avoidance simulation."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "-d", "--drake", action="store_true", help="Run the Drake diff-drive robot simulation."
    )
    group.add_argument(
        "-b", "--basic", action="store_true", help="Run the basic pedestrian avoidance simulation."
    )
    args = parser.parse_args()

    if args.drake:
        print("Starting Drake diff-drive simulation...")
        print("A Meshcat window should open in your browser.")
        sim = DrakeSimulation(width=15, height=15)

        sim.run(duration=100.0)

    elif args.basic:
        print("Starting basic pedestrian avoidance simulation...")
        width = 15  # meters
        height = 15  # meters
        cell_size = 0.2  # meters
        dynamic = False

        sim = Simulation(
            width=width, 
            height=height, 
            cell_size=cell_size,
            seed=26,
            pedestrians=26,
            duration=10             # seconds
        )    
        
        start_time = time.perf_counter()
        sim.simulate(
            start=(2+cell_size/2,2+cell_size/2), 
            goal=(width-2-(cell_size/2),height-2-(cell_size/2)), 
            dynamic=dynamic
        )
        end_time = time.perf_counter()

        print("-"*80)
        print(f"Total Run Time: {end_time - start_time}")
        print("-"*80)

        # Plotting
        if dynamic: sim.animate_path()
        else: sim.plot_static_path_analysis(time_step=30)
