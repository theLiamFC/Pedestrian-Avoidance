import argparse
import time
from srcClean.simulation import Simulation

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the basic pedestrian avoidance robot simulation."
    )
    parser.add_argument(
        "-b", "--basic", action="store_true", required=True,
        help="Run the basic pedestrian avoidance simulation."
    )
    args = parser.parse_args()

    if args.basic:
        print("Starting basic pedestrian avoidance simulation...")
        width = 20  # meters
        height = 20  # meters
        cell_size = 0.2  # meters
        ped_radius = 0.5 # meters
        obstacle_radius = 2 # meters
        dynamic = True

        sim = Simulation(
            width=width,
            height=height,
            cell_size=cell_size,
            ped_radius=ped_radius,
            obstacle_radius=obstacle_radius,
            seed=26,
            pedestrians=10,
            duration=30  # seconds
        )

        start_time = time.perf_counter()
        sim.simulate(
            start=(2,2,0,0),
            goal=(18,18,0,0),
            dynamic=dynamic
        )
        end_time = time.perf_counter()

        print("-" * 80)
        print(f"Total Run Time: {end_time - start_time}")
        print

        sim.animate()
        sim.animate_apf(start=(2,2,0,0), goal=(10,13,0,0))
