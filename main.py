import time
from src.simulation import Simulation

if __name__ == "__main__":
    width = 10 # meters
    height = 10 # meters
    cell_size = 0.1 # meters

    sim = Simulation(
        width=width, 
        height=height, 
        cell_size=cell_size,
        seed=26,
        pedestrians=20,
        duration=100
    )    
    
    start_time = time.perf_counter()
    sim.simulate(
        start=(cell_size/2,cell_size/2), 
        goal=(width-(cell_size/2),height-(cell_size/2)), 
    )
    end_time = time.perf_counter()

    print("-"*80)
    print(f"A* Run Time: {end_time - start_time}")
    print("-"*80)

    # sim.plot_path_debug()
    # sim.animate_path_debug(robot_speed=1.0)
    # sim.plot_path_comparison()
    sim.plot_static_path_analysis(time_step=30)
