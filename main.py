import time
from src.simulation import Simulation

if __name__ == "__main__":
    width = 15 # meters
    height = 15 # meters
    cell_size = 0.25 # meters
    dynamic = False

    sim = Simulation(
        width=width, 
        height=height, 
        cell_size=cell_size,
        seed=30,
        pedestrians=40,
        duration=int(20/cell_size)
    )    
    
    start_time = time.perf_counter()
    sim.simulate(
        start=(2+cell_size/2,2+cell_size/2), 
        goal=(width-2-(cell_size/2),height-2-(cell_size/2)), 
        dynamic=dynamic
    )
    end_time = time.perf_counter()

    print("-"*80)
    print(f"Full Run Time: {end_time - start_time}")
    print("-"*80)

    if dynamic: sim.animate_path()
    else: sim.plot_static_path_analysis(time_step=30)
