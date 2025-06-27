from src.simulation import Simulation

if __name__ == "__main__":
    width = 10 # meters
    height = 10 # meters
    cell_size = 0.25 # meters

    sim = Simulation(
        width=width, 
        height=height, 
        cell_size=cell_size,
        seed=26,
        pedestrians=50,
        duration=100
    )    

    sim.simulate(
        start=(cell_size/2,cell_size/2), 
        goal=(width-(cell_size/2),height-(cell_size/2)), 
    )

    # sim.plot_path_debug()
    sim.animate_path_debug(robot_speed=1.0)
