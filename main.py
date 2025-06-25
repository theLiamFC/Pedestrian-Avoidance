from src.pedestrian_simulator import PedestrianSim
from src.occupancy_grid import OccupancyGrid

if __name__ == "__main__":
    sim_duration = 100

    ped_sim = PedestrianSim(num_pedestrians=20, width=10, height=10, seed=26)
    ped_trajectory = ped_sim.simulate(steps=sim_duration)

    grid = OccupancyGrid(width=10, height=10, cell_size=0.5)

    for t in sim_duration:
        print(f"Time step {t}:")

        grid.update_grid(ped_trajectory[t])
