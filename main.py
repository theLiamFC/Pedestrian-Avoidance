from src.pedestrian_simulator import PedestrianSim
from src.occupancy_grid import OccupancyGrid
from src.path_planning import PathPlanner
from src.visualization import *

if __name__ == "__main__":
    sim_duration = 100

    ped_sim = PedestrianSim(num_pedestrians=50, width=10, height=10, seed=None)
    ped_trajectory = ped_sim.simulate(steps=sim_duration)

    o_grid = OccupancyGrid(width=10, height=10, cell_size=0.5)

    planner = PathPlanner(start=(1,1), goal=(5,9))

    grid = o_grid.update_grid(ped_trajectory[0])

    trace, costs = planner.astar(grid)
    path = planner.reconstruct_path(trace)

    plot_path(ped_sim, path)

    # for t in sim_duration:
    #     print(f"Time step {t}:")

    #     o_grid.update_o_grid(ped_trajectory[t])
