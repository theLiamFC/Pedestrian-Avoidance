import numpy as np
from dataclasses import dataclass

# Dataclass to store an occupancy grid over time
@dataclass
class GridTrajectory:
    trajectory: np.ndarray

class OccupancyGrid:
    def __init__(self, width, height, cell_size):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.grid = np.zeros((int(height / cell_size), int(width / cell_size)), dtype=int)

    def update_grid(self, pedestrians):
        self.grid.fill(0)  # Reset the grid

        # Update the grid with pedestrian positions
        for ped in pedestrians:
            x, y = ped
            if 0 <= x < self.width and 0 <= y < self.height:
                cell_x = int(x // self.cell_size)
                cell_y = int(y // self.cell_size)
                self.grid[cell_y, cell_x] = 1

        return self.grid

    def get_grid(self):
        return self.grid

    def reset(self):
        self.grid.fill(0)