import numpy as np
from dataclasses import dataclass

# Dataclass to store an occupancy grid over time
@dataclass
class GridTrajectory:
    trajectory: np.ndarray

class OccupancyGrid:
    def __init__(self, width, height, cell_size, steps):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.steps = steps
        self.width_cells = int(self.width / self.cell_size)
        self.height_cells = int(self.height / self.cell_size)
        self.grid = np.zeros((self.height_cells, self.width_cells, self.steps), dtype=int)

    def update_grid(self, pedestrians, radius=0.4):
        # Clear the entire grid once
        self.grid.fill(0)
        radius_cells = int(np.ceil(radius / self.cell_size))
        
        # Process all time steps
        for k in range(min(len(pedestrians), self.steps)):
            snapshot = pedestrians[k]
            for ped in snapshot:
                x, y = ped
                if 0 <= x < self.width and 0 <= y < self.height:
                    center_cell_x = int(x // self.cell_size)
                    center_cell_y = int(y // self.cell_size)
                    
                    for i in range(max(0, center_cell_y - radius_cells),
                                min(self.height_cells, center_cell_y + radius_cells + 1)):
                        for j in range(max(0, center_cell_x - radius_cells),
                                    min(self.width_cells, center_cell_x + radius_cells + 1)):
                            cell_center_x = (j + 0.5) * self.cell_size
                            cell_center_y = (i + 0.5) * self.cell_size
                            distance = np.sqrt((cell_center_x - x)**2 + (cell_center_y - y)**2)
                            
                            if distance <= radius:
                                self.grid[i, j, k] = 1
        
        return self.grid

    def get_cell(self, x, y, t):
        cell_x = int(x / self.cell_size)
        cell_y = int(y / self.cell_size)

        if 0 <= cell_y < self.height_cells and 0 <= cell_x < self.width_cells:
            return self.grid[cell_y, cell_x, t]
        
        return 1

    def reset(self):
        self.grid.fill(0)