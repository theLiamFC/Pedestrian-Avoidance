import numpy as np
from scipy.ndimage import distance_transform_edt

class MapSim:
    def __init__(self, num_pedestrians=20, width=10, height=10, cell_size=0.5, seed=None, steps=100):
        np.random.seed(seed)
        self.steps=steps

        # Occupancy Grid
        self.width = width # meters
        self.height = height # meters
        self.cell_size = cell_size # meters
        self.width_cells = int(self.width / self.cell_size) # cells
        self.height_cells = int(self.height / self.cell_size) # cells
        self.grid = np.zeros((self.height_cells, self.width_cells, self.steps), dtype=int)

        # Pedestrians
        self.num_pedestrians = num_pedestrians
        self.speed = 0.5
        self.pedestrians = np.random.rand(num_pedestrians, 2) * np.array([self.width_cells, self.height_cells]) + 0.5
        self.velocities = (np.random.rand(num_pedestrians, 2) * self.speed - self.speed / 2) / self.cell_size  # Random initial velocities
        
        # Results
        self.ped_pos_traj = None

    def update(self):
        # Reflect off walls
        for i in range(self.num_pedestrians):
            if self.pedestrians[i, 0] <= 0 or self.pedestrians[i, 0] >= self.width_cells:
                self.velocities[i, 0] *= -1
            if self.pedestrians[i, 1] <= 0 or self.pedestrians[i, 1] >= self.height_cells:
                self.velocities[i, 1] *= -1

        self.pedestrians += self.velocities
        
        self.pedestrians = np.floor(self.pedestrians) + 0.5

    def simulate(self, steps=100, dynamic=True):
        pedestrian_positions = np.zeros((steps, self.num_pedestrians, 2))
        for i in range(steps):
            if dynamic: self.update()
            pedestrian_positions[i] = self.pedestrians.copy()

        self.ped_pos_traj = pedestrian_positions

        return pedestrian_positions
    
    def update_grid(self, ped_radius=0.3):
        # Clear the entire grid once
        self.grid.fill(0)
        radius_cells = int(np.ceil(ped_radius / self.cell_size))
        
        # Process all time steps
        for k in range(min(len(self.ped_pos_traj), self.steps)):
            center = int(self.width_cells / 2)
            obstacle = int(self.width_cells / 10)
            self.grid[center-obstacle:center+obstacle,center-obstacle:center+obstacle,k] = 1
            snapshot = self.ped_pos_traj[k]
            for ped in snapshot:
                x, y = ped
                if 0 <= x < self.width_cells and 0 <= y < self.height_cells:
                    center_cell_x = int(x)
                    center_cell_y = int(y)
                    
                    for i in range(max(0, center_cell_y - radius_cells), min(self.height_cells, center_cell_y + radius_cells + 1)):
                        for j in range(max(0, center_cell_x - radius_cells), min(self.width_cells, center_cell_x + radius_cells + 1)):
                            cell_center_x = (j + 0.5) * self.cell_size
                            cell_center_y = (i + 0.5) * self.cell_size
                            ped_x_meters = x * self.cell_size
                            ped_y_meters = y * self.cell_size
                            distance = np.sqrt((cell_center_x - ped_x_meters)**2 + (cell_center_y - ped_y_meters)**2)
                            
                            if distance <= ped_radius:
                                self.grid[i, j, k] = 1

        self._create_continuous_grid()
        
        return self.grid
    
    def _create_continuous_grid(self, max_distance=1.0, time_step=0):        
        if time_step >= self.grid.shape[2]:
            time_step = self.grid.shape[2] - 1

        # Move time axis (axis 2) to the front for iteration
        time_layers = np.moveaxis(self.grid, 2, 0)
        
        cost_maps = []
        for layer in time_layers:            
            # Compute Euclidean distance transform
            distances = distance_transform_edt(1 - layer) * self.cell_size
            
            # Convert to cost (1 = occupied/close, 0 = far)
            cost_map = np.maximum(0, 1 - distances / max_distance)
            cost_map[layer == 1] = 1.0
            cost_maps.append(cost_map)

        self.grid = np.moveaxis(np.array(cost_maps), 0, 2)
        
        return self.grid


if __name__ == "__main__":
    sim = MapSim(num_pedestrians=20, width=10, height=10)
    sim.plot()  # Plot initial state
    sim.animate(steps=100, filename='pedestrian_simulation.gif')  # Animate the simulation