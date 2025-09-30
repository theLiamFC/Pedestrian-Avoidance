import numpy as np
from scipy.ndimage import distance_transform_edt

class MapSim:
    def __init__(self, num_pedestrians=20, width=10, height=10, cell_size=0.5, seed=None, steps=100, deltaT=0.1, obstacle_radius=2.5):
        np.random.seed(seed)
        self.steps=steps
        self.deltaT=deltaT

        # Occupancy Grid
        self.width = width # meters
        self.height = height # meters
        self.cell_size = cell_size # meters
        self.width_cells = int(self.width / self.cell_size) # cells
        self.height_cells = int(self.height / self.cell_size) # cells
        self.grid = np.zeros((self.height_cells, self.width_cells, self.steps), dtype=int)
        self.static_grid = np.zeros((self.height_cells, self.width_cells), dtype=int)

        # Pedestrians
        self.num_pedestrians = num_pedestrians
        self.max_ped_speed_mps = 1.5 # Max pedestrian speed in meters/sec
        self.max_ped_speed_cells_per_step = self.max_ped_speed_mps * self.deltaT / self.cell_size
        self.pedestrians = np.random.rand(num_pedestrians, 2) * np.array([self.width_cells, self.height_cells])
        self.velocities = (np.random.rand(num_pedestrians, 2) * 2 - 1) * self.max_ped_speed_cells_per_step # Random initial velocities in cells/step
        
        # Results
        self.ped_pos_traj = None

    def _update_pedestrians(self):
        # Reflect off walls
        for i in range(self.num_pedestrians):
            if self.pedestrians[i, 0] <= 0 or self.pedestrians[i, 0] >= self.width_cells:
                self.velocities[i, 0] *= -1
            if self.pedestrians[i, 1] <= 0 or self.pedestrians[i, 1] >= self.height_cells:
                self.velocities[i, 1] *= -1

        self.pedestrians += self.velocities
        
    def build(self, steps=100, ped_radius=0.4, dynamic=True, obstacle_radius=2.5):        
        # Setup static grid
        self.static_grid = self._gen_obstacles(num_obstacles=3, min_edges=7, max_radius_m=obstacle_radius)
        self.grid = np.tile(self.static_grid[:, :, np.newaxis], (1, 1, self.steps))

        pedestrian_positions = np.zeros((steps, self.num_pedestrians, 4))
        for i in range(steps):
            if dynamic: self._update_pedestrians()
            pedestrian_positions[i] = np.hstack([self.pedestrians.copy(),self.velocities])

        self.ped_pos_traj = pedestrian_positions
        
        # Process all time steps
        ped_radius_cells = int(np.ceil(ped_radius / self.cell_size))

        for k in range(min(len(self.ped_pos_traj), self.steps)):
            snapshot = self.ped_pos_traj[k]
            for ped in snapshot:
                x, y, _, _ = ped
                if 0 <= x < self.width_cells and 0 <= y < self.height_cells:
                    center_cell_x = int(x)
                    center_cell_y = int(y)
                    
                    for i in range(max(0, center_cell_y - ped_radius_cells), min(self.height_cells, center_cell_y + ped_radius_cells + 1)):
                        for j in range(max(0, center_cell_x - ped_radius_cells), min(self.width_cells, center_cell_x + ped_radius_cells + 1)):
                            cell_center_x = (j + 0.5) * self.cell_size
                            cell_center_y = (i + 0.5) * self.cell_size
                            ped_x_meters = x * self.cell_size
                            ped_y_meters = y * self.cell_size
                            distance = np.sqrt((cell_center_x - ped_x_meters)**2 + (cell_center_y - ped_y_meters)**2)
                            
                            if distance <= ped_radius:
                                self.grid[i, j, k] = 1
        
        return self.static_grid  

    def measure(self, step, loc, radius=100):
        """
        Simulate a sensor measurement at loc during step with sensing radius.
        """
        loc_x, loc_y, _, _ = loc

        measurement = []
        pedestrians = self.ped_pos_traj[step]
        for ped in pedestrians:
            x, y, _, _ = ped
            if np.linalg.norm(np.array([x, y]) - np.array([loc_x, loc_y])) <= radius:
                measurement.append(ped)
        
        return measurement

    def _gen_obstacles(self, num_obstacles=5, min_edges=7, max_radius_m=2.5):
        grid = np.zeros((self.height_cells, self.width_cells))
        # Define centers in meters, then convert to cells for grid placement
        centers_m = np.random.rand(num_obstacles, 2) * np.array([self.width, self.height])
        centers_cells = (centers_m / self.cell_size).astype(int)

        for obs_m, obs_cells in zip(centers_m, centers_cells):
            cx_m, cy_m = obs_m
            
            min_sep = 2 * np.pi / 15
            angles = []
            while len(angles) < min_edges:
                candidate = np.random.rand() * 2 * np.pi
                if all(abs(candidate - a) > min_sep for a in angles):
                    angles.append(candidate)
            vectors = np.array([np.cos(angles),np.sin(angles)]).reshape(min_edges,2)
            radii_m = 1 + np.random.rand(min_edges) * (max_radius_m - 1)

            for y in range(grid.shape[0]):
                for x in range(grid.shape[1]):
                    # Perform check in meters for consistency
                    pos_m = np.array([x * self.cell_size, y * self.cell_size])
                    rel_pos_m = pos_m - obs_m
                    
                    interior = True
                    for vec, dist_m in zip(vectors, radii_m):
                        if np.dot(vec, rel_pos_m) - dist_m > 0:
                            interior = False
                        elif np.linalg.norm(rel_pos_m) > max_radius_m:
                                # new_vec = np.array([x-cx,y-cy])
                                # vectors = np.vstack([vectors,new_vec])
                                interior = False
                    if interior:
                        grid[y,x] = 1

        return grid
    
    # DELETE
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