import numpy as np
import time
from scipy.optimize import minimize
from queue import PriorityQueue
import cvxpy as cp
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class PathPlanner:
    def __init__(self, cell_size=0.5):
        # Mapping
        self.width = None           # meters
        self.height = None          # meters
        self.start = None           # (x, y, theta, v) meters
        self.goal = None            # (x, y, theta, v) meters
        self.map = None             # MapSim object
        self.cell_size = cell_size  # meters / cell

        # Results
        self.as_path_m = None       # a star path, meters
        self.trace_m = None         # a star trace, meters
        self.costs_m = None         # costs, meters
        self.cfs_path_m = None      # convex feasible set path, meters

        self.success = False        # true if feasible path found

    def astar_real(
            self, 
            apf_grid,
            start, goal
        ):
        """
        Find best path using A* method with artificial potential field and simulated target measurements.
        """
        assert start.shape == goal.shape, "Start and goal state mismatch"

        # Remove velocities from states
        start = tuple(np.array(start[0:2]))
        goal = tuple(np.array(goal[0:2]))

        
        frontier = PriorityQueue()
        frontier.put((0, start))  # (priority, position)
        trace = {}
        costs = {}
        trace[start] = None
        costs[start] = 0

        self.success = False

        def _cost(a,b, apf):
            return np.linalg.norm(np.array(a) - np.array(b)) + apf[b[1],b[0]]
        
        def _neighbors(position, grid):
            neighbors = []
            directions = [
                (-1, 1), (0, 1), (1, 1),
                (-1, 0), (0, 0), (1, 0),
                (-1, -1), (0, -1), (1, -1)
            ]

            for (dx, dy) in directions:
                new_neighbor = np.array(position) + np.array([dx, dy])

                if (0 <= new_neighbor[0] < grid.shape[0] and 0 <= new_neighbor[1] < grid.shape[1]):
                    if grid[int(new_neighbor[1]), int(new_neighbor[0])] < 1:
                        neighbors.append(tuple(new_neighbor))

            return neighbors
        
        while not frontier.empty():
            _, current = frontier.get()
            
            if current == goal:
                self.success = True
                break
            
            for new_neighbor in _neighbors(current, apf_grid):
                new_cost = costs[current] + np.linalg.norm(np.array(current) - np.array(new_neighbor)) + apf_grid[new_neighbor[1],new_neighbor[0]]
                
                if new_neighbor not in costs or new_cost < costs[new_neighbor]:
                    costs[new_neighbor] = new_cost
                    priority = new_cost + np.linalg.norm(np.array(new_neighbor) - np.array(goal))

                    frontier.put((priority, new_neighbor))
                    trace[new_neighbor] = current

        def _reconstruct_path(trace):
            if not self.success:
                raise Exception("Goal not found by A Star")
            
            if self.success:
                current = goal

            path = np.array(current)
            
            while current != start:
                current = trace[current]
                path = np.vstack([path, current])
            path = np.vstack([path, start])
            path = np.flip(path,axis=0)

            return path
        
        return _reconstruct_path(trace)

    def astar(self, map, start, goal, plot=False):
        self.map = map
        self.start = tuple(np.round(np.array(start) / self.cell_size).astype(int))
        self.goal = tuple(np.round(np.array(goal) / self.cell_size).astype(int))

        print("-"*80)
        print("Beginning A*...")
        start_time = time.perf_counter()
        trace, costs = self._astar_cell()
        end_time = time.perf_counter()
        print(f"Finished with Run Time: {end_time - start_time}")
        print("-"*80)

        print("-"*80)
        print("Beginning Path Reconstruction...")
        start_time = time.perf_counter()
        as_path_m = self._reconstruct_path(trace) * self.cell_size
        trace_m, costs_m = self._cell2meter(trace, costs)
        end_time = time.perf_counter()
        print(f"Finished with Run Time: {end_time - start_time}")
        print("-"*80)

        self.as_path_m = as_path_m
        self.trace_m = trace_m
        self.costs_m = costs_m

        print("-"*80)
        print("Beginning Corridor Generation...")
        start_time = time.perf_counter()
        self.corridor = self._construct_corridor() # BUG !!! freezes for some seeds: 40
        end_time = time.perf_counter()
        print(f"Finished with Run Time: {end_time - start_time}")
        print("-"*80)

        print("-"*80)
        print("Beginning CFS Path Optimization...")
        try:
            start_time = time.perf_counter()
            self.cfs_path_m = self._optimize_path()
            if plot: self.plot_corridors_on_path()
            end_time = time.perf_counter()
            print(f"Finished with Run Time: {end_time - start_time}")
            print("-"*80)

            return self.cfs_path_m, self.trace_m, self.costs_m
        except Exception as e:
            print("CFS failed => using A* path")
            print("-"*80)
            return as_path_m, trace_m, costs_m

    def _cell2meter(self, trace, costs):
        trace_m = {}
        costs_m = {}
        
        for key, value in trace.items():
            if key is not None:
                key_m = ((key[0] + 0.5) * self.cell_size, (key[1] + 0.5) * self.cell_size)
            else:
                key_m = None
                
            if value is not None:
                value_m = ((value[0] + 0.5) * self.cell_size, (value[1] + 0.5) * self.cell_size)
            else:
                value_m = None
                
            trace_m[key_m] = value_m
        
        for key, cost in costs.items():
            key_m = ((key[0] + 0.5) * self.cell_size, (key[1] + 0.5) * self.cell_size)
            costs_m[key_m] = cost  # Cost values remain the same
        
        return trace_m, costs_m

    def _get_neighbors(self, position, t):
        neighbors = []
        directions = [
            (-1, 1), (0, 1), (1, 1),
            (-1, 0), (0, 0), (1, 0),
            (-1, -1), (0, -1), (1, -1)
        ]

        for (dx, dy) in directions:
            new_neighbor = np.array(position) + np.array([dx, dy])

            if (0 <= new_neighbor[0] < self.map.width_cells and 0 <= new_neighbor[1] < self.map.height_cells):
                if self.map.grid[int(new_neighbor[1]), int(new_neighbor[0]), t] < 1:
                    neighbors.append(tuple(new_neighbor))

        return neighbors
    
    def _get_cost(self, a, b, t, apf):
        distance_cost = np.linalg.norm(np.array(a) - np.array(b))
        pedestrian_proximity_cost = (1.2*self.map.grid[b[1],b[0],t])**2
        apf_cost = apf[b[1],b[0]]

        return distance_cost + apf_cost

        return distance_cost + pedestrian_proximity_cost
    
    def _astar_cell(self):
        self.success = False

        apf_time = np.zeros(self.map.grid.shape)
        for t in range(self.map.grid.shape[2]):
            apf_time[:,:,t] = self._gen_apf(self.map.grid[:,:,t], self.map.ped_pos_traj[t])
        
        frontier = PriorityQueue()
        frontier.put((0, self.start, 0))  # (priority, position, time)
        
        trace = {}
        costs = {}
        times = {}
        
        trace[self.start] = None
        costs[self.start] = 0
        times[self.start] = 0
        
        while not frontier.empty():
            _, current, current_time = frontier.get()
            
            if current == self.goal:
                self.success = True
                break
            
            # Use actual time step instead of cost-based calculation
            next_time = min(current_time + 1, self.map.steps - 1)
            
            for new_neighbor in self._get_neighbors(current, next_time):
                new_cost = costs[current] + self._get_cost(current, new_neighbor, next_time, apf_time[:,:,next_time])
                new_time = next_time
                
                if new_neighbor not in costs or new_cost < costs[new_neighbor]:
                    costs[new_neighbor] = new_cost
                    times[new_neighbor] = new_time
                    priority = new_cost + self._get_cost(new_neighbor, self.goal, new_time,  apf_time[:,:,next_time])

                    frontier.put((priority, new_neighbor, new_time))
                    trace[new_neighbor] = current
        
        return trace, costs

    def _reconstruct_path(self, trace):
        current = self.goal

        if not self.success:
            raise Exception("Goal not found by A Star")
        
        path = np.array(current)
        
        while current != self.start:
            path = np.vstack([path, current])
            current = trace[current]
        path = np.vstack([path, self.start])
        path = np.flip(path,axis=0)

        return path
    
    def _optimize_path(self):
        if self.as_path_m is None or self.corridor is None:
            raise Exception("No path available to optimize.")

        n = len(self.as_path_m)
        x = cp.Variable((n, 2))
        weights = [1, 10] # deviation from path, strain energy

        objective = 0
    
        # Deviation from path
        for i in range(n):
            objective += weights[0] * cp.sum_squares(x[i, :] - self.as_path_m[i])
        
        # Strain energy
        for i in range(1, n - 1):
            acceleration = x[i+1, :] - 2*x[i, :] + x[i-1, :]
            objective += weights[1] * cp.sum_squares(acceleration)

        constraints = []

        constraints.append(x[0, :] == self.as_path_m[0])
        constraints.append(x[-1, :] == self.as_path_m[-1])

        for i in range(1, n - 1):
            i = min(i - 1, len(self.corridor) - 1)
            
            if len(self._construct_corridor()) > 0:
                vertices = self._construct_corridor()[0, :, :]
                constraints.extend(self._halfspace_constraints(x[1, :], vertices))

        problem = cp.Problem(cp.Minimize(objective), constraints)
        problem.solve(
            solver=cp.OSQP,
            verbose=True,
            # eps_abs=1e-2, # relaxed tol
            # eps_rel=1e-2, # relaxed tol
            # adaptive_rho=True
        )

        if problem.status == cp.OPTIMAL or cp.OPTIMAL_INACCURATE:
            optimized_path = x.value
            return optimized_path
        else:
            raise RuntimeError
                
    def _halfspace_constraints(self, point, vertices):
        constraints = []
        n_vertices = len(vertices)
        
        for i in range(n_vertices):
            v1 = vertices[i]
            v2 = vertices[(i + 1) % n_vertices]
            edge = v2 - v1
            normal = np.array([-edge[1], edge[0]])

            normal_length = np.linalg.norm(normal)
            if normal_length > 1e-10:
                normal = normal / normal_length
                
                # Add Half Space Constraint
                constraints.append(normal @ (point - v1) <= 0)
        
        return constraints

    def _construct_corridor(self, threshold=0.85):
        if not self.as_path_m.any():
            raise Exception("Path has not been computed with A*")
        
        corridor = np.zeros((len(self.as_path_m)-2, 4, 2))
        
        for i in range(len(self.as_path_m)-2):
            p0 = self.as_path_m[i]
            p1 = self.as_path_m[i+1]

            dir = np.array(p1 - p0)
            length = np.linalg.norm(dir)

            unit_dir = dir / length
            p_unit_dir = np.array([-unit_dir[1], unit_dir[0]])

            parallel_extentension = 0.2 # meters
            p0_x = p0 - unit_dir * parallel_extentension
            p1_x = p1 + unit_dir * parallel_extentension

            perp_extension = 0.6 # meters
            spread = np.array([
                - p_unit_dir * perp_extension, # Bottom left
                + p_unit_dir * perp_extension, # Bottom right
                + p_unit_dir * perp_extension, # Top right
                - p_unit_dir * perp_extension # Top left
            ])

            collapsed_vertices = np.array([
                p0_x, 
                p0_x, 
                p1_x,
                p1_x 
            ])

            vertices = collapsed_vertices + spread

            beta = 0.98 # rate of shrinkage
            stat = self._validate_corridor(vertices, i, threshold)
            tries = 0
            while stat != 0 and tries < 100:
                tries += 1
                if stat == 0: 
                    shrink = np.array([beta,beta,1,1]).reshape(4,1) # shrink bottom
                elif stat == 1: 
                    shrink = np.array([1,beta,beta,1]).reshape(4,1) # shrink right
                elif stat == 2: 
                    shrink = np.array([1,1,beta,beta]).reshape(4,1) # shrink top
                elif stat == 3: 
                    shrink = np.array([beta,1,1,beta]).reshape(4,1) # shrink left
                else: 
                    shrink = beta * np.array([1,1,1,1]).reshape(4,1) # shrink all

                vertices = collapsed_vertices + spread * shrink
                beta *= beta

                stat = self._validate_corridor(vertices, i, threshold)

            corridor[i, :, :] = vertices

        self.corridor = corridor

        return corridor

    def _validate_corridor(self, vertices, t, threshold=1.0):
        '''
        Ensure that the corridor is within the map and not intersecting with any obstacles
        '''
        # Check vertex / obstacle / boundary intersection
        for i, point in enumerate(vertices):
            x,y = point

            cell_x = int(x / self.cell_size)
            cell_y = int(y / self.cell_size)

            x_bounds = (0 <= cell_x) and (cell_x < self.map.width_cells)
            y_bounds = (0 <= cell_y) and (cell_y < self.map.height_cells)
            if not (x_bounds and y_bounds):
                return -1

            p_feasible = self.map.grid[cell_y, cell_x, t] < threshold 

            if not p_feasible:
                return -1
            
        # Check edge / obstacle intersection
        # edge_order = [0, 1, 2, 3]
        # np.random.shuffle(edge_order)
        # for i in edge_order:
        for i in [1,3,2,0]:
            start = vertices[i, :]
            end = vertices[(i+1)%len(vertices), :]

            num_samples = int(np.linalg.norm(end - start) / (self.cell_size / 2))
            num_samples = max(num_samples, 10)

            for j in range(num_samples+1):
                alpha = j / num_samples
                point = start * (1 - alpha) + end * alpha

                x, y = point
                cell_x = int(x / self.cell_size)
                cell_y = int(y / self.cell_size)

                if self.map.grid[cell_y, cell_x, t] >= threshold:
                    return i
            
        return 0
        
    def _gen_apf(self, start, grid, target_list, target_buffer=3):
        """
        Generate an artificial potential field of grid size where target_list contains states
        of targets to avoid. Final APF is normalized between [0,1].
        """
        # APF parameters
        alpha_s = 0.5       # log for force field, higher => tighter to obstacle
        alpha_d = 0.5       # log for force field, higher => tighter to obstacle
        beta_s = 5.0        # max distance before 0 apf
        beta_d = 50.0       # max distance before 0 apf
        power = 3           # power of sin curve, higher => tighter theta
        speed_mult = 0.2    # alters effect of speed on dynamic field

        # Current robot state
        rx, ry, rvx, rvy = start
        r_speed = np.linalg.norm([rvx, rvy])

        # Grid initialization
        apf = np.zeros((grid.shape[0], grid.shape[1]))
        X, Y = np.meshgrid(np.arange(grid.shape[1]), np.arange(grid.shape[0]))

        for target in target_list:
            if 0 <= target[0] < grid.shape[1] and 0 <= target[1] < grid.shape[0]:
                # Target state
                tx, ty, tvx, tvy = target
                t_speed = np.linalg.norm([tvx, tvy])
                t_theta = np.arctan2(tvy, tvx)

                # Grid point values
                g_vec_x = rx - X
                g_vec_y = ry - Y
                g_vec_norm = np.sqrt(g_vec_x**2 + g_vec_y**2)
                g_vec_norm = np.where(g_vec_norm == 0, 1e-6, g_vec_norm)
                g_vel_x = r_speed * g_vec_x / g_vec_norm
                g_vel_y = r_speed * g_vec_y / g_vec_norm

                # Relative values
                rel_vel_x = g_vel_x - tvx
                rel_vel_y = g_vel_y - tvy
                rel_speed = np.sqrt(rel_vel_x**2 + rel_vel_y**2)
                rel_dist_x = tx - X
                rel_dist_y = ty - Y
                rel_dist = np.maximum(np.sqrt(rel_dist_x**2 + rel_dist_y**2), 1)
                rel_theta = np.arctan2(rel_dist_y, rel_dist_x)

                # Dynamic field
                if t_speed > 0.0:
                    rel_mult = np.exp(speed_mult * rel_speed)
                    dynamic_field = rel_mult * np.log(rel_dist / (beta_d)) / np.log(alpha_d) * np.maximum(0, np.sin((rel_theta - t_theta - np.pi/2)))**power
                    apf += np.clip(dynamic_field / np.max(dynamic_field),0,1)

                # Static field
                buffer_dist = np.maximum(rel_dist-target_buffer, 1e-2)
                static_field = np.log((buffer_dist) / beta_s) / np.log(alpha_s)
                apf += np.clip(static_field / np.max(static_field),0,1)

        return np.clip(apf, 0, 1)

    # TESTING PLOT FUNCTIONS
    def plot_corridors_on_path(self, time_step=0):
        """
        Test function to plot the A* path with corridor polygons overlaid using existing corridor functions
        
        Args:
            time_step: Which time step to show obstacles for
        """
        
        if self.as_path_m is None:
            print("No A* path available. Run astar() first.")
            return
        
        # Set as_path_m for corridor construction (your function expects this)
        self.as_path_m = np.array(self.as_path_m)
        
        # Use your existing corridor construction function
        start_time = time.perf_counter()
        corridors = self.corridor
        end_time = time.perf_counter()

        print("-"*80)
        print(f"Corridor Generation Time: {end_time - start_time}")
        print("-"*80)
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Plot the map grid/obstacles for the specified time step
        if self.map and hasattr(self.map, 'grid') and time_step < self.map.grid.shape[2]:
            for i in range(self.map.height_cells):
                for j in range(self.map.width_cells):
                    if self.map.grid[i, j, time_step] >= 1.0:  # Obstacle present
                        x_start = j * self.cell_size
                        x_end = (j + 1) * self.cell_size
                        y_start = i * self.cell_size
                        y_end = (i + 1) * self.cell_size
                        ax.fill([x_start, x_end, x_end, x_start],
                            [y_start, y_start, y_end, y_end],
                            color='lightgray', alpha=0.7, edgecolor='gray', linewidth=0.5)
        
        # Plot each corridor polygon using your corridor data structure
        for i in range(len(corridors) - 1):  # corridors has one less entry than path points
            # Extract the 4 vertices from your corridor format
            # Your format: corridor[i, :] contains 4 vertices as [v1, v2, v3, v4]
            # Each vertex is a 2D point
            corridor_data = corridors[i, :, :]
            
            # Reshape to get 4 vertices of 2D points
            vertices = corridor_data.reshape(4, 2)
            
            # Create polygon patch
            if i==0:
                polygon = patches.Polygon(vertices, closed=True, 
                                        fill=True, alpha=0.3, 
                                        edgecolor='red', facecolor='orange', 
                                        linewidth=2, linestyle='--', label='Safety Corridor')
            else:
                polygon = patches.Polygon(vertices, closed=True, 
                                        fill=True, alpha=0.3, 
                                        edgecolor='red', facecolor='orange', 
                                        linewidth=2, linestyle='--')
            ax.add_patch(polygon)
        
        # Plot the original A* path
        if len(self.as_path_m) > 1:
            path_x = [p[0] for p in self.as_path_m]
            path_y = [p[1] for p in self.as_path_m]
            ax.plot(path_x, path_y, 'b', linewidth=4, markersize=8, 
                label='A* Path', alpha=0.8)
                
        # Plot the original A* path
        if len(self.cfs_path_m) > 1:
            path_x = [p[0] for p in self.cfs_path_m]
            path_y = [p[1] for p in self.cfs_path_m]
            ax.plot(path_x, path_y, 'r', linewidth=4, markersize=8, 
                label='CFS Path', alpha=0.8)
        
        # Mark start and goal points
        if len(self.as_path_m) > 0:
            start_point = self.as_path_m[0]
            goal_point = self.as_path_m[-1]
            
            ax.scatter(start_point[0], start_point[1], c='green', s=200,
                    marker='o', zorder=10, label='Start', 
                    edgecolors='darkgreen', linewidth=3)
            ax.scatter(goal_point[0], goal_point[1], c='red', s=200,
                    marker='s', zorder=10, label='Goal', 
                    edgecolors='darkred', linewidth=3)
        
        # Formatting
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.set_title(f'Optimized A* Path Using Convex Feasible Set Corridors', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.set_aspect('equal')
        
        # Set appropriate limits
        if self.map:
            ax.set_xlim(0, self.map.width)
            ax.set_ylim(0, self.map.height)
        
        plt.tight_layout()
        plt.show()
        
        print(f"Plotted {len(corridors)} corridors")
        print(f"Corridor validation status for time step {time_step}")


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    o_grid = np.zeros((100,100))

    ths = 3 # target half size
    target_list = np.array([[25,25,0,0],
                            [25,75,0,0],
                            [75,75,0,0],
                            [75,25,0,0]])
    # target_list = np.array([[50,50,0,0]])
    
    for t in target_list:
        o_grid[t[0]-ths:t[0]+ths,t[1]-ths:t[1]+ths] = 1

    planner = PathPlanner(cell_size=1)

    r_pos = np.array([50,40,0,0])
    win = 60

    target_list_off = target_list.copy()
    target_list_off[:,0:2] = target_list_off[:,0:2] - r_pos[0:2] + win//2
    r_pos_off = r_pos.copy()
    r_pos_off[0:2] = r_pos_off[0:2] - win//2

    o_grid_sect = o_grid[r_pos[1]-win//2:r_pos[1]+win//2,r_pos[0]-win//2:r_pos[0]+win//2]
    apf_sect = planner._gen_apf(r_pos, o_grid_sect, target_list_off, ths)

    # plt.imshow(o_grid, origin='lower')
    # plt.show()
    # plt.imshow(o_grid_sect, origin='lower')
    # plt.show()

    goal = np.array([75,60,0,0])
    path, trace, costs = planner.astar_real(o_grid_sect, apf_sect, r_pos_off[0:2], r_pos, goal)

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(apf_sect, origin='lower')

    path_x = [p[0] for p in path]
    path_y = [p[1] for p in path]
    ax.plot(path_x, path_y, 'b', linewidth=4, markersize=8, 
        label='A* Path', alpha=0.8)
    plt.show()

    print(path)