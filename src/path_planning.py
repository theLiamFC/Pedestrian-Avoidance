import numpy as np
import time
from scipy.optimize import minimize
from queue import PriorityQueue
import cvxpy as cp
from scipy.spatial.distance import cdist

class PathPlanner:
    def __init__(self, cell_size=0.5):
        self.cell_size = cell_size
        self.start = None
        self.goal = None
        self.map = None

        self.as_path_m = None
        self.trace_m = None
        self.costs_m = None
        self.cfs_path_m = None

        self.success = False

    def astar(self, map, start, goal):
        self.map = map
        self.start = tuple(np.round(np.array(start) / self.cell_size).astype(int))
        self.goal = tuple(np.round(np.array(goal) / self.cell_size).astype(int))

        start_time = time.perf_counter()
        trace, costs = self._astar_cell()
        end_time = time.perf_counter()

        print("-"*80)
        print(f"A* Run Time: {end_time - start_time}")
        print("-"*80)

        start_time = time.perf_counter()
        as_path_m = self._reconstruct_path(trace) * self.cell_size
        trace_m, costs_m = self._cell2meter(trace, costs)
        end_time = time.perf_counter()

        print("-"*80)
        print(f"Path Reconstruction Run Time: {end_time - start_time}")
        print("-"*80)

        self.as_path_m = as_path_m
        self.trace_m = trace_m
        self.costs_m = costs_m

        # self.plot_corridors_on_path(time_step=0)

        # self._smooth_path_simple()

        self.cfs_path_m = self._optimize_path()
        self.as_path_m = self.cfs_path_m

        self.plot_corridors_on_path()

        # start_time = time.perf_counter()
        # try:
        #     self.cfs_path_m = self._smooth_path()
        # except Exception as e:
        #     print(f"Smoothing failed: {e}")
        # end_time = time.perf_counter()

        # print("-"*80)
        # print(f"Path Smoothing Run Time: {end_time - start_time}")
        # print("-"*80)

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
    
    def _get_cost(self, a, b, t):
        distance_cost = np.linalg.norm(np.array(a) - np.array(b))
        pedestrian_proximity_cost = (1.2*self.map.grid[b[1],b[0],t])**2

        return distance_cost + pedestrian_proximity_cost
    
    def _astar_cell(self):
        self.success = False
        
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
                new_cost = costs[current] + self._get_cost(current, new_neighbor, next_time)
                new_time = next_time
                
                if new_neighbor not in costs or new_cost < costs[new_neighbor]:
                    costs[new_neighbor] = new_cost
                    times[new_neighbor] = new_time
                    priority = new_cost + self._get_cost(new_neighbor, self.goal, new_time)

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
    
    def _smooth_path_simple(self):
        """Simplified version for debugging"""
        n_points = len(self.as_path_m)
        x = cp.Variable((n_points, 2))
        
        # Simple objective: stay close to reference path
        objective = cp.sum_squares(x - self.as_path_m)
        
        # Minimal constraints
        constraints = [
            x[0, :] == self.as_path_m[0],  # Fix start
            x[-1, :] == self.as_path_m[-1]  # Fix end
        ]
        
        # Add only the first corridor constraint for testing
        if len(self._construct_corridor()) > 0:
            vertices = self._construct_corridor()[0, :, :]
            constraints.extend(self._create_polygon_constraints(x[1, :], vertices))
        
        problem = cp.Problem(cp.Minimize(objective), constraints)
        
        try:
            problem.solve(solver=cp.OSQP, verbose=True)
            print(f"Simple problem status: {problem.status}")
            return x.value if problem.status == cp.OPTIMAL else None
        except Exception as e:
            print(f"Simple optimization error: {e}")
            return None

    def _create_polygon_constraints(self, point, vertices):
        """Fixed version with proper normal vector calculation"""
        constraints = []
        n_vertices = len(vertices)
        
        for i in range(n_vertices):
            v1 = vertices[i]
            v2 = vertices[(i + 1) % n_vertices]
            
            # Edge vector
            edge = v2 - v1
            
            # Normal vector pointing INWARD (critical fix)
            # For a convex polygon with vertices in counter-clockwise order
            normal = np.array([-edge[1], edge[0]])  # 90° counter-clockwise rotation
            
            # Normalize
            normal_length = np.linalg.norm(normal)
            if normal_length > 1e-10:
                normal = normal / normal_length
                
                # Check if normal points inward by testing against polygon center
                center = np.mean(vertices, axis=0)
                to_center = center - v1
                if np.dot(normal, to_center) < 0:
                    normal = -normal  # Flip if pointing outward
                
                # Constraint: normal · (point - v1) <= 0
                constraints.append(normal @ (point - v1) >= 0)
        
        return constraints

    
    def _optimize_path(self):
        if self.as_path_m is None:
            raise Exception("No path available to optimize.")
        
        safety_corridor = self._construct_corridor()
        n = len(self.as_path_m)
        x = cp.Variable((n, 2))
        weights = [1.0, 10.0] # deviation from path, strain energy

        objective = 0
    
        # Deviation from path
        for i in range(n):
            objective += weights[0] * cp.sum_squares(x[i, :] - self.as_path_m[i])
        
        # Strain energy
        for i in range(1, n - 1):
            acceleration = x[i+1, :] - 2*x[i, :] + x[i-1, :]
            objective += weights[1] * cp.sum_squares(acceleration)

        constraints = []

        constraints.append(x[0, :] == self.as_path_m[0]) # make continuous?
        constraints.append(x[-1, :] == self.as_path_m[-1])

        for i in range(1, n - 1):
            i = min(i - 1, len(safety_corridor) - 1)
            
            if len(self._construct_corridor()) > 0:
                vertices = self._construct_corridor()[0, :, :]
                constraints.extend(self._create_polygon_constraints(x[1, :], vertices))

        try:
            problem = cp.Problem(cp.Minimize(objective), constraints)
            problem.solve(solver=cp.OSQP, verbose=True)
            
            if problem.status == cp.OPTIMAL:
                optimized_path = x.value
                print(f"Optimization successful! Cost: {problem.value:.4f}")
                return optimized_path
            else:
                print(f"Optimization failed with status: {problem.status}")
                return self.as_path_m
                
        except Exception as e:
            print(f"Optimization error: {e}")
            return self.as_path_m


        
    def _construct_corridor(self):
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

            beta = 0.95 # rate of shrinkage
            stat = self._validate_corridor(vertices, i)
            while stat != 0:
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

                stat = self._validate_corridor(vertices, i)

            corridor[i, :, :] = vertices

        return corridor

    def _validate_corridor(self, vertices, t):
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

            p_feasible = self.map.grid[cell_y, cell_x, t] < 1 

            if not p_feasible:
                return -1
            
        # Check edge / obstacle intersection
        for i in [1,3,2,0]:
        # for i in range(len(vertices)):
            start = vertices[i, :]
            end = vertices[(i+1)%len(vertices), :]

            num_samples = int(np.linalg.norm(end - start) / (self.cell_size / 2))
            num_samples = max(num_samples, 5)

            for j in range(num_samples+1):
                alpha = j / num_samples
                point = start * (1 - alpha) + end * alpha

                x, y = point
                cell_x = int(x / self.cell_size)
                cell_y = int(y / self.cell_size)

                if self.map.grid[cell_y, cell_x, t] >= 1:
                    return i
            
        return 0
        

    # TESTING PLOT FUNCTIONS
    def plot_corridors_on_path(self, time_step=0):
        """
        Test function to plot the A* path with corridor polygons overlaid using existing corridor functions
        
        Args:
            time_step: Which time step to show obstacles for
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        
        if self.as_path_m is None:
            print("No A* path available. Run astar() first.")
            return
        
        # Set as_path_m for corridor construction (your function expects this)
        self.as_path_m = np.array(self.as_path_m)
        
        # Use your existing corridor construction function
        start_time = time.perf_counter()
        corridors = self._construct_corridor()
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
            polygon = patches.Polygon(vertices, closed=True, 
                                    fill=True, alpha=0.3, 
                                    edgecolor='red', facecolor='orange', 
                                    linewidth=2, linestyle='--')
            ax.add_patch(polygon)
        
        # Plot the original A* path
        if len(self.as_path_m) > 1:
            path_x = [p[0] for p in self.as_path_m]
            path_y = [p[1] for p in self.as_path_m]
            ax.plot(path_x, path_y, 'bo-', linewidth=3, markersize=8, 
                label='A* Path', alpha=0.8)
            
            # Add direction arrows
            for i in range(0, len(self.as_path_m)-1, max(1, len(self.as_path_m)//8)):
                dx = self.as_path_m[i+1][0] - self.as_path_m[i][0]
                dy = self.as_path_m[i+1][1] - self.as_path_m[i][1]
                ax.arrow(self.as_path_m[i][0], self.as_path_m[i][1], 
                        dx*0.3, dy*0.3, head_width=0.15, head_length=0.15, 
                        fc='blue', ec='blue', alpha=0.8)
        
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
        ax.set_title(f'A* Path with Convex Feasible Set Corridors (Time Step: {time_step})', 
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
