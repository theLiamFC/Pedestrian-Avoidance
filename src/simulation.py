import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time

from src.map_simulator import MapSim
from src.path_planning import PathPlanner
from src.multi_target_ekf import MultiTargetEKF as MTEKF
from src.apf import gen_apf

class Simulation:
    def __init__(
            self, 
            width, 
            height, 
            cell_size, 
            seed=26,
            pedestrians=20,
            duration=10,
            deltaT=0.1,
        ):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.duration = duration
        self.deltaT = deltaT,
        self.steps = int(duration // deltaT)

        self.map = MapSim(
            width=self.width, 
            height=self.height, 
            cell_size=self.cell_size, 
        )
        self.mFilter = self._init_filter()
        self.planner = PathPlanner(
            cell_size=self.cell_size
        )
        self.num_pedestrians = pedestrians
        np.random.seed(seed)

    def _init_filter(self):
        # EKF parameters
        INIT_COV = np.diag([0.5, 0.5, 0.1, 0.1])**2
        PROC_NOISE_STD = [0.1, 0.1, 0.05, 0.01]  # x, y, theta, v
        PROC_NOISE_COV = np.diag([s**2 for s in PROC_NOISE_STD])
        MEAS_NOISE_STD = [0.5, 0.5]  # x, y
        MEAS_NOISE_COV = np.diag([s**2 for s in MEAS_NOISE_STD])
        ASSOCIATION_THRESH = 3.0 # norm value for matching targets to measurements
        MISS_THRESH = 5 # num missed steps before removing target

        # Dynamics and Measurement functions (same as in ekf.py example)
        def dynamics_fn(state, u, dt):
            x, y, theta, v = state.flatten()
            x_next = x + v * np.cos(theta) * dt
            y_next = y + v * np.sin(theta) * dt
            theta_next = theta
            v_next = v
            return np.array([x_next, y_next, theta_next, v_next]).reshape(4, 1)

        def measurement_fn(state):
            return np.array([state[0], state[1]]).reshape(2, 1)

        def A_matrix_fn(state, u, dt):
            _, _, theta, v = state.flatten()
            return np.array([
                [1, 0, -v * np.sin(theta) * dt, np.cos(theta) * dt],
                [0, 1, v * np.cos(theta) * dt, np.sin(theta) * dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])

        def C_matrix_fn(state):
            return np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0]
            ])

        # Initialize MultiTargetEKF
        mtekf = MTEKF(
            INIT_COV, PROC_NOISE_COV, MEAS_NOISE_COV,
            dynamics_fn, A_matrix_fn, measurement_fn, C_matrix_fn,
            deltaT=self.deltaT, association_thresh=ASSOCIATION_THRESH, miss_thresh=MISS_THRESH
        )

        return mtekf

    def simulate(self, start, goal, dynamic=True):
        # Compute map for all time, assume static map is known
        static_grid = self.map.build(steps=self.steps, ped_radius=0.4, dynamic=dynamic)

        loc = start
        global_path = np.zeros((self.steps, 3)) # [[x, y, theta]]
        for i in self.steps:
            if global_path[i] == goal:
                self.path = global_path
                break

            # Perception
            meas_pedestrians = self.map.sense(step=i, loc=global_path[i], radius=1)
            # est_pedestrians = self.mFilter.update(meas_pedestrians)

            # Planning
            apf = gen_apf(start, static_grid, meas_pedestrians)
            path = self.planner.astar_real(apf, global_path[i], goal)
            global_path[i:,:] = path

    def plot_static_path_analysis(self, time_step=0):
        """
        Create a static plot showing the optimal path, cost-coded trace, and pedestrian paths
        
        Args:
            time_step: Which time step to show pedestrian positions for (default: 0 for initial)
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        
        # Plot occupancy grid for the specified time step
        if self.grid is not None and time_step < self.grid.shape[2]:
            for i in range(self.map.height_cells):
                for j in range(self.map.width_cells):
                    if self.grid[i, j, time_step] == 1:
                        x_start = j * self.cell_size
                        x_end = (j + 1) * self.cell_size
                        y_start = i * self.cell_size
                        y_end = (i + 1) * self.cell_size
                        ax.fill([x_start, x_end, x_end, x_start],
                                [y_start, y_start, y_end, y_end],
                                color='lightgray', alpha=0.5, edgecolor='gray', linewidth=0.5)
        
        # Plot pedestrian trajectories in red
        if self.pedestrians is not None:
            # Generate colors for each pedestrian
            colors = plt.cm.Reds(np.linspace(0.4, 0.9, self.map.num_pedestrians))
            
            # for ped_idx in range(self.map.num_pedestrians):
            #     # Get full trajectory for this pedestrian
            #     ped_trajectory = self.pedestrians[:, ped_idx] * self.cell_size
            #     ax.plot(ped_trajectory[:, 0], ped_trajectory[:, 1], 
            #             color=colors[ped_idx], alpha=0.6, linewidth=1.5, 
            #             label='Pedestrian Paths' if ped_idx == 0 else "")
            
            # Plot current pedestrian positions
            current_peds = self.pedestrians[time_step] * self.cell_size
            ax.scatter(current_peds[:, 0], current_peds[:, 1],
                    c='red', s=40, zorder=5, alpha=0.8, edgecolors='darkred', linewidth=1)
        
        # Plot A* trace with cost-based color coding
        if self.trace and self.costs:
            # Normalize costs for color mapping
            cost_values = list(self.costs.values())
            if cost_values:
                norm = plt.Normalize(vmin=min(cost_values), vmax=max(cost_values))
                plasma_cmap = plt.get_cmap('plasma')
                
                # Plot trace connections with cost-based colors
                for node, parent in self.trace.items():
                    if parent is not None:
                        # Trace coordinates are already in meters - no conversion needed
                        node_m = node
                        parent_m = parent
                        
                        cost_value = self.costs.get(parent, 0)
                        color = plasma_cmap(norm(cost_value))
                        
                        ax.plot([parent_m[0], node_m[0]], [parent_m[1], node_m[1]], 
                                color=color, alpha=1.0, linewidth=1.5, zorder=2)
                
                # Plot visited nodes - coordinates already in meters
                # visited_nodes = list(self.trace.keys())
                # if visited_nodes:
                #     visited_x, visited_y = zip(*visited_nodes)
                #     ax.scatter(visited_x, visited_y, c='orange', s=5, alpha=0.9,
                #             zorder=3, label='Visited Nodes')
                
                # Add colorbar for cost visualization
                sm = plt.cm.ScalarMappable(cmap=plasma_cmap, norm=norm)
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
                cbar.set_label('A* Cost', rotation=270, labelpad=20)
        
        # Plot optimal path in blue - path is already in meters
        # if self.path is not None and len(self.path) > 1:
        #     path_x = [node[0] for node in self.planner.cfs_path_m]
        #     path_y = [node[1] for node in self.planner.cfs_path_m]
        #     ax.plot(path_x, path_y, 'red', linewidth=5, alpha=0.9,
        #             zorder=6, label='Optimized Path')
            
        #     # path_x = [node[0] for node in self.path]
        #     # path_y = [node[1] for node in self.path]
        #     # ax.plot(path_x, path_y, 'blue', linewidth=5, alpha=0.9,
        #     #         zorder=6, label='A* Path')
            
        #     # Add arrows to show direction
        #     for i in range(0, len(self.path)-1, max(1, len(self.path)//10)):
        #         dx = self.path[i+1][0] - self.path[i][0]
        #         dy = self.path[i+1][1] - self.path[i][1]
        #         ax.arrow(self.path[i][0], self.path[i][1], dx*0.3, dy*0.3,
        #                 head_width=0.1, head_length=0.1, fc='blue', ec='blue', alpha=0.8)
        
        # Mark start and goal points
        if hasattr(self, 'start') and self.start:
            ax.scatter(self.start[0], self.start[1], c='green', s=200,
                    marker='o', zorder=8, label='Start', edgecolors='darkgreen', linewidth=2)
        
        if hasattr(self, 'goal') and self.goal:
            ax.scatter(self.goal[0], self.goal[1], c='darkblue', s=200,
                    marker='s', zorder=8, label='Goal', edgecolors='black', linewidth=2)
        
        # Formatting
        ax.set_title(f'A* Path Planning Tree', fontsize=16, fontweight='bold')
        ax.set_xlabel('Width (meters)', fontsize=12)
        ax.set_ylabel('Height (meters)', fontsize=12)
        ax.grid(alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Add grid lines for cells
        for i in range(0, int(self.width/self.cell_size) + 1):
            ax.axvline(x=i * self.cell_size, color='lightgray', alpha=0.3, linewidth=0.5)
        for i in range(0, int(self.height/self.cell_size) + 1):
            ax.axhline(y=i * self.cell_size, color='lightgray', alpha=0.3, linewidth=0.5)
        
        plt.tight_layout()
        plt.show()

    def animate_path(self):
        """
        Animate the path planning debug visualization
        """        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(0, self.map.width)
        ax.set_ylim(0, self.map.height)
        ax.set_xlabel('Width')
        ax.set_ylabel('Height')
        ax.grid(alpha=0.3)
        
        # Initialize colorbar variables
        colorbar_created = False
        cbar = None
        
        def animate_frame(frame):
            nonlocal colorbar_created, cbar
            
            ax.clear()
            ax.set_xlim(0, self.map.width)
            ax.set_ylim(0, self.map.height)
            ax.set_xlabel('Width')
            ax.set_ylabel('Height')
            ax.set_title(f'Animated Path Debug - Time Step {frame}')
            ax.grid(alpha=0.3)
            
            # Plot occupancy grid for current time step
            if self.grid is not None:
                for i in range(self.map.height_cells):
                    for j in range(self.map.width_cells):
                        if frame < self.grid.shape[2] and self.grid[i, j, frame] == 1:
                            x_start = j * self.cell_size
                            x_end = (j + 1) * self.cell_size
                            y_start = i * self.cell_size
                            y_end = (i + 1) * self.cell_size
                            
                            ax.fill([x_start, x_end, x_end, x_start],
                                [y_start, y_start, y_end, y_end],
                                color='grey', alpha=0.7)
            
            # Plot current pedestrian positions
            if self.pedestrians is not None and frame < len(self.pedestrians):
                current_peds = self.pedestrians[frame] * self.cell_size
                ax.scatter(current_peds[:, 0], current_peds[:, 1],
                        c='red', s=50, zorder=5, label='Pedestrians')
            
            # Plot the complete planned path
            if self.path is not None and len(self.path) > 1:
                path_x = [node[0] for node in self.path]
                path_y = [node[1] for node in self.path]
                ax.plot(path_x, path_y, 'yellow', linewidth=4, alpha=0.7,
                    zorder=4, label='Planned Path')
                
            if self.planner.as_path_m is not None and len(self.planner.as_path_m) > 1:
                path_x = [node[0] for node in self.planner.as_path_m]
                path_y = [node[1] for node in self.planner.as_path_m]
                ax.plot(path_x, path_y, 'grey', linewidth=4, alpha=0.7,
                    zorder=4, label='A Star Path')
            
            if self.path is not None and len(self.path) > 0:
                # Robot moves one step per time frame
                if frame < len(self.path):
                    # Robot is still moving along path
                    robot_pos = self.path[frame]
                    ax.scatter(robot_pos[0], robot_pos[1], c='cyan', s=150,
                            marker='D', zorder=6, label='Robot', edgecolors='black', linewidth=2)
                    
                    # Show robot's traveled path up to current position
                    if frame > 0:
                        traveled_path = self.path[:frame+1]
                        traveled_x = [p[0] for p in traveled_path]
                        traveled_y = [p[1] for p in traveled_path]
                        ax.plot(traveled_x, traveled_y, 'cyan', 
                            linewidth=6, alpha=0.8, zorder=5, label='Robot Path')
                else:
                    # Robot has reached the goal and stays there
                    robot_pos = self.path[-1]
                    ax.scatter(robot_pos[0], robot_pos[1], c='cyan', s=150,
                            marker='D', zorder=6, label='Robot (Goal)', edgecolors='black', linewidth=2)
                    
                    # Show complete traveled path
                    path_x = [p[0] for p in self.path]
                    path_y = [p[1] for p in self.path]
                    ax.plot(path_x, path_y, 'cyan', 
                        linewidth=6, alpha=0.8, zorder=5, label='Robot Path')
            
            # Mark start and goal points
            if hasattr(self, 'start') and self.start:
                ax.scatter(self.start[0], self.start[1], c='green', s=100,
                        marker='o', zorder=6, label='Start')
            
            if hasattr(self, 'goal') and self.goal:
                ax.scatter(self.goal[0], self.goal[1], c='blue', s=100,
                        marker='s', zorder=6, label='Goal')
            
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.set_xticks(np.arange(0, self.map.width + 1, self.cell_size))
            ax.set_yticks(np.arange(0, self.map.height + 1, self.cell_size))
            ax.set_xlim((0,self.map.width))
            ax.set_ylim((0,self.map.height))
            
            return ax.collections + ax.lines
        
        # Create animation
        anim = animation.FuncAnimation(fig, animate_frame, frames=self.duration,
                                    interval=200, blit=False, repeat=True)
        
        plt.tight_layout()
        plt.show()
        
        return anim
