import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from src.pedestrian_simulator import PedestrianSim
from src.occupancy_grid import OccupancyGrid
from src.path_planning import PathPlanner

class Simulation:
    def __init__(
            self, 
            width, 
            height, 
            cell_size, 
            seed=26, 
            pedestrians=20,
            duration=100,
        ):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.duration = duration

        self.ped_sim = PedestrianSim(num_pedestrians=pedestrians, width=self.width, height=self.height, seed=seed)
        self.o_grid = OccupancyGrid(width=self.width, height=self.height, cell_size=self.cell_size, steps=self.duration)
        self.planner = PathPlanner(cell_size=self.cell_size)

        self.trace = None
        self.costs = None
        self.grid = None
        self.pedestrians = None
        self.path = None

    def simulate(
            self, 
            start, 
            goal, 
        ):
        ped_trajectory = self.ped_sim.simulate(steps=self.duration)

        grid = self.o_grid.update_grid(ped_trajectory)

        trace, costs = self.planner.astar(self.o_grid, start, goal)


        self.trace = trace
        self.costs = costs
        self.grid = grid
        self.pedestrians = ped_trajectory

        path = self.planner.reconstruct_path(trace)

        self.path = path

    def plot_path(self):
        plt.figure(figsize=(8, 8))
        plt.xlim(0, self.ped_sim.width)
        plt.ylim(0, self.ped_sim.height)
        
        # Plot the occupancy grid with grey cells for occupied areas
        for i in range(self.o_grid.height_cells):
            for j in range(self.o_grid.width_cells):
                if self.grid[i, j] == 1:  # Occupied cell
                    # Calculate cell boundaries
                    x_start = j * self.cell_size
                    x_end = (j + 1) * self.cell_size
                    y_start = i * self.cell_size
                    y_end = (i + 1) * self.cell_size
                    
                    # Draw grey rectangle for occupied cell
                    plt.fill([x_start, x_end, x_end, x_start],
                            [y_start, y_start, y_end, y_end],
                            color='grey', alpha=0.5)
        
        # Plot pedestrians
        plt.scatter(self.ped_sim.pedestrians[:, 0], self.ped_sim.pedestrians[:, 1], 
                    c='red', s=50, label='Pedestrians')
        
        # Plot path if it exists and is valid
        if self.path is not None and len(self.path) > 0:
            plt.plot(self.path[:, 0], self.path[:, 1], 'b-', linewidth=3, 
                    label='Path', alpha=0.8)
            
            # Mark start and end points
            plt.scatter(self.path[0, 0], self.path[0, 1], c='green', s=100, 
                    marker='o', zorder=5, label='Start')
            plt.scatter(self.path[-1, 0], self.path[-1, 1], c='blue', s=100, 
                    marker='s', zorder=5, label='Goal')
        else:
            print("Warning: No valid path found to plot")
        
        plt.title('Pedestrian Simulation with Occupancy Grid')
        plt.xlabel('Width')
        plt.ylabel('Height')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.xticks(np.arange(0, self.ped_sim.width + 1, self.cell_size))
        plt.yticks(np.arange(0, self.ped_sim.height + 1, self.cell_size))
        plt.tight_layout()
        plt.show()

    def plot_path_debug(self):
        plt.figure(figsize=(10, 8))
        plt.xlim(0, self.ped_sim.width)
        plt.ylim(0, self.ped_sim.height)
        
        # Plot the occupancy grid with grey cells for occupied areas
        height, width, _ = self.grid.shape
        cell_size = self.ped_sim.width / width  # Assuming square cells
        
        for i in range(height):
            for j in range(width):
                if self.grid[i, j] == 1:  # Occupied cell
                    # Calculate cell boundaries
                    x_start = j * cell_size
                    x_end = (j + 1) * cell_size
                    y_start = i * cell_size
                    y_end = (i + 1) * cell_size
                    
                    # Draw grey rectangle for occupied cell
                    plt.fill([x_start, x_end, x_end, x_start], 
                            [y_start, y_start, y_end, y_end], 
                            color='grey', alpha=0.7)
        
        # Plot pedestrians
        plt.scatter(self.ped_sim.pedestrians[:, 0], self.ped_sim.pedestrians[:, 1], 
                    c='red', s=50, zorder=5, label='Pedestrians')
        
        # Plot all nodes in the trace dictionary as visited nodes
        if self.trace:
            # Plot all visited nodes
            visited_nodes = list(self.trace.keys())
            if visited_nodes:
                visited_x = [node[0] for node in visited_nodes]
                visited_y = [node[1] for node in visited_nodes]
                plt.scatter(visited_x, visited_y, c='orange', s=20, alpha=0.6, 
                        zorder=3, label='Visited Nodes')
            
            # Try to reconstruct path from goal if it exists, otherwise show partial exploration
            path = []
            if hasattr(self, 'goal') and self.goal in self.trace:
                current = self.goal
                while current is not None:
                    path.append(current)
                    current = self.trace.get(current)
                path.reverse()
            
            # Normalize cost values for colormap if costs exist
            if len(self.costs) > 0:
                norm = plt.Normalize(vmin=np.min(list(self.costs.values())), 
                                vmax=np.max(list(self.costs.values())))
                plasma_cmap = plt.get_cmap('plasma')
                
                # Plot arrows for the reconstructed path if it exists
                if len(path) > 1:
                    for i in range(len(path) - 1):
                        start_point = path[i]
                        end_point = path[i + 1]
                        
                        # Get color based on cost for the current node
                        cost_value = self.costs.get(start_point, 0)
                        color = plasma_cmap(norm(cost_value))
                        
                        # Draw arrow
                        plt.annotate('', xy=end_point, xytext=start_point,
                                    arrowprops=dict(arrowstyle='->', 
                                                color=color, 
                                                lw=3,
                                                alpha=0.9))
                
                # Also plot arrows between parent-child relationships in trace
                for node, parent in self.trace.items():
                    if parent is not None:
                        cost_value = self.costs.get(parent, 0)
                        color = plasma_cmap(norm(cost_value))
                        
                        plt.annotate('', xy=node, xytext=parent,
                                    arrowprops=dict(arrowstyle='->', 
                                                color=color, 
                                                lw=1,
                                                alpha=0.4))
                
                # Add colorbar for cost visualization
                sm = plt.cm.ScalarMappable(cmap=plasma_cmap, norm=norm)
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=plt.gca(), shrink=0.8)
                cbar.set_label('Cost', rotation=270, labelpad=20)
            
            # Mark start and goal points if they exist
            if hasattr(self, 'start'):
                plt.scatter(self.start[0], self.start[1], c='green', s=100, 
                        marker='o', zorder=6, label='Start')
            
            if hasattr(self, 'goal'):
                plt.scatter(self.goal[0], self.goal[1], c='blue', s=100, 
                        marker='s', zorder=6, label='Goal')
                
            # Mark the final path if it was found
            if len(path) > 1:
                path_x = [node[0] for node in path]
                path_y = [node[1] for node in path]
                plt.plot(path_x, path_y, 'yellow', linewidth=4, alpha=0.7, 
                        zorder=4, label='Optimal Path')
        
        plt.title("Path Debug - All Exploration")
        plt.xlabel('Width')
        plt.ylabel('Height')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.xticks(np.arange(0, self.ped_sim.width + 1, self.cell_size))
        plt.yticks(np.arange(0, self.ped_sim.height + 1, self.cell_size))
        plt.tight_layout()
        plt.show()


    def animate(ped_sim, steps=100, filename='pedestrian_simulation.gif'):
        pedestrian_positions = ped_sim.simulate(steps)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(0, ped_sim.width)
        ax.set_ylim(0, ped_sim.height)
        ax.set_xlabel('Width')
        ax.set_ylabel('Height')
        ax.grid()
        
        # Create empty scatter plot
        scat = ax.scatter([], [])
        
        def animate_frame(frame):
            ax.clear()
            ax.set_xlim(0, ped_sim.width)
            ax.set_ylim(0, ped_sim.height)
            ax.set_xlabel('Width')
            ax.set_ylabel('Height')
            ax.set_title(f'Pedestrian Simulation - Step {frame + 1}')
            ax.grid()
            ax.scatter(pedestrian_positions[frame, :, 0], pedestrian_positions[frame, :, 1])
            return ax,
        
        # Create animation
        anim = animation.FuncAnimation(fig, animate_frame, frames=steps, 
                                    interval=100, blit=False, repeat=True)
        
        # Save as GIF
        anim.save(filename, writer='pillow', fps=10)
        
        # Or save as MP4 (requires ffmpeg)
        # anim.save('pedestrian_simulation.mp4', writer='ffmpeg', fps=10)
        
        plt.show()
        return anim
    
    def animate_path_debug(self, robot_speed=1.0):
        """
        Animate the path planning debug visualization
        """
        import matplotlib.animation as animation
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(0, self.ped_sim.width)
        ax.set_ylim(0, self.ped_sim.height)
        ax.set_xlabel('Width')
        ax.set_ylabel('Height')
        ax.grid(alpha=0.3)
        
        # Initialize colorbar variables
        colorbar_created = False
        cbar = None
        
        def animate_frame(frame):
            nonlocal colorbar_created, cbar
            
            ax.clear()
            ax.set_xlim(0, self.ped_sim.width)
            ax.set_ylim(0, self.ped_sim.height)
            ax.set_xlabel('Width')
            ax.set_ylabel('Height')
            ax.set_title(f'Animated Path Debug - Time Step {frame}')
            ax.grid(alpha=0.3)
            
            # Plot occupancy grid for current time step
            if self.grid is not None:
                for i in range(self.o_grid.height_cells):
                    for j in range(self.o_grid.width_cells):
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
                current_peds = self.pedestrians[frame]
                ax.scatter(current_peds[:, 0], current_peds[:, 1],
                        c='red', s=50, zorder=5, label='Pedestrians')
            
            # Plot visited nodes from A* search
            if self.trace:
                visited_nodes = list(self.trace.keys())
                if visited_nodes:
                    visited_x = [node[0] for node in visited_nodes]
                    visited_y = [node[1] for node in visited_nodes]
                    ax.scatter(visited_x, visited_y, c='orange', s=20, alpha=0.6,
                            zorder=3, label='Visited Nodes')
            
            # Plot cost visualization with arrows
            if self.costs and len(self.costs) > 0:
                norm = plt.Normalize(vmin=np.min(list(self.costs.values())),
                                vmax=np.max(list(self.costs.values())))
                plasma_cmap = plt.get_cmap('plasma')
                
                for node, parent in self.trace.items():
                    if parent is not None:
                        cost_value = self.costs.get(parent, 0)
                        color = plasma_cmap(norm(cost_value))
                        ax.annotate('', xy=node, xytext=parent,
                                arrowprops=dict(arrowstyle='->',
                                                color=color,
                                                lw=1,
                                                alpha=0.4))
                
                if not colorbar_created:
                    sm = plt.cm.ScalarMappable(cmap=plasma_cmap, norm=norm)
                    sm.set_array([])
                    cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
                    cbar.set_label('Cost', rotation=270, labelpad=20)
                    colorbar_created = True
            
            # Plot the complete planned path
            if self.path is not None and len(self.path) > 1:
                path_x = [node[0] for node in self.path]
                path_y = [node[1] for node in self.path]
                ax.plot(path_x, path_y, 'yellow', linewidth=4, alpha=0.7,
                    zorder=4, label='Planned Path')
            
            # FIXED: Robot position calculation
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
            ax.set_xticks(np.arange(0, self.ped_sim.width + 1, self.cell_size))
            ax.set_yticks(np.arange(0, self.ped_sim.height + 1, self.cell_size))
            
            return ax.collections + ax.lines
        
        # Create animation
        anim = animation.FuncAnimation(fig, animate_frame, frames=self.duration,
                                    interval=200, blit=False, repeat=True)
        
        plt.tight_layout()
        plt.show()
        
        return anim
