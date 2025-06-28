import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from src.map_simulator import MapSim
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

        self.map = MapSim(num_pedestrians=pedestrians, width=self.width, height=self.height, cell_size=self.cell_size, seed=seed, steps=self.duration)
        self.planner = PathPlanner(cell_size=self.cell_size)

        self.trace = None
        self.costs = None
        self.grid = None
        self.pedestrians = None
        self.path = None

    def simulate(self, start, goal):
        ped_trajectory = self.map.simulate(steps=self.duration)
        grid = self.map.update_grid(ped_radius=0.4)

        path, trace, costs = self.planner.astar(self.map, start, goal)

        self.trace = trace
        self.costs = costs
        self.path = path
        self.grid = grid
        self.pedestrians = ped_trajectory

        # import pdb
        # pdb.set_trace()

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
            
            for ped_idx in range(self.map.num_pedestrians):
                # Get full trajectory for this pedestrian
                ped_trajectory = self.pedestrians[:, ped_idx] * self.cell_size
                ax.plot(ped_trajectory[:, 0], ped_trajectory[:, 1], 
                        color=colors[ped_idx], alpha=0.6, linewidth=1.5, 
                        label='Pedestrian Paths' if ped_idx == 0 else "")
            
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
                                color=color, alpha=0.9, linewidth=1, zorder=2)
                
                # Plot visited nodes - coordinates already in meters
                visited_nodes = list(self.trace.keys())
                if visited_nodes:
                    visited_x, visited_y = zip(*visited_nodes)
                    ax.scatter(visited_x, visited_y, c='orange', s=5, alpha=0.9,
                            zorder=3, label='Visited Nodes')
                
                # Add colorbar for cost visualization
                sm = plt.cm.ScalarMappable(cmap=plasma_cmap, norm=norm)
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
                cbar.set_label('A* Cost', rotation=270, labelpad=20)
        
        # Plot optimal path in blue - path is already in meters
        if self.path is not None and len(self.path) > 1:
            path_x = [node[0] for node in self.path]
            path_y = [node[1] for node in self.path]
            ax.plot(path_x, path_y, 'blue', linewidth=5, alpha=0.9,
                    zorder=6, label='Optimal Path')
            
            # Add arrows to show direction
            for i in range(0, len(self.path)-1, max(1, len(self.path)//10)):
                dx = self.path[i+1][0] - self.path[i][0]
                dy = self.path[i+1][1] - self.path[i][1]
                ax.arrow(self.path[i][0], self.path[i][1], dx*0.3, dy*0.3,
                        head_width=0.1, head_length=0.1, fc='blue', ec='blue', alpha=0.8)
        
        # Mark start and goal points
        if hasattr(self, 'start') and self.start:
            ax.scatter(self.start[0], self.start[1], c='green', s=200,
                    marker='o', zorder=8, label='Start', edgecolors='darkgreen', linewidth=2)
        
        if hasattr(self, 'goal') and self.goal:
            ax.scatter(self.goal[0], self.goal[1], c='darkblue', s=200,
                    marker='s', zorder=8, label='Goal', edgecolors='black', linewidth=2)
        
        # Formatting
        ax.set_title(f'Path Planning Analysis (Time Step: {time_step})', fontsize=16, fontweight='bold')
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


    def plot_path_comparison(self, time_steps=[0, 25, 50, 75]):
        """
        Create a 2x2 subplot showing the path analysis at different time steps
        
        Args:
            time_steps: List of 4 time steps to display
        """
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        axes = axes.flatten()
        
        for idx, time_step in enumerate(time_steps):
            ax = axes[idx]
            ax.set_xlim(0, self.width)
            ax.set_ylim(0, self.height)
            
            # Plot occupancy grid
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
                                color='lightgray', alpha=0.5)
            
            # Plot pedestrian positions at this time step
            if self.pedestrians is not None and time_step < len(self.pedestrians):
                current_peds = self.pedestrians[time_step] * self.cell_size
                ax.scatter(current_peds[:, 0], current_peds[:, 1],
                        c='red', s=30, alpha=0.8, label='Pedestrians')
            
            # Plot optimal path
            if self.path is not None and len(self.path) > 1:
                path_x = [node[0] for node in self.path]
                path_y = [node[1] for node in self.path]
                ax.plot(path_x, path_y, 'blue', linewidth=3, alpha=0.9, label='Optimal Path')
            
            # Mark start and goal
            if hasattr(self, 'start') and self.start:
                ax.scatter(self.start[0], self.start[1], c='green', s=100, marker='o', label='Start')
            if hasattr(self, 'goal') and self.goal:
                ax.scatter(self.goal[0], self.goal[1], c='darkblue', s=100, marker='s', label='Goal')
            
            ax.set_title(f'Time Step: {time_step}', fontweight='bold')
            ax.grid(alpha=0.3)
            ax.legend()
        
        plt.tight_layout()
        plt.show()

    def plot_path_debug(self):
        plt.figure(figsize=(10, 8))
        plt.xlim(0, self.map.width)
        plt.ylim(0, self.map.height)
        
        # Plot the occupancy grid with grey cells for occupied areas
        height, width, _ = self.grid.shape
        cell_size = self.map.width / width  # Assuming square cells
        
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
        plt.scatter(self.map.pedestrians[:, 0], self.map.pedestrians[:, 1], 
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
        plt.xticks(np.arange(0, self.map.width + 1, self.cell_size))
        plt.yticks(np.arange(0, self.map.height + 1, self.cell_size))
        plt.tight_layout()
        plt.show()

    def animate_pedestrians(self, filename='pedestrian_animation.gif', fps=10, interval=100):
        """
        Animate the positions of pedestrians over time
        
        Args:
            filename: Output filename for the animation
            fps: Frames per second for the saved animation
            interval: Time between frames in milliseconds
        """
        import matplotlib.animation as animation
        
        if self.pedestrians is None:
            print("Error: No pedestrian data available. Run simulate() first.")
            return None
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_xlabel('Width (meters)')
        ax.set_ylabel('Height (meters)')
        ax.grid(alpha=0.3)
        
        # Set up the plot elements
        scat = ax.scatter([], [], c='red', s=50, alpha=0.7, label='Pedestrians')
        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=12,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        def animate_frame(frame):
            ax.clear()
            ax.set_xlim(0, self.width)
            ax.set_ylim(0, self.height)
            ax.set_xlabel('Width (meters)')
            ax.set_ylabel('Height (meters)')
            ax.set_title('Pedestrian Movement Animation')
            ax.grid(alpha=0.3)
            
            # Convert cell positions back to meters for display
            current_positions = self.pedestrians[frame] * self.cell_size
            
            # Plot current pedestrian positions
            ax.scatter(current_positions[:, 0], current_positions[:, 1], 
                    c='red', s=50, alpha=0.7, label='Pedestrians')
            
            # Add time step information
            ax.text(0.02, 0.95, f'Time Step: {frame + 1}/{len(self.pedestrians)}', 
                transform=ax.transAxes, fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            
            # Add grid lines for cells
            for i in range(0, int(self.width/self.cell_size) + 1):
                ax.axvline(x=i * self.cell_size, color='lightgray', alpha=0.5, linewidth=0.5)
            for i in range(0, int(self.height/self.cell_size) + 1):
                ax.axhline(y=i * self.cell_size, color='lightgray', alpha=0.5, linewidth=0.5)
            
            ax.legend()
            
            return ax.collections + ax.texts
        
        # Create animation
        anim = animation.FuncAnimation(fig, animate_frame, frames=len(self.pedestrians),
                                    interval=interval, blit=False, repeat=True)
        
        # Save animation
        try:
            anim.save(filename, writer='pillow', fps=fps)
            print(f"Animation saved as {filename}")
        except Exception as e:
            print(f"Error saving animation: {e}")
        
        plt.tight_layout()
        plt.show()
        
        return anim

    def animate_pedestrians_with_trails(self, trail_length=10, filename='pedestrian_trails.gif', fps=10):
        """
        Animate pedestrians with trailing paths showing their recent movement
        
        Args:
            trail_length: Number of previous positions to show as trails
            filename: Output filename for the animation
            fps: Frames per second for the saved animation
        """
        import matplotlib.animation as animation
        
        if self.pedestrians is None:
            print("Error: No pedestrian data available. Run simulate() first.")
            return None
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_xlabel('Width (meters)')
        ax.set_ylabel('Height (meters)')
        ax.grid(alpha=0.3)
        
        # Generate colors for each pedestrian
        colors = plt.cm.tab20(np.linspace(0, 1, self.map.num_pedestrians))
        
        def animate_frame(frame):
            ax.clear()
            ax.set_xlim(0, self.width)
            ax.set_ylim(0, self.height)
            ax.set_xlabel('Width (meters)')
            ax.set_ylabel('Height (meters)')
            ax.set_title('Pedestrian Movement with Trails')
            ax.grid(alpha=0.3)
            
            # Calculate trail start frame
            trail_start = max(0, frame - trail_length)
            
            # Plot trails for each pedestrian
            for ped_idx in range(self.map.num_pedestrians):
                trail_positions = self.pedestrians[trail_start:frame+1, ped_idx] * self.cell_size
                
                if len(trail_positions) > 1:
                    # Create alpha gradient for trail
                    alphas = np.linspace(0.1, 0.8, len(trail_positions))
                    
                    for i in range(len(trail_positions) - 1):
                        ax.plot([trail_positions[i, 0], trail_positions[i+1, 0]],
                            [trail_positions[i, 1], trail_positions[i+1, 1]],
                            color=colors[ped_idx], alpha=alphas[i], linewidth=2)
            
            # Plot current positions
            current_positions = self.pedestrians[frame] * self.cell_size
            ax.scatter(current_positions[:, 0], current_positions[:, 1], 
                    c=colors[:self.map.num_pedestrians], s=60, 
                    edgecolors='black', linewidth=1, alpha=0.9, 
                    label='Pedestrians', zorder=5)
            
            # Add time step information
            ax.text(0.02, 0.95, f'Time Step: {frame + 1}/{len(self.pedestrians)}', 
                transform=ax.transAxes, fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            
            # Add grid lines for cells
            for i in range(0, int(self.width/self.cell_size) + 1):
                ax.axvline(x=i * self.cell_size, color='lightgray', alpha=0.5, linewidth=0.5)
            for i in range(0, int(self.height/self.cell_size) + 1):
                ax.axhline(y=i * self.cell_size, color='lightgray', alpha=0.5, linewidth=0.5)
            
            ax.legend()
            
            return ax.collections + ax.lines + ax.texts
        
        # Create animation
        anim = animation.FuncAnimation(fig, animate_frame, frames=len(self.pedestrians),
                                    interval=100, blit=False, repeat=True)
        
        # Save animation
        try:
            anim.save(filename, writer='pillow', fps=fps)
            print(f"Animation with trails saved as {filename}")
        except Exception as e:
            print(f"Error saving animation: {e}")
        
        plt.tight_layout()
        plt.show()
        
        return anim
    
    def animate_path_debug(self, robot_speed=1.0):
        """
        Animate the path planning debug visualization
        """
        import matplotlib.animation as animation
        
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
            ax.set_xticks(np.arange(0, self.map.width + 1, self.cell_size))
            ax.set_yticks(np.arange(0, self.map.height + 1, self.cell_size))
            
            return ax.collections + ax.lines
        
        # Create animation
        anim = animation.FuncAnimation(fig, animate_frame, frames=self.duration,
                                    interval=200, blit=False, repeat=True)
        
        plt.tight_layout()
        plt.show()
        
        return anim
