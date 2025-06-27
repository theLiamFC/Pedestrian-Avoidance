import numpy as np
from src.occupancy_grid import GridTrajectory
from queue import PriorityQueue

class PathPlanner:
    def __init__(self, cell_size=0.5):
        self.cell_size = cell_size
        self.start = None
        self.goal = None
        self.success = False
    
    def _is_at_goal(self, position, tolerance=None):
        """Check if position is at goal within tolerance"""
        if tolerance is None:
            tolerance = self.cell_size * 0.1  # 10% of cell size
        
        distance = np.linalg.norm(np.array(position) - np.array(self.goal))

        return distance <= tolerance

    def _get_neighbors(self, position, o_grid, t):
        neighbors = []
        directions = [
            (-1, 1), (0, 1), (1, 1),
            (-1, 0),          (1, 0),
            (-1, -1), (0, -1), (1, -1)
        ]

        for (dx, dy) in directions:
            new_neighbor = np.array(position) + np.array([dx, dy]) * self.cell_size

            if (0 <= new_neighbor[0] <= o_grid.width and 0 <= new_neighbor[1] <= o_grid.height):
                if o_grid.get_cell(new_neighbor[0], new_neighbor[1], t) == 0:
                    neighbors.append(tuple(new_neighbor))

        return neighbors
    
    def _get_cost(self, a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    def astar(self, o_grid, start, goal):
        self.success = False
        self.start = start
        self.goal = goal
        
        frontier = PriorityQueue()
        frontier.put((0, start, 0))  # (priority, position, time)
        
        trace = {}
        costs = {}
        times = {}
        
        trace[self.start] = None
        costs[self.start] = 0
        times[self.start] = 0
        
        while not frontier.empty():
            _, current, current_time = frontier.get()
            
            if self._is_at_goal(current):
                self.success = True
                break
            
            # Use actual time step instead of cost-based calculation
            next_time = min(current_time + 1, o_grid.steps - 1)
            
            for new_neighbor in self._get_neighbors(current, o_grid, next_time):
                new_cost = costs[current] + self._get_cost(current, new_neighbor)
                new_time = next_time
                
                if new_neighbor not in costs or new_cost < costs[new_neighbor]:
                    costs[new_neighbor] = new_cost
                    times[new_neighbor] = new_time
                    priority = new_cost + self._get_cost(new_neighbor, self.goal)
                    frontier.put((priority, new_neighbor, new_time))
                    trace[new_neighbor] = current
        
        return trace, costs

    def reconstruct_path(self, trace):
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
