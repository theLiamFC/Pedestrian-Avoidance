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

    def astar(self, apf_grid, start, goal):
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
                        neighbors.append((int(new_neighbor[0]), int(new_neighbor[1])))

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
            path = np.hstack([path, np.zeros((path.shape[0],2))])

            return path
        
        return _reconstruct_path(trace)