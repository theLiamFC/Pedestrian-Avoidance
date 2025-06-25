import numpy as np
from src.occupancy_grid import GridTrajectory
from queue import PriorityQueue

class PathPlanner:
    def __init__(self, start=(1,1), goal=(9,9)):
        self.start = start
        self.goal = goal
        self.position = self.start

    def _get_neighbors(self, position, graph):
        neighbors = []
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),          (0, 1),
            (1, -1), (1, 0), (1, 1)
        ]

        for (dx, dy) in directions:
            new_neighbor = np.array(position) + np.array([dx, dy])
            if graph[new_neighbor[0]-1, new_neighbor[1]-1] == 0:
                neighbors.append(tuple(new_neighbor))

        return neighbors
    
    def _get_cost(self, a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    def astar(self, grid):
        frontier = PriorityQueue()
        frontier.put((1, self.position))

        trace = {}
        costs = {}

        trace[self.position] = None
        costs[self.position] = 0

        while not frontier.empty():
            current = frontier.get()[1]

            if current == self.goal:
                break

            for new_neighbor in self._get_neighbors(current, grid): # TODO calculate time step based on distance traveled
                new_cost = costs[current] + self._get_cost(current, new_neighbor)

                if new_neighbor not in costs or new_cost < costs[new_neighbor]:
                    costs[new_neighbor] = new_cost
                    priority = new_cost + self._get_cost(new_neighbor, self.goal)
                    frontier.put((priority, new_neighbor))
                    trace[new_neighbor] = current

        return trace, costs
    
    def reconstruct_path(self, trace):
        current = self.goal

        if self.goal not in trace:
            raise Exception("Goal not found by A Star")
        
        path = np.array(current)
        
        while current != self.start:
            path = np.vstack([path, current])
            current = trace[current]
        path = np.vstack([path, self.start])
        path = np.flip(path,axis=0)

        return path
