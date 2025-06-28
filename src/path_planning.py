import numpy as np
from queue import PriorityQueue

class PathPlanner:
    def __init__(self, cell_size=0.5):
        self.cell_size = cell_size
        self.start = None
        self.goal = None

        self.success = False

    def astar(self, map, start, goal):
        self.map = map
        self.start = tuple(np.round(np.array(start) / self.cell_size).astype(int))
        self.goal = tuple(np.round(np.array(goal) / self.cell_size).astype(int))

        trace, costs = self._astar_cell()

        path_m = self._reconstruct_path(trace) * self.cell_size
        trace_m, costs_m = self._cell2meter(trace, costs)

        return path_m, trace_m, costs_m

    def _cell2meter(self, trace, costs):
        trace_m = {}
        costs_m = {}
        
        for key, value in trace.items():
            if key is not None:
                key_m = (key[0] * self.cell_size, key[1] * self.cell_size)
            else:
                key_m = None
                
            if value is not None:
                value_m = (value[0] * self.cell_size, value[1] * self.cell_size)
            else:
                value_m = None
                
            trace_m[key_m] = value_m
        
        for key, cost in costs.items():
            key_m = (key[0] * self.cell_size, key[1] * self.cell_size)
            costs_m[key_m] = cost  # Cost values remain the same
        
        return trace_m, costs_m

    def _get_neighbors(self, position, t):
        neighbors = []
        directions = [
            (-1, 1), (0, 1), (1, 1),
            (-1, 0),          (1, 0),
            (-1, -1), (0, -1), (1, -1)
        ]

        for (dx, dy) in directions:
            new_neighbor = np.array(position) + np.array([dx, dy])

            if (0 <= new_neighbor[0] < self.map.width_cells and 0 <= new_neighbor[1] < self.map.height_cells):
                if self.map.grid[int(new_neighbor[0]), int(new_neighbor[1]), t] == 0:
                    neighbors.append(tuple(new_neighbor))

        return neighbors
    
    def _get_cost(self, a, b):
        return np.linalg.norm(np.array(a) - np.array(b))
    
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
                new_cost = costs[current] + self._get_cost(current, new_neighbor)
                new_time = next_time
                
                if new_neighbor not in costs or new_cost < costs[new_neighbor]:
                    costs[new_neighbor] = new_cost
                    times[new_neighbor] = new_time
                    priority = new_cost + self._get_cost(new_neighbor, self.goal)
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
    
