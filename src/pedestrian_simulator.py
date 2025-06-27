import numpy as np
from dataclasses import dataclass

# Dataclass to store pedestrian position and velocioty at a given time
@ dataclass
class PedestrianSnapshot:
    pedestrians: np.ndarray
    velocities: np.ndarray

class PedestrianSim:
    def __init__(self, num_pedestrians=20, width=10, height=10, seed=None):
        np.random.seed(seed)
        self.num_pedestrians = num_pedestrians
        self.width = width # meters
        self.height = height # meters
        self.speed = 0.5
        self.pedestrians = np.random.rand(num_pedestrians, 2) * np.array([width, height])
        self.velocities = np.random.rand(num_pedestrians, 2) * self.speed - self.speed / 2  # Random initial velocities

    def update(self):
        self.pedestrians += self.velocities
        # Reflect off walls
        for i in range(self.num_pedestrians):
            if self.pedestrians[i, 0] < 0 or self.pedestrians[i, 0] > self.width:
                self.velocities[i, 0] *= -1
            if self.pedestrians[i, 1] < 0 or self.pedestrians[i, 1] > self.height:
                self.velocities[i, 1] *= -1

    def simulate(self, steps=100):
        pedestrian_positions = np.zeros((steps, self.num_pedestrians, 2))
        for i in range(steps):
            self.update()
            pedestrian_positions[i] = self.pedestrians.copy()

        return pedestrian_positions
    
if __name__ == "__main__":
    sim = PedestrianSim(num_pedestrians=20, width=10, height=10)
    sim.plot()  # Plot initial state
    sim.animate(steps=100, filename='pedestrian_simulation.gif')  # Animate the simulation