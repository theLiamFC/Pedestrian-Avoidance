import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

class PedestrianSim:
    def __init__(self, num_pedestrians=100, width=10, height=10, seed=26):
        np.random.seed(seed)
        self.num_pedestrians = num_pedestrians
        self.width = width # meters
        self.height = height # meters
        self.pedestrians = np.random.rand(num_pedestrians, 2) * np.array([width, height])
        self.velocities = np.random.rand(num_pedestrians, 2) * 0.2 - 0.1  # Random initial velocities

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
        for _ in range(steps):
            self.update()
            pedestrian_positions[_] = self.pedestrians.copy()

        return pedestrian_positions

    def plot(self):
        plt.figure(figsize=(8, 8))
        plt.xlim(0, self.width)
        plt.ylim(0, self.height)
        plt.scatter(self.pedestrians[:, 0], self.pedestrians[:, 1])
        plt.title('Pedestrian Simulation')
        plt.xlabel('Width')
        plt.ylabel('Height')
        plt.grid()
        plt.show()

    def animate(self, steps=100, filename='pedestrian_simulation.gif'):
        pedestrian_positions = self.simulate(steps)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_xlabel('Width')
        ax.set_ylabel('Height')
        ax.grid()
        
        # Create empty scatter plot
        scat = ax.scatter([], [])
        
        def animate_frame(frame):
            ax.clear()
            ax.set_xlim(0, self.width)
            ax.set_ylim(0, self.height)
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
    
if __name__ == "__main__":
    sim = PedestrianSim(num_pedestrians=20, width=10, height=10)
    sim.plot()  # Plot initial state
    sim.animate(steps=100, filename='pedestrian_simulation.gif')  # Animate the simulation