import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

def plot_pedestrians(ped_sim):
    plt.figure(figsize=(8, 8))
    plt.xlim(0, ped_sim.width)
    plt.ylim(0, ped_sim.height)
    plt.scatter(ped_sim.pedestrians[:, 0], ped_sim.pedestrians[:, 1])
    plt.title('Pedestrian Simulation')
    plt.xlabel('Width')
    plt.ylabel('Height')
    plt.grid()
    plt.show()

def plot_path(ped_sim, path):
    plt.figure(figsize=(8, 8))
    plt.xlim(0, ped_sim.width)
    plt.ylim(0, ped_sim.height)
    plt.scatter(ped_sim.pedestrians[:, 0], ped_sim.pedestrians[:, 1])
    plt.plot(path[:,0],path[:,1])
    plt.title('Pedestrian Simulation')
    plt.xlabel('Width')
    plt.ylabel('Height')
    plt.grid()
    plt.xticks(np.arange(0, 11, 0.5))
    plt.yticks(np.arange(0, 11, 0.5))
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