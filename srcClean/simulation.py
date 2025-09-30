import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time

from srcClean.map_simulator import MapSim
from srcClean.path_planning import PathPlanner
from srcClean.multi_target_ekf import MultiTargetEKF as MTEKF
from srcClean.apf import gen_apf

class Simulation:
    def __init__(
            self, 
            width, 
            height, 
            cell_size, 
            ped_radius,
            obstacle_radius,
            seed=26,
            pedestrians=20,
            duration=10,
            deltaT=0.1,
        ):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.ped_radius = ped_radius
        self.obstacle_radius = obstacle_radius
        self.duration = duration
        self.deltaT = deltaT
        self.steps = int(duration // deltaT)
        self.sensor_radius_m = 8.0 # Sensor range in meters

        self.map = MapSim(
            width=self.width, 
            height=self.height, 
            cell_size=self.cell_size, 
            num_pedestrians=pedestrians,
            seed=seed,
            steps=self.steps,
            deltaT=self.deltaT,
            obstacle_radius=self.obstacle_radius
        )
        self.mFilter = self._init_filter()
        self.planner = PathPlanner(
            cell_size=self.cell_size
        )
        self.num_pedestrians = pedestrians
        np.random.seed(seed)
        self.apf_history = {}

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
        start = np.array(start) / self.cell_size
        goal = np.array(goal) / self.cell_size

        start[:2] = np.round(start[:2]).astype(int)
        goal[:2] = np.round(goal[:2]).astype(int)

        # Compute map for all time, assume static map is known
        static_grid = self.map.build(steps=self.steps, ped_radius=self.ped_radius, dynamic=dynamic)

        global_path = np.zeros((self.steps, 4)) # [[x, y, vx, vy]]
        for i in range(self.steps):
            if global_path[i,0] == goal[0] and global_path[i,1] == goal[1]:
                self.path = global_path
                break

            # Perception
            if i % 5 == 0:
                sensor_radius_cells = self.sensor_radius_m / self.cell_size
                meas_pedestrians = self.map.measure(step=i, loc=global_path[i], radius=sensor_radius_cells)
                # est_pedestrians = self.mFilter.update(meas_pedestrians)

                # Planning
                ped_radius_cells = self.ped_radius / self.cell_size
                apf = gen_apf(global_path[i], static_grid, meas_pedestrians, target_buffer=self.ped_radius, cell_size=self.cell_size)

                self.apf_history[i] = apf
                path = self.planner.astar(apf, global_path[i], goal) # global_path[i] is current robot state
                global_path[i:i+path.shape[0],:] = path[:self.steps-i,:]

        self.path = global_path

    def animate(self):
        static_grid = self.map.static_grid
        path = self.path
        ped_traj = self.map.ped_pos_traj

        fig, ax = plt.subplots()

        # Initial environment plot as a grid with grey for filled (1) and white for empty (0)
        env_plot = ax.imshow(static_grid, cmap='Greys', vmin=0, vmax=1)

        # Initial robot position as a red dot
        path_point, = ax.plot([path[0, 0]], [path[0, 1]], 'ro')

        # Initial pedestrian positions as blue dots
        ped_points, = ax.plot(ped_traj[0, :, 0], ped_traj[0, :, 1], 'bo', markersize=4)

        def update(frame):
            # Update robot position
            path_point.set_data([path[frame, 0]], [path[frame, 1]])
            
            # Update pedestrian positions
            ped_points.set_data(ped_traj[frame, :, 0], ped_traj[frame, :, 1])
            
            # The static grid doesn't change, so we don't need to update env_plot
            # We return all artists that have been changed
            return path_point, ped_points

        # Use self.steps for the number of frames
        ani = animation.FuncAnimation(fig, update, frames=self.steps, interval=100, blit=True)

        plt.show()

    def animate_apf(self, start, goal):
        fig, ax = plt.subplots()

        # Initialize APF array for first frame
        # Use the first available APF or a zero grid if none were generated
        initial_apf_grid = self.apf_history.get(0, np.zeros((self.map.height_cells, self.map.width_cells)))

        # Show initial potential field
        apf_plot = ax.imshow(initial_apf_grid, cmap='viridis', interpolation='nearest')
        fig.colorbar(apf_plot, ax=ax, label='Potential Field Value')

        ax.set_title("Artificial Potential Field Over Time")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

        current_apf = initial_apf_grid
        def update(frame):
            nonlocal current_apf
            # Check if a new APF was generated at this frame and update
            if frame in self.apf_history:
                current_apf = self.apf_history[frame]
            apf_plot.set_data(current_apf)
            return [apf_plot]

        ani = animation.FuncAnimation(fig, update, frames=self.steps, interval=100, blit=True)

        plt.show()
