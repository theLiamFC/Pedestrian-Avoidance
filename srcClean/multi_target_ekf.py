import numpy as np
from scipy.spatial.distance import cdist

from src.ekf import Filter

class MultiTargetEKF():
    def __init__(
            self,
            init_cov,
            proc_noise_cov, meas_noise_cov,
            dynamics, A_matrix, measurement, C_matrix,
            deltaT = 0.1,
            association_thresh=2.0,
            miss_thresh=5
        ):
        self.target_ekfs = {} # dictionary matching target ID to ekf object
        self.next_target_id = 0
        self.missed_counts = {}
        
        self.association_thresh = association_thresh
        self.miss_thresh = miss_thresh
        self.init_cov = init_cov
        self.proc_noise_cov = proc_noise_cov
        self.meas_noise_cov = meas_noise_cov

        self.dynamics = dynamics
        self.A_matrix = A_matrix
        self.measurement = measurement
        self.C_matrix = C_matrix

        self.deltaT = deltaT

    def _init_ekf(self, init_state):
        new_ekf = Filter(
            state_dim=4, meas_dim=2, control_dim=0,
            init_state=init_state, init_cov=self.init_cov,
            proc_noise_cov=self.proc_noise_cov, meas_noise_cov=self.meas_noise_cov,
            dynamics=self.dynamics, A_matrix=self.A_matrix, measurement=self.measurement, C_matrix=self.C_matrix,
            deltaT=self.deltaT
        )

        return new_ekf
    
    def _match_targets(self, meas_positions, pred_positions):
        """
        Performs a simple greedy nearest-neighbor matching.
        """
        if not pred_positions or not meas_positions:
            return [], list(range(len(meas_positions))), list(range(len(pred_positions)))

        # Calculate the cost matrix (Euclidean distance)
        cost_matrix = cdist(np.array(pred_positions), np.array(meas_positions))

        matched_pairs = []
        used_meas_indices = set()
        used_pred_indices = set()

        # Greedily find the best matches
        while np.min(cost_matrix) < self.association_thresh:
            # Find the smallest distance in the matrix
            pred_idx, meas_idx = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)
            
            # Record the match
            matched_pairs.append((pred_idx, meas_idx))
            used_pred_indices.add(pred_idx)
            used_meas_indices.add(meas_idx)
            
            # Mark this row and column as used so they aren't matched again
            cost_matrix[pred_idx, :] = np.inf
            cost_matrix[:, meas_idx] = np.inf

        unmatched_meas = [i for i, _ in enumerate(meas_positions) if i not in used_meas_indices]
        unmatched_preds = [i for i, _ in enumerate(pred_positions) if i not in used_pred_indices]

        return matched_pairs, unmatched_meas, unmatched_preds

    def update(self, meas_targets):
        # 1. Predict step for all existing targets
        predictions = {}
        pred_positions = []
        pred_ids = []
        for target_id, ekf in self.target_ekfs.items():
            state_prior, C, cov_prior = ekf.predict(control=None)
            predictions[target_id] = (state_prior, C, cov_prior)
            pred_positions.append(state_prior[:2].flatten())
            pred_ids.append(target_id)

        # 2. Match measurements to predictions
        matched_pairs, unmatched_meas_indices, unmatched_pred_indices = self._match_targets(
            meas_targets, pred_positions
        )

        # 3. Update matched targets
        for pred_idx, meas_idx in matched_pairs:
            target_id = pred_ids[pred_idx]
            state_prior, C, cov_prior = predictions[target_id]
            measurement = meas_targets[meas_idx]
            
            self.target_ekfs[target_id].update(state_prior, C, cov_prior, measurement)
            self.missed_counts[target_id] = 0 # Reset miss counter

        # 4. Handle unmatched predictions (potential target loss)
        ids_to_remove = []
        for pred_idx in unmatched_pred_indices:
            target_id = pred_ids[pred_idx]
            self.missed_counts[target_id] += 1
            if self.missed_counts[target_id] > self.miss_thresh:
                ids_to_remove.append(target_id)
            else:
                state_prior, _, cov_prior = predictions[target_id]
                self.target_ekfs[target_id].state = state_prior
                self.target_ekfs[target_id].cov = cov_prior

        for target_id in ids_to_remove:
            del self.target_ekfs[target_id]
            del self.missed_counts[target_id]

        # 5. Handle unmatched measurements (new targets)
        for meas_idx in unmatched_meas_indices:
            new_meas = meas_targets[meas_idx]
            init_state = np.hstack([new_meas, np.zeros(2)])
            self.target_ekfs[self.next_target_id] = self._init_ekf(init_state)
            self.missed_counts[self.next_target_id] = 0
            self.next_target_id += 1

    def get_states(self):
        """Returns a dictionary of {target_id: state} for all active targets."""
        return {tid: ekf.state.flatten() for tid, ekf in self.target_ekfs.items()}
    
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Simulation parameters
    SIM_TIME = 30  # seconds
    DELTA_T = 0.2  # seconds
    STEPS = int(SIM_TIME / DELTA_T)
    SENSOR_RANGE = 20.0  # meters
    NUM_TARGETS = 5

    # EKF parameters
    INIT_COV = np.diag([0.5, 0.5, 0.1, 0.1])**2
    PROC_NOISE_STD = [0.1, 0.1, 0.05, 0.01]  # x, y, theta, v
    PROC_NOISE_COV = np.diag([s**2 for s in PROC_NOISE_STD])
    MEAS_NOISE_STD = [0.5, 0.5]  # x, y
    MEAS_NOISE_COV = np.diag([s**2 for s in MEAS_NOISE_STD])
    ASSOCIATION_THRESH = 3.0
    MISS_THRESH = 5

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
    mtekf = MultiTargetEKF(
        INIT_COV, PROC_NOISE_COV, MEAS_NOISE_COV,
        dynamics_fn, A_matrix_fn, measurement_fn, C_matrix_fn,
        deltaT=DELTA_T, association_thresh=ASSOCIATION_THRESH, miss_thresh=MISS_THRESH
    )

    # Simulate targets and measurements
    true_states = {}  # target_id: [x, y, theta, v]
    true_history = {}  # target_id: list of states
    measurements = []

    # Initialize targets with random positions and velocities
    for i in range(NUM_TARGETS):
        init_x = np.random.uniform(-20, 20)
        init_y = np.random.uniform(-20, 20)
        init_theta = np.random.uniform(-np.pi, np.pi)
        init_v = np.random.uniform(0.5, 2)
        true_states[i] = np.array([init_x, init_y, init_theta, init_v])
        true_history[i] = [true_states[i].copy()]

    # Store results for plotting
    estimated_history = {tid: [] for tid in true_states.keys()}
    
    for step in range(STEPS):
        # 1. Simulate target motion with process noise
        for target_id, state in true_states.items():
            proc_noise = np.random.multivariate_normal(np.zeros(4), PROC_NOISE_COV)
            true_states[target_id] = dynamics_fn(state, None, DELTA_T).flatten() + proc_noise
            true_history[target_id].append(true_states[target_id].copy())

        # 2. Simulate measurements with noise and limited sensor range
        current_measurements = []
        for target_id, state in true_states.items():
            # distance to origin
            distance = np.sqrt(state[0]**2 + state[1]**2)
            if distance <= SENSOR_RANGE:
                meas_noise = np.random.multivariate_normal(np.zeros(2), MEAS_NOISE_COV)
                measurement = measurement_fn(state).flatten() + meas_noise
                current_measurements.append(measurement)
        measurements.append(current_measurements)

        # 3. Update the MultiTargetEKF
        mtekf.update(current_measurements)
        
        # 4. Store current estimates for plotting
        current_estimates = mtekf.get_states()
        for target_id in true_states.keys():
            if target_id in current_estimates:
                estimated_history[target_id].append(current_estimates[target_id])
            else:
                estimated_history[target_id].append(None)  # Mark missing estimates

    # 5. Plotting
    fig, ax = plt.subplots(figsize=(12, 12))

    # Plot sensor range as a dashed circle
    sensor_circle = plt.Circle((0, 0), SENSOR_RANGE, color='gray', linestyle='--', fill=False, label='Sensor Range')
    ax.add_patch(sensor_circle)

    for target_id in true_states.keys():
        # Plot true path
        true_x = [s[0] for s in true_history[target_id]]
        true_y = [s[1] for s in true_history[target_id]]
        ax.plot(true_x, true_y, label=f'Target {target_id} True')

        # Plot estimated path, checking if there are any estimates to plot
        valid_estimates = [s for s in estimated_history[target_id] if s is not None]
        if valid_estimates:
            estimated_x, estimated_y, _, _ = zip(*valid_estimates)
            ax.plot(estimated_x, estimated_y, linestyle='--', marker='.', markersize=4, label=f'Target {target_id} Estimated')

    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('Multi-Target Tracking Simulation')
    ax.legend()
    ax.grid(True)
    ax.set_aspect('equal', adjustable='box')
    plt.show()
    