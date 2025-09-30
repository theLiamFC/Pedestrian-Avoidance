import numpy as np

class Filter():
    def __init__(
            self, 
            state_dim, meas_dim, control_dim, 
            init_state, init_cov, 
            proc_noise_cov, meas_noise_cov,
            dynamics, A_matrix, measurement, C_matrix,
            deltaT = 0.1
        ):
        self.state_dim = state_dim
        self.meas_dim = meas_dim
        self.control_dim = control_dim

        self.state = init_state.reshape(state_dim, 1)
        self.cov = init_cov
        self.state_his = np.array([self.state])
        self.cov_his = np.array([self.cov])

        self.proc_noise_cov = proc_noise_cov
        self.meas_noise_cov = meas_noise_cov

        self.dynamics = dynamics
        self.A_matrix = A_matrix
        self.measurement = measurement
        self.C_matrix = C_matrix

        self.deltaT = deltaT

        self.verify_init()

    def verify_init(self):
        test_state = np.random.uniform(size=(self.state_dim,1))
        test_control = np.random.uniform(size=(self.control_dim,1))

        assert self.dynamics(test_state, test_control, self.deltaT).shape == (self.state_dim,1), "Dynamics has incorrect shape output"
        assert self.measurement(test_state).shape == (self.meas_dim,1), "Measurement has incorrect shape output"
        assert self.A_matrix(test_state, test_control, self.deltaT).shape == (self.state_dim, self.state_dim), "A_matrix has incorrect shape output"
        assert self.C_matrix(test_state).shape == (self.meas_dim, self.state_dim), "C_matrix has incorrect shape output"

    def predict(self, control=None):
        # Predict
        A = self.A_matrix(self.state, control, self.deltaT)
        state_prior = self.dynamics(self.state, control, self.deltaT)
        C = self.C_matrix(state_prior)
        cov_prior = A @ self.cov @ A.T + self.proc_noise_cov

        return state_prior, C, cov_prior

    def update(self, state_prior, C, cov_prior, meas):
        # Update
        Kt = cov_prior @ C.T @ np.linalg.inv(C @ cov_prior @ C.T + self.meas_noise_cov)
        self.state = state_prior + Kt @ (meas.reshape(self.meas_dim, 1) - self.measurement(state_prior))
        self.cov = cov_prior - Kt @ C @ cov_prior

        self.state_his = np.append(self.state_his, [self.state], axis=0)
        self.cov_his = np.append(self.cov_his, [self.cov], axis=0)

        return self.state_his[-1], self.cov_his[-1]

    def step(self, control, meas):
        state_prior, C, cov_prior = self.predict(control)
        return self.update(state_prior, C, cov_prior, meas)

    def update_proc_noise_cov(self, proc_noise_cov):
        self.proc_noise_cov = proc_noise_cov

    def update_meas_noise_cov(self, meas_noise_cov):
        self.meas_noise_cov = meas_noise_cov

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # 1. Define Dynamics, Measurement, and Jacobians for a mobile robot
    # State: [x, y, theta, velocity]'
    # Measurement: [x, y]'
    # control: None (constant velocity model)

    def dynamics_fn(state, u, dt):
        """
        State transition function for a constant velocity model.
        """
        x, y, theta, v = state.flatten()
        x_next = x + v * np.cos(theta) * dt
        y_next = y + v * np.sin(theta) * dt
        theta_next = theta  # Assuming constant heading over dt
        v_next = v          # Assuming constant velocity over dt
        return np.array([x_next, y_next, theta_next, v_next]).reshape(4,1)

    def measurement_fn(state):
        """
        Measurement function: measures x and y position.
        """
        return np.array([state[0], state[1]]).reshape(2,1)

    def A_matrix_fn(state, u, dt):
        """
        Jacobian of the dynamics function w.r.t. the state.
        """
        _, _, theta, v = state.flatten()
        return np.array([
            [1, 0, -v * np.sin(theta) * dt, np.cos(theta) * dt],
            [0, 1,  v * np.cos(theta) * dt, np.sin(theta) * dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

    def C_matrix_fn(state):
        """
        Jacobian of the measurement function w.r.t. the state.
        """
        return np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

    # 2. Simulation Setup
    deltaT = 0.1
    sim_time = 20
    steps = int(sim_time / deltaT)

    # Ground truth initial state
    true_state = np.array([0.0, 0.0, np.pi / 4, 1.0]) # x, y, theta, v

    # EKF initial state (with some error)
    init_state_ekf = np.array([0.1, -0.1, np.pi / 4 + 0.05, 1.1])
    init_cov_ekf = np.diag([0.5, 0.5, 0.1, 0.2])**2

    # Noise characteristics
    proc_noise_std = [0.1, 0.1, np.deg2rad(1.0), 0.05] # std for x, y, theta, v
    proc_noise_cov = np.diag([s**2 for s in proc_noise_std])
    meas_noise_std = [0.3, 0.3] # std for x, y
    meas_noise_cov = np.diag([s**2 for s in meas_noise_std])

    # 3. Instantiate EKF
    ekf = Filter(
        state_dim=4, meas_dim=2, control_dim=0,
        init_state=init_state_ekf, init_cov=init_cov_ekf,
        proc_noise_cov=proc_noise_cov, meas_noise_cov=meas_noise_cov,
        dynamics=dynamics_fn, A_matrix=A_matrix_fn,
        measurement=measurement_fn, C_matrix=C_matrix_fn,
        deltaT=deltaT
    )

    # 4. Run Simulation
    history_true = []
    history_meas = []

    for i in range(steps):
        # Store current state
        history_true.append(true_state)

        # Simulate motion: update ground truth with process noise
        proc_noise = np.random.multivariate_normal(np.zeros(4), proc_noise_cov)
        true_state = dynamics_fn(true_state, None, deltaT).flatten() + proc_noise
        # Simple turn for a more interesting path
        if 5 < i * deltaT < 15:
            true_state[2] += np.deg2rad(2) * deltaT

        # Simulate measurement with noise
        meas_noise = np.random.multivariate_normal(np.zeros(2), meas_noise_cov)
        measurement = measurement_fn(true_state).flatten() + meas_noise
        history_meas.append(measurement)

        # EKF step
        ekf.step(control=None, meas=measurement)

    # Convert lists to numpy arrays for plotting
    history_true = np.array(history_true)
    history_meas = np.array(history_meas)
    history_ekf = ekf.state_his.squeeze() # Use the history from the EKF object

    # 5. Plot Results
    plt.figure(figsize=(10, 8))
    plt.plot(history_true[:, 0], history_true[:, 1], 'k-', linewidth=2, label='Ground Truth')
    plt.scatter(history_meas[:, 0], history_meas[:, 1], s=20, c='r', marker='x', label='Measurements')
    plt.plot(history_ekf[:-1, 0], history_ekf[:-1, 1], 'b--', linewidth=2, label='EKF Estimate')
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.title('EKF for Mobile Robot Localization')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.show()

    # 6. Plot Theta and Velocity over time
    time_axis = np.arange(steps) * deltaT
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Theta plot
    axs[0].plot(time_axis, np.rad2deg(history_true[:, 2]), 'k-', label='True Theta')
    axs[0].plot(time_axis, np.rad2deg(history_ekf[:-1, 2]), 'b--', label='Estimated Theta')
    axs[0].set_ylabel('Theta (degrees)')
    axs[0].legend()
    axs[0].grid(True)
    axs[0].set_title('EKF State Estimation: Theta and Velocity')

    # Velocity plot
    axs[1].plot(time_axis, history_true[:, 3], 'k-', label='True Velocity')
    axs[1].plot(time_axis, history_ekf[:-1, 3], 'b--', label='Estimated Velocity')
    axs[1].set_xlabel('Time (s)')
    axs[1].set_ylabel('Velocity (m/s)')
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()