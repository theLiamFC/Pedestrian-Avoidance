import numpy as np

class Filter():
    def __init__(
            self, 
            state_dim, meas_dim, input_dim, 
            init_state, init_cov, 
            proc_noise_cov, meas_noise_cov,
            dynamics, A_matrix, measurement, C_matrix,
            deltaT = 0.1
        ):
        self.state_dim = state_dim
        self.meas_dim = meas_dim
        self.input_dim = input_dim

        self.state = init_state
        self.cov = init_cov
        self.proc_noise_cov = proc_noise_cov
        self.meas_noise_cov = meas_noise_cov

        self.dynamics = dynamics
        self.A_matrix = A_matrix
        self.measurement = measurement
        self.C_matrix = C_matrix

        self.verify_init()

        self.deltaT = deltaT

    def verify_init(self):
        test_state = np.random.uniform(size=(self.state_dim,1))
        test_input = np.random.uniform(size=(self.input_dim,1))

        assert self.dynamics(test_state, test_input, self.deltaT).shape == (self.state_dim,1), "Dynamics has incorrect shape output"
        assert self.measurement(test_state).shape == (self.meas_dim,1), "Measurement has incorrect shape output"
        assert self.A_matrix(test_state, test_input, self.deltaT).shape == (self.state_dim, self.state_dim), "A_matrix has incorrect shape output"
        assert self.C_matrix(test_state).shape == (self.meas_dim, self.state_dim), "C_matrix has incorrect shape output"

    def step(self, input, meas):
        # Predict
        A = self.A_matrix(self.state, input, self.deltaT)
        state_prior = self.dynamics(self.state, input, self.deltaT)
        C = self.C_matrix(state_prior)
        cov_prior = A @ self.cov @ A.T + self.proc_noise_cov

        # Update
        Kt = cov_prior @ C.T @ np.linalg.inv(C @ cov_prior @ C.T + self.meas_noise_cov)
        self.state = state_prior + Kt @ (meas - self.measurement(state_prior).reshape(2,1))
        self.cov = cov_prior - Kt @ C @ cov_prior

    def update_proc_noise_cov(self, proc_noise_cov):
        self.proc_noise_cov = proc_noise_cov

    def update_meas_noise_cov(self, meas_noise_cov):
        self.meas_noise_cov = meas_noise_cov