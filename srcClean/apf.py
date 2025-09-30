import numpy as np
from scipy.ndimage import distance_transform_edt as dst

def gen_apf(start, grid, target_list, target_buffer, cell_size=0.2):
        """
        Generate an artificial potential field of grid size where target_list contains states
        of targets to avoid. Final APF is normalized between [0,1].
        """
        target_buffer = target_buffer / cell_size

        # APF parameters
        alpha_s = 0.1       # Log for force field, higher => tighter to obstacle
        alpha_p = 0.5       # Log for force field, higher => tighter to obstacle
        alpha_d = 0.3       # Log for force field, higher => tighter to obstacle
        power = 3           # power of sin curve, higher => tighter theta
        speed_mult = 0.2    # alters effect of speed on dynamic field

        # Define beta values in meters
        BETA_S_METERS = 1.0   # Max distance for static/proximity fields
        BETA_P_METERS = 1.0   # Max distance for static/proximity fields
        BETA_D_METERS = 3.0   # Max distance for dynamic velocity fields
        # Convert to cell units for calculations
        beta_s = BETA_S_METERS / cell_size
        beta_p = BETA_P_METERS / cell_size
        beta_d = BETA_D_METERS / cell_size

        # Current robot state
        rx, ry, rvx, rvy = start
        r_speed = np.linalg.norm([rvx, rvy])

        # Grid initialization
        apf = np.zeros((grid.shape[0], grid.shape[1]))
        X, Y = np.meshgrid(np.arange(grid.shape[1]), np.arange(grid.shape[0]))

        # Static Obstacle Fields
        dist = dst(1 - grid) 
        static_field = np.log(dist / beta_s) / np.log(alpha_s)
        static_field[grid == 1] = 1.0
        max_val = np.max(static_field)
        if max_val > 0:
            apf += np.clip(static_field / max_val, 0, 1)

        # Dynamic Obstacle Fields
        for target in target_list:
            if 0 <= target[0] < grid.shape[1] and 0 <= target[1] < grid.shape[0]:
                # Target state
                tx, ty, tvx, tvy = target
                t_speed = np.linalg.norm([tvx, tvy])
                t_theta = np.arctan2(tvy, tvx)

                # Grid point values
                g_vec_x = rx - X
                g_vec_y = ry - Y
                g_vec_norm = np.sqrt(g_vec_x**2 + g_vec_y**2)
                g_vec_norm = np.where(g_vec_norm == 0, 1e-6, g_vec_norm)
                g_vel_x = r_speed * g_vec_x / g_vec_norm
                g_vel_y = r_speed * g_vec_y / g_vec_norm

                # Relative values
                rel_vel_x = g_vel_x - tvx
                rel_vel_y = g_vel_y - tvy
                rel_speed = np.sqrt(rel_vel_x**2 + rel_vel_y**2)
                rel_dist_x = tx - X
                rel_dist_y = ty - Y
                rel_dist = np.maximum(np.sqrt(rel_dist_x**2 + rel_dist_y**2), 1)
                rel_theta = np.arctan2(rel_dist_y, rel_dist_x)

                # Velocity field
                if t_speed > 0.0:
                    rel_mult = np.exp(speed_mult * rel_speed)
                    vel_field = rel_mult * np.log(np.maximum(rel_dist, 1e-9) / beta_d) / np.log(alpha_d) * np.maximum(0, np.sin((rel_theta - t_theta - np.pi/2)))**power
                    max_val = np.max(vel_field)
                    if max_val > 0:
                        apf += np.clip(vel_field / max_val, 0, 1)

                # Proximity field
                buffer_dist = rel_dist - target_buffer
                prox_field = np.zeros_like(buffer_dist)
                valid_mask = buffer_dist > 0
                prox_field[valid_mask] = np.log(buffer_dist[valid_mask] / beta_p) / np.log(alpha_p)
                max_val = np.max(prox_field)
                if max_val > 0:
                    apf += np.clip(prox_field / max_val, 0, 1)
                
                # Ensure the area inside the buffer is set to max potential
                apf[rel_dist <= target_buffer] = 1.0
        apf[grid == 1] = 1.0

        return np.clip(apf, 0, 1)